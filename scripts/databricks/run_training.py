"""Run the frozen 2024 evaluation stages on Databricks serverless CPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import runpy
import shutil
import sys
from pathlib import Path

MODEL_NAMES = {
    "baselines": ("naive_day_before", "seasonal_naive_week_before"),
    "trees": ("random_forest", "xgboost", "lightgbm", "lightgbm_linear", "catboost"),
    "autoregressive": ("ridge_arx", "spline_arx", "sarimax"),
    "icl": ("timeh2o_v1", "timestral_209m"),
}
SECRET_SCOPE = "electricity-project"
SECRET_KEY = "hf-token"
SPLIT = "test_2024"


def expected_models(family: str, task: str) -> set[str]:
    return set(MODEL_NAMES[family]) - ({"sarimax"} if task == "hourly" else set())


def input_hashes(repo: Path) -> dict[str, str]:
    paths = [repo / "data/processed" / f"{task}_features.csv" for task in ("hourly", "daily")]
    paths += [
        repo / "results/val_2023" / f"{family}_{task}.json"
        for family in MODEL_NAMES
        for task in ("hourly", "daily")
    ]
    return {
        str(path.relative_to(repo)): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths
    }


def frozen_settings(repo: Path) -> dict:
    from src.evaluation.frozen import frozen_ar_kwargs, frozen_icl_context, frozen_tree_kwargs

    settings = {}
    for task in ("hourly", "daily"):
        settings[task] = {
            "trees": {name: frozen_tree_kwargs(repo, task, name) for name in MODEL_NAMES["trees"]},
            "autoregressive": {
                name: frozen_ar_kwargs(repo, task, name)
                for name in expected_models("autoregressive", task)
            },
            "icl": {name: frozen_icl_context(repo, task, name) for name in MODEL_NAMES["icl"]},
        }
    return settings


def load_hf_token() -> str:
    from databricks.sdk import WorkspaceClient

    token = WorkspaceClient().dbutils.secrets.get(scope=SECRET_SCOPE, key=SECRET_KEY).strip()
    if not token.startswith("hf_"):
        raise ValueError("Hugging Face secret is missing or invalid")
    return token


def validate_coverage(frame, task: str) -> None:
    """Reject missing dates, duplicate hours, or a partial test year (including DST)."""
    import pandas as pd

    dates = pd.to_datetime(frame["date_local"]).dt.normalize()
    expected_days = pd.date_range("2024-01-01", "2024-12-31", freq="D")
    if not pd.DatetimeIndex(dates.unique()).equals(expected_days):
        raise ValueError(f"{task}: expected all 366 days of 2024 in chronological order")
    if task == "daily":
        if len(frame) != 366:
            raise ValueError("Expected exactly 366 daily observations")
    else:
        expected_hours = pd.date_range(
            "2024-01-01", "2025-01-01", freq="h", tz="Europe/Berlin", inclusive="left"
        ).tz_convert("UTC")
        actual = pd.DatetimeIndex(pd.to_datetime(frame["timestamp_utc"], utc=True))
        if not actual.equals(expected_hours):
            raise ValueError("Expected exactly 8,784 ordered hourly observations, with Berlin DST")


def preflight(repo: Path, run_root: Path, commit: str, run_id: str) -> None:
    from src.evaluation.splits import get_split_frames, load_feature_dataset
    from src.tracking.mlflow_utils import MLflowConfig, configure_mlflow

    settings = frozen_settings(repo)
    for task in ("hourly", "daily"):
        _, frame, start, end = get_split_frames(
            load_feature_dataset(task, repo),
            split=SPLIT,
            allow_test=True,
        )
        frame = frame.loc[(frame["date_local"] >= start) & (frame["date_local"] <= end)]
        validate_coverage(frame, task)
    load_hf_token()  # Check Run as identity can read the scope; never print the token.
    configure_mlflow(MLflowConfig.from_env(repo))
    run_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "workflow_run_id": run_id,
        "git_commit": commit,
        "split": SPLIT,
        "training_period": "2019-2023",
        "settings_source": "results/val_2023",
        "weather_mode": "observed_historical",
        "settings": settings,
        "input_sha256": input_hashes(repo),
    }
    (run_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Preflight passed. Persistent results: {run_root}", flush=True)


def execute_script(repo: Path, filename: str, arguments: list[str]) -> None:
    previous = sys.argv[:]
    try:
        script = repo / "scripts" / filename
        sys.argv = [str(script), *arguments]
        runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = previous


def run_family(repo: Path, run_root: Path, family: str) -> None:
    output = run_root / family / SPLIT
    output.mkdir(parents=True, exist_ok=True)
    os.environ["ELECTRICITY_OUTPUT_DIR"] = str(output)
    arguments = [
        "--task",
        "all",
        "--split",
        SPLIT,
        "--allow-test",
        "--no-auto-promote",
        "--output-dir",
        str(output),
    ]
    if family in ("trees", "autoregressive"):
        arguments += ["--no-tune"]
    elif family == "icl":
        from src.evaluation.frozen import frozen_icl_context

        # The committed selection is max for both models/tasks. Fail if it changes,
        # rather than silently overriding a different validation-selected context.
        contexts = {
            frozen_icl_context(repo, task, model)
            for task in ("hourly", "daily")
            for model in MODEL_NAMES["icl"]
        }
        if len(contexts) != 1:
            raise ValueError("ICL contexts differ; launch each model/task with its frozen context")
        os.environ["HF_TOKEN"] = load_hf_token()
        arguments += [
            "--models",
            "all",
            "--device",
            "cpu",
            "--context-lengths",
            contexts.pop(),
            "--progress-every",
            "10",
        ]
    execute_script(repo, f"run_{family}.py", arguments)
    import mlflow

    for summary in output.glob(f"{family}_*.json"):
        for record in json.loads(summary.read_text())["models"]:
            with mlflow.start_run(run_id=record["run_id"]):
                mlflow.log_artifact(str(summary), artifact_path="summaries")
    print(f"Completed {family}: {output}", flush=True)


def combined_report(repo: Path, run_root: Path, commit: str) -> Path:
    import mlflow
    import numpy as np
    import pandas as pd
    from mlflow import MlflowClient

    results = run_root / SPLIT
    results.mkdir(parents=True, exist_ok=True)
    client = MlflowClient()
    for family in MODEL_NAMES:
        for task in ("hourly", "daily"):
            source = run_root / family / SPLIT / f"{family}_{task}.json"
            data = json.loads(source.read_text())
            names = [record["model_name"] for record in data["models"]]
            if (
                data["split"] != SPLIT
                or data["task"] != task
                or data["git_commit"] != commit
                or set(names) != expected_models(family, task)
                or len(names) != len(set(names))
            ):
                raise ValueError(f"Incomplete or mismatched results: {source}")
            for record in data["models"]:
                if not np.isfinite(record["metrics"]["test_mae"]):
                    raise ValueError(f"Invalid metrics in {source}")
                run = client.get_run(record["run_id"])
                if run.info.status != "FINISHED":
                    raise ValueError(f"Model run has not finished: {record['run_id']}")
                prediction_path = source.parent / "predictions" / record["run_id"]
                prediction_path /= "test_predictions.csv"
                predictions = pd.read_csv(prediction_path)
                validate_coverage(predictions, task)
                if not np.isfinite(predictions[["y_true", "y_pred"]].to_numpy()).all():
                    raise ValueError(f"Invalid predictions: {prediction_path}")
            shutil.copyfile(source, results / source.name)
    report = results / "test_leaderboard.md"
    execute_script(
        repo,
        "build_leaderboard.py",
        [
            "--split",
            SPLIT,
            "--results-dir",
            str(results),
            "--output",
            str(report),
        ],
    )
    with mlflow.start_run(run_name=f"test_2024_workflow_{run_root.name}"):
        mlflow.set_tags(
            {
                "split": SPLIT,
                "workflow_run_id": run_root.name,
                "git_commit": commit,
                "model_family": "combined_report",
            }
        )
        mlflow.log_artifacts(str(results), artifact_path="results")
        mlflow.log_artifact(str(run_root / "manifest.json"))
    print(f"Combined report: {report}", flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage", choices=("preflight", "cpu", "icl", "leaderboard"), required=True
    )
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--uc-prefix", required=True)
    parser.add_argument("--results-volume", type=Path, required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]+", args.run_id) or not re.fullmatch(r"[a-f0-9]{40}", args.commit):
        raise ValueError("Expected a numeric Databricks run ID and full commit SHA")
    if (
        len(args.results_volume.parts) != 5
        or args.results_volume.parts[1] != "Volumes"
        or ".." in args.results_volume.parts
    ):
        raise ValueError("Expected an existing /Volumes/catalog/schema/volume")
    repo = Path(__file__).resolve().parents[2]
    run_root = args.results_volume / "runs" / args.run_id
    os.environ.update(
        {
            "MLFLOW_TRACKING_URI": "databricks",
            "MLFLOW_REGISTRY_URI": "databricks-uc",
            "MLFLOW_UC_PREFIX": args.uc_prefix,
            "MLFLOW_EXPERIMENT_NAME": "/Shared/electricity-load-germany",
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "MPLBACKEND": "Agg",
            "ELECTRICITY_GIT_COMMIT": args.commit,
            "ELECTRICITY_WORKFLOW_RUN_ID": args.run_id,
        }
    )
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    if args.stage == "preflight":
        preflight(repo, run_root, args.commit, args.run_id)
        return
    manifest = json.loads((run_root / "manifest.json").read_text())
    if (
        manifest["git_commit"] != args.commit
        or manifest["workflow_run_id"] != args.run_id
        or manifest["input_sha256"] != input_hashes(repo)
    ):
        raise ValueError("Inputs or code revision differ from preflight")
    # Setting the experiment only creates/selects metadata, not a training run.
    from src.tracking.mlflow_utils import MLflowConfig, configure_mlflow

    configure_mlflow(MLflowConfig.from_env(repo))
    if args.stage == "leaderboard":
        combined_report(repo, run_root, args.commit)
    else:
        for family in ("baselines", "trees", "autoregressive") if args.stage == "cpu" else ("icl",):
            run_family(repo, run_root, family)


if __name__ == "__main__":
    main()
