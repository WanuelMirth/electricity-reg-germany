"""Databricks job entry point: configure MLflow, then call a project script."""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import tempfile
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family", choices=("baselines", "autoregressive", "trees", "icl"), required=True
    )
    parser.add_argument("--uc-prefix", required=True)
    args = parser.parse_args()

    repo = Path(__file__).resolve().parents[2]
    script = repo / "scripts" / f"run_{args.family}.py"
    output = Path(tempfile.mkdtemp(prefix=f"electricity-{args.family}-")) / "val_2023"
    os.environ.update(
        {
            "MLFLOW_TRACKING_URI": "databricks",
            "MLFLOW_REGISTRY_URI": "databricks-uc",
            "MLFLOW_UC_PREFIX": args.uc_prefix,
            "MLFLOW_EXPERIMENT_NAME": "/Shared/electricity-load-germany",
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "MPLBACKEND": "Agg",
        }
    )
    os.chdir(repo)
    sys.path.insert(0, str(repo))
    # Each runner defaults to both datasets and 2023 validation; 2024 stays locked.
    sys.argv = [str(script), "--task", "all", "--output-dir", str(output)]
    runpy.run_path(str(script), run_name="__main__")

    # Persist generated summaries outside Git before the serverless filesystem disappears.
    import mlflow

    for summary in output.glob("*.json"):
        for record in json.loads(summary.read_text()).get("models", []):
            if record.get("run_id"):
                with mlflow.start_run(run_id=record["run_id"]):
                    mlflow.log_artifact(str(summary), artifact_path="summaries")
                    leaderboard = output.parent / "validation_leaderboard.md"
                    if leaderboard.is_file():
                        mlflow.log_artifact(str(leaderboard), artifact_path="summaries")


if __name__ == "__main__":
    main()
