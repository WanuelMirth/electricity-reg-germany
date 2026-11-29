"""Offline deployment, persistence and completeness checks; no cloud calls."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "a" * 40


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/databricks" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


deploy = load_script("deploy_jobs")
launcher = load_script("run_training")


def settings():
    return deploy.job_settings(
        "https://github.com/team/project.git",
        COMMIT,
        "catalog.schema.",
        "/Volumes/catalog/schema/electricity_results",
    )


def test_workflow_pins_code_and_orders_tasks_without_automatic_runs():
    job = settings()
    assert job["git_source"]["git_commit"] == COMMIT
    assert not {"schedule", "trigger", "continuous"} & job.keys()
    tasks = {t["task_key"]: t for t in job["tasks"]}
    assert set(tasks) == {"preflight", "cpu", "icl", "leaderboard"}
    assert tasks["leaderboard"]["depends_on"] == [{"task_key": "cpu"}, {"task_key": "icl"}]
    assert tasks["icl"]["timeout_seconds"] >= 36 * 3600
    for task in tasks.values():
        assert not {"existing_cluster_id", "new_cluster", "job_cluster_key"} & task.keys()
        assert task["max_retries"] == 0
        assert task["spark_python_task"]["source"] == "GIT"
        assert "{{job.run_id}}" in task["spark_python_task"]["parameters"]
    envs = {env["environment_key"]: env["spec"] for env in job["environments"]}
    assert not any(p.startswith("h2ofm") for p in envs["cpu"]["dependencies"])
    assert "h2ofm==0.43.1" in envs["icl"]["dependencies"]
    assert "pandas==2.2.3" in envs["cpu"]["dependencies"]


def test_deploy_creates_then_updates_without_running():
    api = deploy.DatabricksAPI("https://example.azuredatabricks.net", "test-token")
    api.request = Mock(side_effect=[{"jobs": []}, {"job_id": 42}])
    assert api.upsert(settings()) == (42, "Created")
    assert api.request.call_args.args[1] == "/api/2.2/jobs/create"
    api.request = Mock(
        side_effect=[
            {
                "jobs": [{"job_id": 42, "settings": {"tags": {"managed_by": deploy.MANAGED_BY}}}],
            },
            {},
        ]
    )
    assert api.upsert(settings()) == (42, "Updated")
    assert api.request.call_args.args[1] == "/api/2.2/jobs/reset"


def test_deploy_handles_pagination_and_refuses_unmanaged_jobs():
    api = deploy.DatabricksAPI("https://example.azuredatabricks.net", "test-token")
    api.request = Mock(
        side_effect=[
            {"jobs": [], "next_page_token": "next"},
            {"jobs": [{"job_id": 42, "settings": {}}]},
        ]
    )
    with pytest.raises(ValueError, match="unmanaged"):
        api.upsert(settings())
    assert "page_token=next" in api.request.call_args.args[1]
    assert all(call.args[0] == "GET" for call in api.request.call_args_list)


def test_icl_launcher_loads_secret_and_uses_frozen_context(monkeypatch, tmp_path):
    import mlflow

    monkeypatch.setattr(launcher, "execute_script", Mock())
    monkeypatch.setattr(launcher, "load_hf_token", lambda: "hf_test_only")
    monkeypatch.setenv("HF_TOKEN", "")
    monkeypatch.setenv("ELECTRICITY_OUTPUT_DIR", "")
    launcher.run_family(ROOT, tmp_path, "icl")
    name, filename, arguments = launcher.execute_script.call_args.args
    assert filename == "run_icl.py"
    assert "--allow-test" in arguments
    assert arguments[arguments.index("--split") + 1] == "test_2024"
    assert arguments[arguments.index("--device") + 1] == "cpu"
    assert arguments[arguments.index("--context-lengths") + 1] == "max"
    assert launcher.os.environ["HF_TOKEN"] == "hf_test_only"
    assert not mlflow.active_run()


def predictions(task):
    if task == "daily":
        frame = pd.DataFrame({"date_local": pd.date_range("2024-01-01", "2024-12-31")})
    else:
        stamps = pd.date_range(
            "2024-01-01", "2025-01-01", inclusive="left", freq="h", tz="Europe/Berlin"
        )
        frame = pd.DataFrame(
            {
                "date_local": stamps.tz_localize(None).normalize(),
                "timestamp_utc": stamps.tz_convert("UTC"),
            }
        )
    frame["y_true"] = 1000.0
    frame["y_pred"] = 900.0
    return frame


@pytest.mark.parametrize("task", ["daily", "hourly"])
def test_completeness_handles_leap_year_dst_and_missing_rows(task):
    frame = predictions(task)
    launcher.validate_coverage(frame, task)
    with pytest.raises(ValueError):
        launcher.validate_coverage(frame.iloc[:-1], task)
    if task == "hourly":
        # Same row count but a duplicated fall-back timestamp must still fail.
        broken = frame.copy()
        broken.loc[5, "timestamp_utc"] = broken.loc[4, "timestamp_utc"]
        with pytest.raises(ValueError):
            launcher.validate_coverage(broken, task)


def write_model_outputs(run_root):
    for family in launcher.MODEL_NAMES:
        for task in ("hourly", "daily"):
            folder = run_root / family / "test_2024"
            folder.mkdir(parents=True, exist_ok=True)
            records = []
            for name in launcher.expected_models(family, task):
                run_id = f"{family}-{task}-{name}"
                path = folder / "predictions" / run_id
                path.mkdir(parents=True)
                predictions(task).to_csv(path / "test_predictions.csv", index=False)
                records.append(
                    {
                        "model_name": name,
                        "run_id": run_id,
                        "model_family": family,
                        "metrics": {"test_mae": 100.0},
                    }
                )
            data = {"task": task, "split": "test_2024", "git_commit": COMMIT, "models": records}
            (folder / f"{family}_{task}.json").write_text(json.dumps(data))
    (run_root / "manifest.json").write_text("{}")


def test_combined_report_requires_all_models_and_logs_one_report(monkeypatch, tmp_path):
    import mlflow

    write_model_outputs(tmp_path)
    client = Mock()
    client.get_run.return_value = SimpleNamespace(info=SimpleNamespace(status="FINISHED"))
    monkeypatch.setattr(mlflow, "MlflowClient", lambda: client)
    monkeypatch.setattr(mlflow, "start_run", MagicMock())
    monkeypatch.setattr(mlflow, "set_tags", Mock())
    monkeypatch.setattr(mlflow, "log_artifacts", Mock())
    monkeypatch.setattr(mlflow, "log_artifact", Mock())
    report = launcher.combined_report(ROOT, tmp_path, COMMIT)
    assert "Test Leaderboard (2024)" in report.read_text()
    assert len(list(report.parent.glob("*.json"))) == 8
    assert client.get_run.call_count == 23
    mlflow.start_run.assert_called_once()
    mlflow.log_artifacts.assert_called_once()
    source = tmp_path / "trees/test_2024/trees_daily.json"
    payload = json.loads(source.read_text())
    payload["models"].pop()
    source.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Incomplete"):
        launcher.combined_report(ROOT, tmp_path, COMMIT)


def test_prediction_export_uses_current_run_id(monkeypatch, tmp_path):
    import mlflow

    from src.tracking.mlflow_utils import log_forecast_outputs

    monkeypatch.setenv("ELECTRICITY_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setattr(mlflow, "log_artifact", Mock())
    monkeypatch.setattr(
        mlflow, "active_run", lambda: SimpleNamespace(info=SimpleNamespace(run_id="r1"))
    )
    frame = pd.DataFrame({"y_true": [1.0], "y_pred": [2.0]})
    log_forecast_outputs(frame, {}, {}, predictions_filename="test_predictions.csv")
    pd.testing.assert_frame_equal(
        pd.read_csv(tmp_path / "predictions/r1/test_predictions.csv"), frame
    )
    assert np.isfinite(frame.to_numpy()).all()
