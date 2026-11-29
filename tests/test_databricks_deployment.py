"""Offline checks for job deployment and the cloud entry point. No cloud calls."""

import importlib.util
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, Mock

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/databricks" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


deploy = load_script("deploy_jobs")


def test_four_jobs_have_serverless_dependencies_and_no_automatic_runs():
    for family in deploy.FAMILIES:
        settings = deploy.job_settings(family, "/Workspace/Shared/project", "catalog.schema.")
        task = settings["tasks"][0]
        assert task["spark_python_task"]["python_file"].endswith(
            "/scripts/databricks/run_training.py"
        )
        assert task["environment_key"] == settings["environments"][0]["environment_key"]
        assert not {"schedule", "trigger", "continuous"} & settings.keys()
        assert not {"existing_cluster_id", "new_cluster", "job_cluster_key"} & task.keys()
        packages = settings["environments"][0]["spec"]["dependencies"]
        assert "pandas==2.2.3" in packages
        assert any(package.startswith("h2ofm") for package in packages) == (family == "icl")


def test_deploy_creates_then_updates_without_running():
    api = deploy.DatabricksAPI("https://example.azuredatabricks.net", "test-token")
    settings = deploy.job_settings("trees", "/Workspace/Shared/project", "catalog.schema.")
    api.request = Mock(side_effect=[{"jobs": []}, {"job_id": 42}])
    assert api.upsert(settings) == (42, "Created")
    assert api.request.call_args.args[1] == "/api/2.2/jobs/create"

    api.request = Mock(
        side_effect=[
            {
                "jobs": [{"job_id": 42, "settings": {"tags": {"managed_by": deploy.MANAGED_BY}}}],
            },
            {},
        ]
    )
    assert api.upsert(settings) == (42, "Updated")
    assert api.request.call_args.args[1] == "/api/2.2/jobs/reset"


def test_deploy_handles_pagination_and_refuses_unmanaged_jobs():
    api = deploy.DatabricksAPI("https://example.azuredatabricks.net", "test-token")
    api.request = Mock(
        side_effect=[
            {"jobs": [], "next_page_token": "next"},
            {"jobs": [{"job_id": 42, "settings": {}}]},
        ]
    )
    settings = deploy.job_settings("trees", "/Workspace/Shared/project", "catalog.schema.")
    with pytest.raises(ValueError, match="unmanaged"):
        api.upsert(settings)
    assert "page_token=next" in api.request.call_args.args[1]
    assert all(call.args[0] == "GET" for call in api.request.call_args_list)


def test_launcher_uses_cloud_mlflow_and_preserves_summaries(monkeypatch, tmp_path):
    launcher = load_script("run_training")
    monkeypatch.setattr(sys, "argv", ["launcher", "--family", "trees", "--uc-prefix", "cat.sch."])
    monkeypatch.setattr(launcher.tempfile, "mkdtemp", lambda **kwargs: str(tmp_path))
    monkeypatch.setattr(launcher.os, "chdir", Mock())
    monkeypatch.setattr(sys, "path", sys.path[:])
    for key in (
        "MLFLOW_TRACKING_URI",
        "MLFLOW_REGISTRY_URI",
        "MLFLOW_UC_PREFIX",
        "MLFLOW_EXPERIMENT_NAME",
        "MLFLOW_DISABLE_TELEMETRY",
        "MPLBACKEND",
    ):
        monkeypatch.setenv(key, "")

    def fake_runner(path, run_name):
        assert path.endswith("scripts/run_trees.py")
        assert "--allow-test" not in sys.argv
        assert launcher.os.environ["MLFLOW_TRACKING_URI"] == "databricks"
        output = Path(sys.argv[sys.argv.index("--output-dir") + 1])
        assert output == tmp_path / "val_2023"
        output.mkdir()
        (output / "trees_daily.json").write_text(json.dumps({"models": [{"run_id": "run-1"}]}))

    monkeypatch.setattr(launcher.runpy, "run_path", fake_runner)
    mlflow = MagicMock()
    monkeypatch.setitem(sys.modules, "mlflow", mlflow)
    launcher.main()
    mlflow.start_run.assert_called_once_with(run_id="run-1")
    mlflow.log_artifact.assert_called_once_with(
        str(tmp_path / "val_2023/trees_daily.json"),
        artifact_path="summaries",
    )
