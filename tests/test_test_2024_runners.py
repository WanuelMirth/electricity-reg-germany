"""Tests for locked test_2024 runner support, year-aware plots, and orchestrator."""

from __future__ import annotations

import gc
import json
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import numpy as np
import pandas as pd
import pytest

from src.evaluation.plots import create_validation_plots
from src.evaluation.splits import TARGET_COL
from src.tracking.mlflow_utils import MLflowConfig, configure_mlflow


@pytest.fixture()
def isolated_test_mlflow(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide an isolated SQLite MLflow tracking/registry store for runner tests."""
    prev_tracking = mlflow.get_tracking_uri()
    prev_registry = mlflow.get_registry_uri()

    db_path = (tmp_path / "mlflow.db").resolve()
    artifact_dir = (tmp_path / "artifacts").resolve()
    uri = f"sqlite:///{db_path.as_posix()}"

    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setenv("MLFLOW_REGISTRY_URI", uri)
    monkeypatch.setenv("MLFLOW_ARTIFACT_ROOT", artifact_dir.as_uri())
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "test-2024-runners")
    monkeypatch.delenv("MLFLOW_UC_PREFIX", raising=False)

    config = MLflowConfig.from_env(tmp_path)
    client = configure_mlflow(config)
    try:
        yield client, config
    finally:
        while mlflow.active_run() is not None:
            mlflow.end_run()
        try:
            client._tracking_client.store.engine.dispose()
        except AttributeError:
            pass
        try:
            client._get_registry_client().store.engine.dispose()
        except AttributeError:
            pass
        mlflow.set_tracking_uri(prev_tracking)
        mlflow.set_registry_uri(prev_registry)
        gc.collect()


def _make_daily_2022_2024_frame() -> pd.DataFrame:
    dates = pd.date_range("2022-01-01", "2024-01-10", freq="D")
    n = len(dates)
    idx = np.arange(n, dtype=float)
    dow = dates.day_of_week.to_numpy(dtype=int)
    doy = dates.day_of_year.to_numpy(dtype=int)
    is_weekend = (dow >= 5).astype(int)
    return pd.DataFrame(
        {
            "date_local": dates,
            "time_years": (dates - pd.Timestamp("2019-01-01")).days / 365.25,
            "day_of_week": dow,
            "month": dates.month,
            "day_of_year": doy,
            "is_weekend": is_weekend,
            "holiday_weight": np.zeros(n, dtype=float),
            "is_bridge_day": np.zeros(n, dtype=int),
            "is_christmas_shutdown": np.zeros(n, dtype=int),
            "temp_c_mean": 10.0 + 5.0 * np.sin(idx / 30.0),
            "solar_radiation_wm2_mean": 120.0 + 30.0 * np.cos(idx / 30.0),
            "wind_speed_kmh_mean": 12.0 + np.sin(idx / 10.0),
            TARGET_COL: 1_200_000.0 - is_weekend * 120_000.0 + np.sin(idx / 7.0) * 5_000.0,
        }
    )


def test_run_baselines_test_2024_lock_and_execution(
    isolated_test_mlflow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.run_baselines as run_baselines_mod

    client, config = isolated_test_mlflow
    df = _make_daily_2022_2024_frame()
    monkeypatch.setattr(
        run_baselines_mod,
        "load_feature_dataset",
        lambda task, repo_root=None: df.copy(),
    )

    with pytest.raises(ValueError, match="locked"):
        run_baselines_mod.run_baselines(
            task="daily",
            split="test_2024",
            allow_test=False,
            output_dir=tmp_path / "locked",
        )

    out_dir = tmp_path / "results" / "test_2024"
    written = run_baselines_mod.run_baselines(
        task="daily",
        split="test_2024",
        allow_test=True,
        output_dir=out_dir,
    )
    assert written == [out_dir / "baselines_daily.json"]

    payload = json.loads((out_dir / "baselines_daily.json").read_text(encoding="utf-8"))
    assert payload["split"] == "test_2024"
    assert payload["primary_metric"] == "test_mae"
    assert len(payload["models"]) == 2
    for rec in payload["models"]:
        assert "test_mae" in rec["metrics"]
        assert rec["quality_gate"] == "skipped_test_split"
        assert rec["registered_version"] is None
        assert rec["is_champion"] is False
        assert rec["is_challenger"] is False
        pred_artifacts = {a.path for a in client.list_artifacts(rec["run_id"], path="predictions")}
        assert "predictions/test_predictions.csv" in pred_artifacts

    assert client.search_registered_models() == []


def test_run_trees_test_2024_lock_and_execution(
    isolated_test_mlflow,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import scripts.run_trees as run_trees_mod

    client, config = isolated_test_mlflow
    df = _make_daily_2022_2024_frame()
    monkeypatch.setattr(
        run_trees_mod,
        "load_feature_dataset",
        lambda task, repo_root=None: df.copy(),
    )

    locked_args = type(
        "Args",
        (),
        {
            "task": "daily",
            "models": ["lightgbm"],
            "split": "test_2024",
            "allow_test": False,
            "tune": False,
            "n_trials": 2,
            "seed": 42,
            "n_jobs": 1,
            "auto_promote": True,
            "output_dir": tmp_path / "locked_trees",
        },
    )()
    with pytest.raises(ValueError, match="locked"):
        run_trees_mod.run_trees(locked_args)

    out_dir = tmp_path / "results" / "test_2024"
    unlocked_args = type(
        "Args",
        (),
        {
            "task": "daily",
            "models": ["lightgbm"],
            "split": "test_2024",
            "allow_test": True,
            "tune": False,
            "n_trials": 2,
            "seed": 42,
            "n_jobs": 1,
            "auto_promote": True,
            "output_dir": out_dir,
        },
    )()
    written = run_trees_mod.run_trees(unlocked_args)
    assert written == [out_dir / "trees_daily.json"]

    payload = json.loads((out_dir / "trees_daily.json").read_text(encoding="utf-8"))
    assert payload["split"] == "test_2024"
    assert payload["primary_metric"] == "test_mae"
    assert len(payload["models"]) == 1

    rec = payload["models"][0]
    assert rec["model_name"] == "lightgbm"
    assert "test_mae" in rec["metrics"]
    assert "test_rmse" in rec["metrics"]
    assert "test_r2" in rec["metrics"]
    assert rec["quality_gate"] == "skipped_test_split"
    assert rec["registered_version"] is None
    assert rec["is_champion"] is False
    assert rec["is_challenger"] is False

    pred_artifacts = {a.path for a in client.list_artifacts(rec["run_id"], path="predictions")}
    assert "predictions/test_predictions.csv" in pred_artifacts
    assert client.search_registered_models() == []

    leaderboard_path = out_dir.parent / "test_leaderboard.md"
    assert leaderboard_path.is_file()
    assert "# Test Leaderboard (2024)" in leaderboard_path.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("year", "expected_label"),
    [(2023, "Validation"), (2024, "Test")],
)
def test_plots_infer_year_and_split_label(year: int, expected_label: str) -> None:
    local = pd.date_range(
        f"{year}-03-24", f"{year}-04-12", freq="h", tz="Europe/Berlin", inclusive="left"
    )
    hourly_df = pd.DataFrame(
        {
            "date_local": pd.to_datetime(local.tz_localize(None)).normalize(),
            "timestamp_local": local,
            "day_of_week": local.day_of_week,
            "y_true": np.full(len(local), 50_000.0),
            "y_pred": np.full(len(local), 49_500.0),
        }
    )
    figs_h = create_validation_plots(hourly_df, "hourly", "timestral_209m")
    try:
        assert expected_label in figs_h["mae_by_weekday.png"].axes[0].get_title()
        daily_title = figs_h["daily_mae_over_time.png"].axes[0].get_title()
        assert expected_label in daily_title
        assert str(year) in daily_title
    finally:
        for fig in figs_h.values():
            plt.close(fig)

    daily_dates = pd.date_range(f"{year}-03-01", f"{year}-05-01", freq="D", inclusive="left")
    daily_df = pd.DataFrame(
        {
            "date_local": daily_dates,
            "day_of_week": daily_dates.day_of_week,
            "y_true": np.full(len(daily_dates), 1_200_000.0),
            "y_pred": np.full(len(daily_dates), 1_190_000.0),
        }
    )
    figs_d = create_validation_plots(daily_df, "daily", "sarimax")
    try:
        assert expected_label in figs_d["mae_by_weekday.png"].axes[0].get_title()
        assert str(year) in figs_d["daily_mae_over_time.png"].axes[0].get_title()
    finally:
        for fig in figs_d.values():
            plt.close(fig)


def test_run_test_2024_cli_lock_and_command_order() -> None:
    import scripts.run_test_2024 as orchestrator

    with pytest.raises(SystemExit):
        orchestrator.parse_args([])

    args = orchestrator.parse_args(["--allow-test"])
    commands = orchestrator.build_commands(args)
    assert [name for name, _ in commands] == [
        "baselines",
        "autoregressive",
        "trees",
        "icl",
        "leaderboard",
    ]
    for name, cmd in commands[:-1]:
        assert "--split" in cmd
        assert "test_2024" in cmd
        assert "--allow-test" in cmd
        if name == "icl":
            ctx_idx = cmd.index("--context-lengths")
            assert cmd[ctx_idx + 1] == "max"
    lb_name, lb_cmd = commands[-1]
    assert lb_name == "leaderboard"
    assert "--split" in lb_cmd
    assert "test_2024" in lb_cmd
