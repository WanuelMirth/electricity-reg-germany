"""Synthetic-data checks: final test uses frozen settings without registry mutations."""

import importlib.util
import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import matplotlib.pyplot as plt
import pytest
from test_trees import make_frame

from src.evaluation.frozen import frozen_ar_kwargs, frozen_tree_kwargs
from src.evaluation.plots import create_validation_plots
from src.models.autoregressive import RidgeARXForecaster, SARIMAXForecaster, SplineARXForecaster

ROOT = Path(__file__).resolve().parents[1]


def load_runner(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"run_{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_saved_settings_reconstruct_all_ar_models_without_tuning():
    for task in ("hourly", "daily"):
        for cls in (RidgeARXForecaster, SplineARXForecaster, SARIMAXForecaster):
            if task == "hourly" and cls is SARIMAXForecaster:
                continue
            kwargs = frozen_ar_kwargs(ROOT, task, cls.name)
            model = cls(task, **kwargs)
            assert model.tune is False
            if cls is SARIMAXForecaster:
                assert model.selected_order_ == kwargs["order"]
            else:
                assert model.selected_alpha_ == kwargs["alpha"]


def test_missing_frozen_setting_cannot_fall_back_to_defaults(tmp_path):
    with pytest.raises(FileNotFoundError):
        frozen_tree_kwargs(tmp_path, "daily", "random_forest")


@pytest.mark.parametrize("family", ["baselines", "trees"])
def test_test_split_guard_precedes_cloud_configuration(monkeypatch, family):
    runner = load_runner(family)
    monkeypatch.setattr(sys, "argv", ["runner", "--split", "test_2024"])
    configure = Mock()
    monkeypatch.setattr(runner, "configure_mlflow", configure)
    with pytest.raises((ValueError, SystemExit)):
        runner.main() if family == "baselines" else runner.parse_args()
    configure.assert_not_called()


@pytest.mark.parametrize("family", ["baselines", "trees"])
def test_2024_synthetic_backtest_logs_test_metrics_and_leaves_registry_untouched(
    monkeypatch,
    tmp_path,
    family,
):
    runner = load_runner(family)
    monkeypatch.setattr(runner, "REPO_ROOT", tmp_path)
    frame = make_frame("daily", "2023-12-01", "2024-01-03")
    monkeypatch.setattr(runner, "load_feature_dataset", lambda *args, **kwargs: frame.copy())
    monkeypatch.setattr(runner, "configure_mlflow", Mock())
    monkeypatch.setattr(runner, "get_git_metadata", lambda *args: {"git_commit": "frozen"})
    monkeypatch.setattr(runner, "create_validation_plots", lambda *args, **kwargs: {})
    for method in ("log_params", "log_dict", "log_table", "log_metric", "set_tag", "set_tags"):
        monkeypatch.setattr(runner.mlflow, method, Mock())
    for method in (
        "evaluate_quality_gate",
        "apply_quality_gate_aliases",
        "get_champion_challenger_aliases",
        "log_and_register_pyfunc_model",
    ):
        monkeypatch.setattr(runner, method, Mock(side_effect=AssertionError("Registry changed")))
    monkeypatch.setattr(runner, "log_pyfunc_model", Mock())
    outputs = Mock()
    monkeypatch.setattr(runner, "log_forecast_outputs", outputs)
    starts = []

    @contextmanager
    def start(name, **kwargs):
        starts.append(kwargs)
        yield SimpleNamespace(info=SimpleNamespace(run_id=name))

    monkeypatch.setattr(runner, "start_forecast_run", start)
    output = tmp_path / "test_2024"
    if family == "baselines":
        config = runner.MLflowConfig.from_env(tmp_path)
        runner.run_task_baselines(
            "daily",
            client=None,
            config=config,
            auto_promote=True,
            output_dir=output,
            git_meta={"git_commit": "frozen"},
            split="test_2024",
            allow_test=True,
        )
    else:
        folder = tmp_path / "results/val_2023"
        folder.mkdir(parents=True)
        saved = {
            "split": "val_2023",
            "task": "daily",
            "models": [
                {
                    "model_name": "random_forest",
                    "params": {
                        "seed": 42,
                        "n_jobs": 1,
                        "n_estimators": 8,
                        "max_depth": 4,
                        "min_samples_leaf": 2,
                        "max_features": 0.8,
                    },
                }
            ],
        }
        (folder / "trees_daily.json").write_text(json.dumps(saved))
        runner.run_trees(
            SimpleNamespace(
                task="daily",
                models=["random_forest"],
                split="test_2024",
                allow_test=True,
                output_dir=output,
                tune=True,
                seed=999,
                n_jobs=2,
                n_trials=10,
                auto_promote=True,
            )
        )
    records = json.loads((output / f"{family}_daily.json").read_text())
    assert records["split"] == "test_2024"
    assert records["primary_metric"] == "test_mae"
    assert all(r["registered_version"] is None for r in records["models"])
    assert all(r["quality_gate"] == "skipped_test_split" for r in records["models"])
    assert all(
        "test_mae" in r["metrics"] and "val_mae" not in r["metrics"] for r in records["models"]
    )
    if family == "trees":
        params = records["models"][0]["params"]
        assert params["tune"] is False
        assert params["estimator_params"]["n_estimators"] == 8
        assert params["seed"] == 42
    for call in outputs.call_args_list:
        predictions = call.args[0]
        assert predictions["date_local"].dt.year.eq(2024).all()
        assert call.kwargs["predictions_filename"] == "test_predictions.csv"
    assert all(tags["split"] == "test_2024" for tags in starts)


def test_icl_refuses_test_based_context_selection_before_loading_weights():
    runner = load_runner("icl")
    backend = Mock()
    with pytest.raises(ValueError, match="frozen 2023 context"):
        runner.run_icl(
            task="daily",
            split="test_2024",
            allow_test=True,
            context_lengths=["3m", "max"],
            backend_factory=backend,
        )
    backend.assert_not_called()


def test_plots_show_the_evaluation_year():
    frame = make_frame("daily", "2024-03-01", "2024-05-01")
    frame["y_true"] = frame["grid_load_mwh"]
    frame["y_pred"] = frame["y_true"] + 10
    figures = create_validation_plots(frame, "daily", "synthetic")
    try:
        title = figures["daily_mae_over_time.png"].axes[0].get_title()
        assert "2024" in title
        assert "2023" not in title
        assert "Validation" not in title
    finally:
        for figure in figures.values():
            plt.close(figure)
