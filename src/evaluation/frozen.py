"""Recover final evaluation settings from committed 2023 validation summaries."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from typing import Any

TREE_PARAMETERS = {
    "random_forest": ("n_estimators", "max_depth", "min_samples_leaf", "max_features"),
    "xgboost": (
        "learning_rate",
        "n_estimators",
        "reg_lambda",
        "max_depth",
        "min_child_weight",
        "subsample",
        "colsample_bytree",
    ),
    "lightgbm": (
        "learning_rate",
        "n_estimators",
        "reg_lambda",
        "num_leaves",
        "min_child_samples",
        "colsample_bytree",
    ),
    "catboost": ("learning_rate", "iterations", "depth", "l2_leaf_reg"),
}
TREE_PARAMETERS["lightgbm_linear"] = (*TREE_PARAMETERS["lightgbm"], "linear_lambda")


def validation_params(root: Path, family: str, task: str, model: str) -> dict[str, Any]:
    """Fail closed if the selected model has no unambiguous validation record."""
    path = root / "results" / "val_2023" / f"{family}_{task}.json"
    payload = json.loads(path.read_text())
    if payload.get("split") != "val_2023" or payload.get("task") != task:
        raise ValueError(f"Expected {task} val_2023 settings in {path}")
    records = [r for r in payload["models"] if r["model_name"] == model]
    if len(records) != 1:
        raise ValueError(f"Expected exactly one validation record for {model}/{task} in {path}")
    return records[0]["params"]


def frozen_tree_kwargs(root: Path, task: str, model: str) -> dict[str, Any]:
    params = validation_params(root, "trees", task, model)
    return {
        "tune": False,
        "seed": params["seed"],
        "n_jobs": params["n_jobs"],
        "model_params": {key: params[key] for key in TREE_PARAMETERS[model]},
    }


def frozen_ar_kwargs(root: Path, task: str, model: str) -> dict[str, Any]:
    params = validation_params(root, "autoregressive", task, model)
    if model == "sarimax":
        return {
            "tune": False,
            "order": tuple(ast.literal_eval(params["selected_order"])),
            "seasonal_order": tuple(ast.literal_eval(params["selected_seasonal_order"])),
            "residual_window": params["residual_window"],
            "maxiter": params["maxiter"],
        }
    kwargs = {
        "tune": False,
        "alpha": params["selected_alpha"],
        "include_trend": params["selected_include_trend"],
    }
    if model == "spline_arx":
        kwargs["n_knots"] = params["selected_n_knots"]
    return kwargs


def frozen_icl_context(root: Path, task: str, model: str) -> str:
    return validation_params(root, "icl", task, model)["selected_context_preset"]
