"""Unified orchestrator and preflight check for the locked 2024 test evaluation."""

from __future__ import annotations

import argparse
import importlib.util
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.splits import load_feature_dataset  # noqa: E402
from src.models.icl import CONTEXT_PRESETS, ICL_MODEL_SPECS, ICL_MODELS  # noqa: E402

ALL_FAMILIES: tuple[str, ...] = ("baselines", "autoregressive", "trees", "icl")
EXPECTED_2024_ROWS = {"hourly": 8784, "daily": 366}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the unified locked 2024 test evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Run preflight checks and execute all selected model families on the locked "
            "2024 test set (--split test_2024 --allow-test)."
        )
    )
    parser.add_argument(
        "--families",
        choices=[*ALL_FAMILIES, "all"],
        nargs="+",
        default=["all"],
        help="Model families to run in sequence (default: all).",
    )
    parser.add_argument(
        "--task",
        choices=["hourly", "daily", "all"],
        default="all",
        help="Forecasting task resolution to evaluate (default: all).",
    )
    parser.add_argument(
        "--allow-test",
        action="store_true",
        default=False,
        help="Unlock final 2024 test evaluation (required unless --dry-run is set).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        default=False,
        help="Run preflight checks and print commands without executing any model runs.",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=10,
        help="Optuna tuning trials per tree model (default: 10).",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=2,
        help="CPU threads per tree estimator (default: 2).",
    )
    parser.add_argument(
        "--icl-models",
        choices=[*ICL_MODELS, "all"],
        nargs="+",
        default=["all"],
        help="ICL model(s) to evaluate (default: all).",
    )
    parser.add_argument(
        "--icl-contexts",
        choices=list(CONTEXT_PRESETS),
        nargs="+",
        default=["max"],
        help="ICL context presets to evaluate on test_2024 (default: max).",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cpu", "cuda", "mps"],
        default="auto",
        help="Torch inference device for ICL models (default: auto).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=30,
        help="ICL origin progress logging interval in days (default: 30).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "results" / "test_2024",
        help="Directory for test_2024 JSON summaries (default: results/test_2024).",
    )
    args = parser.parse_args(argv)

    if "all" in args.families and len(args.families) > 1:
        parser.error("Use --families all alone, or specify individual family names.")
    if "all" in args.icl_models and len(args.icl_models) > 1:
        parser.error("Use --icl-models all alone, or specify individual ICL model names.")
    if args.n_trials < 1 or args.n_jobs < 1:
        parser.error("--n-trials and --n-jobs must be >= 1.")
    if args.progress_every < 0:
        parser.error("--progress-every must be >= 0.")
    if not args.allow_test and not args.dry_run:
        parser.error("Final 2024 test run is locked. Pass --allow-test (or --dry-run to inspect).")
    return args


def _expand_families(families: list[str]) -> list[str]:
    if families == ["all"]:
        return list(ALL_FAMILIES)
    return list(dict.fromkeys(families))


def _expand_icl_models(icl_models: list[str]) -> list[str]:
    if icl_models == ["all"]:
        return list(ICL_MODELS)
    return list(dict.fromkeys(icl_models))


def build_commands(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    """Build ordered `(step_name, command)` invocations for the selected families."""
    py = sys.executable
    families = _expand_families(args.families)
    icl_models = _expand_icl_models(args.icl_models)
    icl_contexts = list(dict.fromkeys(args.icl_contexts))
    out_dir = str(args.output_dir)

    commands: list[tuple[str, list[str]]] = []
    if "baselines" in families:
        commands.append(
            (
                "baselines",
                [
                    py,
                    str(REPO_ROOT / "scripts" / "run_baselines.py"),
                    "--task",
                    args.task,
                    "--split",
                    "test_2024",
                    "--allow-test",
                    "--output-dir",
                    out_dir,
                ],
            )
        )
    if "autoregressive" in families:
        commands.append(
            (
                "autoregressive",
                [
                    py,
                    str(REPO_ROOT / "scripts" / "run_autoregressive.py"),
                    "--task",
                    args.task,
                    "--split",
                    "test_2024",
                    "--allow-test",
                    "--output-dir",
                    out_dir,
                ],
            )
        )
    if "trees" in families:
        commands.append(
            (
                "trees",
                [
                    py,
                    str(REPO_ROOT / "scripts" / "run_trees.py"),
                    "--task",
                    args.task,
                    "--split",
                    "test_2024",
                    "--allow-test",
                    "--n-trials",
                    str(args.n_trials),
                    "--n-jobs",
                    str(args.n_jobs),
                    "--output-dir",
                    out_dir,
                ],
            )
        )
    if "icl" in families:
        commands.append(
            (
                "icl",
                [
                    py,
                    str(REPO_ROOT / "scripts" / "run_icl.py"),
                    "--task",
                    args.task,
                    "--models",
                    *icl_models,
                    "--context-lengths",
                    *icl_contexts,
                    "--split",
                    "test_2024",
                    "--allow-test",
                    "--device",
                    args.device,
                    "--progress-every",
                    str(args.progress_every),
                    "--output-dir",
                    out_dir,
                ],
            )
        )

    commands.append(
        (
            "leaderboard",
            [
                py,
                str(REPO_ROOT / "scripts" / "build_leaderboard.py"),
                "--split",
                "test_2024",
                "--results-dir",
                out_dir,
            ],
        )
    )
    return commands


def _hf_cache_hub_dir() -> Path:
    hf_home = os.environ.get("HF_HOME")
    base = Path(hf_home) if hf_home else Path.home() / ".cache" / "huggingface"
    return base / "hub"


def run_preflight_checks(
    families: list[str],
    task: str,
    icl_models: list[str],
    *,
    device: str = "auto",
) -> list[str]:
    """Validate 2024 processed datasets and GPU/ICL readiness; return fatal error strings."""
    errors: list[str] = []
    tasks_to_check = ["hourly", "daily"] if task == "all" else [task]

    print("=== Preflight Checks (test_2024) ===", flush=True)
    for current_task in tasks_to_check:
        try:
            df = load_feature_dataset(current_task, repo_root=REPO_ROOT)  # type: ignore[arg-type]
        except Exception as exc:
            errors.append(f"Failed to load {current_task} feature dataset: {exc}")
            continue

        mask_2024 = df["date_local"].dt.year == 2024
        df_2024 = df.loc[mask_2024]
        expected_rows = EXPECTED_2024_ROWS[current_task]
        nan_counts = df_2024.isna().sum()
        nan_cols = {col: int(cnt) for col, cnt in nan_counts.items() if cnt > 0}
        if len(df_2024) != expected_rows:
            errors.append(
                f"{current_task} 2024 row count mismatch: expected {expected_rows}, "
                f"found {len(df_2024)}."
            )
        if nan_cols:
            errors.append(f"{current_task} 2024 data contains NaNs: {nan_cols}.")
        print(
            f"  [data:{current_task}] 2024 rows={len(df_2024)}/{expected_rows}, "
            f"NaN columns={len(nan_cols)}",
            flush=True,
        )

    if "icl" in families:
        torch_spec = importlib.util.find_spec("torch")
        if torch_spec is None:
            errors.append("Package 'torch' is not installed in the active environment.")
        else:
            import torch

            cuda_ok = bool(torch.cuda.is_available())
            gpu_name = torch.cuda.get_device_name(0) if cuda_ok else "none"
            print(
                f"  [torch] version={torch.__version__}, cuda_available={cuda_ok}, gpu={gpu_name}",
                flush=True,
            )
            if device == "cuda" and not cuda_ok:
                errors.append("--device cuda requested, but torch.cuda.is_available() is False.")

        for model_name in icl_models:
            pkg = "h2ofm" if model_name == "timeh2o_v1" else "timestral"
            if importlib.util.find_spec(pkg) is None:
                errors.append(
                    f"Package '{pkg}' required for '{model_name}' is missing "
                    "(install with `uv sync --extra icl` or run with `--no-sync`)."
                )
            spec = ICL_MODEL_SPECS[model_name]
            cache_dir = _hf_cache_hub_dir() / f"models--{spec.model_id.replace('/', '--')}"
            cached = cache_dir.is_dir()
            has_token = bool(os.environ.get("HF_TOKEN"))
            print(
                f"  [icl:{model_name}] pkg={pkg} ok, hf_cache={cached}, "
                f"HF_TOKEN={'set' if has_token else 'unset'}",
                flush=True,
            )
            if model_name == "timeh2o_v1" and not cached and not has_token:
                errors.append(
                    "timeh2o_v1 is neither cached locally nor is HF_TOKEN set for gated HF access."
                )

    return errors


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for preflight checks and unified test_2024 execution."""
    args = parse_args(argv)
    families = _expand_families(args.families)
    icl_models = _expand_icl_models(args.icl_models)

    errors = run_preflight_checks(
        families,
        args.task,
        icl_models,
        device=args.device,
    )
    if errors:
        print("\nPreflight FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        raise SystemExit(1)

    commands = build_commands(args)
    print("\n=== Planned test_2024 Commands ===", flush=True)
    for idx, (step_name, cmd) in enumerate(commands, start=1):
        print(f"  {idx}. [{step_name}] {shlex.join(cmd)}", flush=True)

    if args.dry_run:
        print("\nDry run complete. Re-run with --allow-test to execute test_2024.", flush=True)
        return

    total_t0 = time.perf_counter()
    for idx, (step_name, cmd) in enumerate(commands, start=1):
        print(f"\n=== Running Step {idx}/{len(commands)}: {step_name} ===", flush=True)
        step_t0 = time.perf_counter()
        subprocess.run(cmd, cwd=REPO_ROOT, check=True)
        step_elapsed = time.perf_counter() - step_t0
        print(f"=== Completed {step_name} in {step_elapsed:.1f}s ===", flush=True)

    total_elapsed = time.perf_counter() - total_t0
    print(f"\nAll test_2024 steps completed in {total_elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
