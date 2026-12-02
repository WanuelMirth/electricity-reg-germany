"""Generate 4:3 compact vector PDF report figures matching the EDA notebooks."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.ticker import FuncFormatter

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.evaluation.splits import TARGET_COL, load_feature_dataset  # noqa: E402
from src.features import DAILY_FULL_YEAR_COLS, HOURLY_FULL_YEAR_COLS  # noqa: E402

FIGURES_DIR = REPO_ROOT / "figures"

FIGSIZE_4_3 = (6.0, 4.5)
FIGSIZE_CORR_4_3 = (6.4, 4.8)
COMMA_FMT = FuncFormatter(lambda x, _: f"{x:,.0f}")

CAT_ORDER = [
    "Regular Workday",
    "Regional Holiday",
    "Bridge Day (Brückentag)",
    "Weekend",
    "Christmas Shutdown",
    "National Holiday",
]

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 11.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 9.0,
        "legend.fontsize": 8.5,
        "pdf.fonttype": 42,
    }
)


def classify_day(df: pd.DataFrame) -> pd.Series:
    """Classify dates using the exact priority rules from `03_external_data_eda.ipynb`."""
    cat = np.where(
        df["is_christmas_shutdown"] == 1,
        "Christmas Shutdown",
        np.where(
            df["is_weekend"] == 1,
            "Weekend",
            np.where(
                df["holiday_weight"] >= 0.99,
                "National Holiday",
                np.where(
                    df["holiday_weight"] > 0.05,
                    "Regional Holiday",
                    np.where(
                        df["is_bridge_day"] == 1,
                        "Bridge Day (Brückentag)",
                        "Regular Workday",
                    ),
                ),
            ),
        ),
    )
    return pd.Series(cat, index=df.index)


def _finalize_fig(fig: plt.Figure, out_path: Path, *, show: bool) -> Path:
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", pad_inches=0.04, dpi=150)
    if show:
        try:
            from IPython.display import display

            display(fig)
        except ImportError:
            plt.show()
    plt.close(fig)
    return out_path


def _load_summary_models(split: str) -> dict[str, dict]:
    out: dict[str, dict] = {}
    summary_dir = REPO_ROOT / "results" / split
    for path in sorted(summary_dir.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        task = payload["task"]
        for rec in payload.get("models", []):
            out[f"{task}:{rec['model_name']}"] = rec
    return out


def _load_databricks_test_models(csv_path: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    with csv_path.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (
                row.get("split") == "test_2024"
                and row.get("Status") == "FINISHED"
                and row.get("model_family") != "combined_report"
                and "_max_" not in row.get("Name", "")
            ):
                key = f"{row['task']}:{row['model_name']}"
                out[key] = {"metrics": {"test_mae": float(row["test_mae"])}}
    return out


def plot_eda_load_trend_hourly(hourly_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Hourly Trend: Hourly load (GWh), 31-day centered mean, and annual means."""
    ts = pd.to_datetime(hourly_dev["timestamp_utc"], utc=True).dt.tz_convert("Europe/Berlin")
    load_gwh = hourly_dev[TARGET_COL] / 1000.0
    roll_31 = load_gwh.rolling(31 * 24, center=True, min_periods=15 * 24).mean()

    fig, ax = plt.subplots(figsize=FIGSIZE_4_3)
    ax.plot(
        ts,
        load_gwh,
        color="#adb5bd",
        lw=0.35,
        alpha=0.55,
        rasterized=True,
        label="Hourly load",
    )
    ax.plot(ts, roll_31, color="#1d3557", lw=1.6, label="31-day centered mean")

    for idx, (_, grp) in enumerate(hourly_dev.groupby("year")):
        yr_mean = grp[TARGET_COL].mean() / 1000.0
        lbl = "Annual mean" if idx == 0 else None
        grp_ts = pd.to_datetime(grp["timestamp_utc"], utc=True).dt.tz_convert("Europe/Berlin")
        ax.hlines(
            yr_mean,
            grp_ts.min(),
            grp_ts.max(),
            colors="#d97706",
            linestyles="--",
            lw=1.6,
            label=lbl,
        )
        mid_ts = grp_ts.iloc[len(grp) // 2]
        ax.text(
            mid_ts,
            yr_mean + 1.5,
            f"{yr_mean:.1f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#9a3412",
        )

    ax.set_title("Hourly German Grid Load and Annual Means (2019–2023)")
    ax.set_xlabel("Local Timestamp (Europe/Berlin)")
    ax.set_ylabel("Hourly Grid Load (GWh)")
    ax.set_xlim(ts.min(), ts.max())
    ax.set_ylim(28, 84)
    ax.yaxis.set_major_formatter(COMMA_FMT)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    return _finalize_fig(fig, FIGURES_DIR / "eda_load_trend_hourly.pdf", show=show)


def plot_eda_load_trend_daily(daily_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Daily Trend: Daily load (GWh), 31-day centered mean, and annual means."""
    dates = pd.to_datetime(daily_dev["date_local"])
    load_gwh = daily_dev[TARGET_COL] / 1000.0
    roll_31 = load_gwh.rolling(31, center=True, min_periods=15).mean()

    fig, ax = plt.subplots(figsize=FIGSIZE_4_3)
    ax.plot(
        dates,
        load_gwh,
        color="#adb5bd",
        lw=0.65,
        alpha=0.8,
        rasterized=True,
        label="Daily load",
    )
    ax.plot(dates, roll_31, color="#1d3557", lw=1.6, label="31-day centered mean")

    for idx, (_, grp) in enumerate(daily_dev.groupby("year")):
        yr_mean = grp[TARGET_COL].mean() / 1000.0
        lbl = "Annual mean" if idx == 0 else None
        grp_dates = pd.to_datetime(grp["date_local"])
        ax.hlines(
            yr_mean,
            grp_dates.min(),
            grp_dates.max(),
            colors="#d97706",
            linestyles="--",
            lw=1.6,
            label=lbl,
        )
        mid_date = grp_dates.iloc[len(grp) // 2]
        ax.text(
            mid_date,
            yr_mean + 24,
            f"{yr_mean:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#9a3412",
        )

    ax.set_title("Daily German Grid Load and Annual Means (2019–2023)")
    ax.set_xlabel("Local Calendar Date")
    ax.set_ylabel("Daily Grid Load (GWh)")
    ax.set_xlim(dates.min(), dates.max())
    ax.set_ylim(850, 1730)
    ax.yaxis.set_major_formatter(COMMA_FMT)
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9)

    return _finalize_fig(fig, FIGURES_DIR / "eda_load_trend_daily.pdf", show=show)


def plot_eda_profile_by_category_hourly(hourly_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Hourly Profile: Mean hourly load (GWh) across all six calendar categories."""
    h_df = hourly_dev.copy()
    h_df["day_category"] = classify_day(h_df)
    cat_diurnal = (
        h_df.pivot_table(index="hour", columns="day_category", values=TARGET_COL, aggfunc="mean")[
            CAT_ORDER
        ]
        / 1000.0
    )

    fig, ax = plt.subplots(figsize=FIGSIZE_4_3)
    colors = ["#1d3557", "#2a9d8f", "#d97706", "#e76f51", "#7b2cbf", "#6c757d"]
    for col, color in zip(CAT_ORDER, colors):
        ax.plot(cat_diurnal.index, cat_diurnal[col], label=col, color=color, ls="-", lw=2.0)

    ax.set_title("Mean Hourly Load Profile by Calendar Category (2019–2023)")
    ax.set_xlabel("Local Hour (Europe/Berlin)")
    ax.set_ylabel("Mean Hourly Grid Load (GWh)")
    ax.set_xticks(range(0, 24, 3))
    ax.set_xlim(0, 23)
    ax.yaxis.set_major_formatter(COMMA_FMT)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower right", ncol=2, frameon=True, framealpha=0.9, fontsize=8)

    return _finalize_fig(fig, FIGURES_DIR / "eda_profile_by_category_hourly.pdf", show=show)


def _plot_temp_response(
    df: pd.DataFrame,
    *,
    temp_col: str,
    min_count: int,
    x_title: str,
    y_title: str,
    title: str,
    out_path: Path,
    show: bool,
) -> Path:
    working = df.copy()
    working["day_category"] = classify_day(working)
    wd = working.loc[working["day_category"] == "Regular Workday"].copy()
    wd["temp_bin"] = (wd[temp_col] / 2.0).round() * 2.0
    temp_curve = (
        wd.groupby("temp_bin")[TARGET_COL]
        .agg(["mean", "std", "count"])
        .query("count >= @min_count")
    )
    mean_gwh = temp_curve["mean"] / 1000.0
    std_gwh = temp_curve["std"] / 1000.0

    fig, ax = plt.subplots(figsize=FIGSIZE_4_3)
    ax.plot(
        temp_curve.index,
        mean_gwh,
        marker="o",
        ms=4.5,
        color="navy",
        lw=2.0,
        label="Mean Workday Load",
    )
    ax.fill_between(
        temp_curve.index,
        mean_gwh - std_gwh,
        mean_gwh + std_gwh,
        alpha=0.2,
        color="steelblue",
        label="±1 Std Dev",
    )
    ax.axvline(15.5, color="#6c757d", linestyle="--", lw=1.2, label="15.5 °C heating base")

    ax.set_title(title)
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    ax.yaxis.set_major_formatter(COMMA_FMT)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)

    return _finalize_fig(fig, out_path, show=show)


def plot_eda_temp_response_hourly(hourly_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Hourly Temperature Response: Regular Workday hourly load (GWh) by 2°C bins."""
    return _plot_temp_response(
        hourly_dev,
        temp_col="temp_c",
        min_count=50,
        x_title="Hourly Temperature (°C)",
        y_title="Hourly Grid Load (GWh)",
        title="Workday Hourly Load vs. Temperature (2°C Bins, 2019–2023)",
        out_path=FIGURES_DIR / "eda_temp_response_hourly.pdf",
        show=show,
    )


def plot_eda_temp_response_daily(daily_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Daily Temperature Response: Regular Workday daily load (GWh) by 2°C bins."""
    return _plot_temp_response(
        daily_dev,
        temp_col="temp_c_mean",
        min_count=10,
        x_title="Daily Mean Temperature (°C)",
        y_title="Daily Grid Load (GWh)",
        title="Workday Daily Load vs. Temperature (2°C Bins, 2019–2023)",
        out_path=FIGURES_DIR / "eda_temp_response_daily.pdf",
        show=show,
    )


def _plot_calendar_regimes_box(
    df: pd.DataFrame,
    *,
    y_title: str,
    title: str,
    out_path: Path,
    rasterize_fliers: bool,
    show: bool,
) -> Path:
    working = df.copy()
    working["day_category"] = classify_day(working)

    samples = [
        working.loc[working["day_category"] == cat, TARGET_COL].to_numpy() / 1000.0
        for cat in CAT_ORDER
    ]
    counts = [int((working["day_category"] == cat).sum()) for cat in CAT_ORDER]
    short_names = [
        "Regular\nWorkday",
        "Regional\nHoliday",
        "Bridge Day\n(Brückentag)",
        "Weekend",
        "Christmas\nShutdown",
        "National\nHoliday",
    ]
    labels = [f"{name}\n(n={cnt:,})" for name, cnt in zip(short_names, counts)]

    fig, ax = plt.subplots(figsize=FIGSIZE_4_3)
    bp = ax.boxplot(
        samples,
        tick_labels=labels,
        patch_artist=True,
        flierprops={"marker": "o", "markersize": 2.0, "alpha": 0.25},
        medianprops={"color": "#111111", "linewidth": 1.5},
    )
    if rasterize_fliers:
        for flier in bp["fliers"]:
            flier.set_rasterized(True)
    palette = ["#457b9d", "#2a9d8f", "#e9c46a", "#e76f51", "#9b5de5", "#6c757d"]
    for patch, color in zip(bp["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_title(title)
    ax.set_xlabel("Calendar Category")
    ax.set_ylabel(y_title)
    ax.tick_params(axis="x", labelsize=8.0)
    ax.yaxis.set_major_formatter(COMMA_FMT)
    ax.grid(True, axis="y", alpha=0.25)

    return _finalize_fig(fig, out_path, show=show)


def plot_eda_solar_heatmap_hourly(hourly_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Hourly Solar Heatmap: Mean solar radiation (W/m^2) by month and local hour."""
    hm = hourly_dev.pivot_table(
        index="month", columns="hour", values="solar_radiation_wm2", aggfunc="mean"
    )
    fig, ax = plt.subplots(figsize=FIGSIZE_CORR_4_3)
    sns.heatmap(
        hm,
        cmap="YlOrBr",
        linewidths=0,
        cbar_kws={"label": "Mean Solar Radiation (W/m²)"},
        ax=ax,
    )
    ax.grid(False)
    ax.set_title("Mean Solar Radiation by Month and Hour (2019–2023)")
    ax.set_xlabel("Local Hour (Europe/Berlin)")
    ax.set_ylabel("Month")
    ax.tick_params(axis="y", rotation=0)

    return _finalize_fig(fig, FIGURES_DIR / "eda_solar_heatmap_hourly.pdf", show=show)


def plot_eda_solar_monthly_daily(daily_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Daily Solar vs. Load: Monthly mean daily grid load (GWh) and solar radiation."""
    mon = daily_dev.groupby("month").agg(
        load_gwh=(TARGET_COL, lambda s: s.mean() / 1000.0),
        solar=("solar_radiation_wm2_mean", "mean"),
    )

    fig, ax1 = plt.subplots(figsize=FIGSIZE_4_3)
    ax2 = ax1.twinx()
    bars = ax2.bar(
        mon.index,
        mon["solar"],
        color="#d97706",
        alpha=0.28,
        width=0.62,
        label="Mean daily solar (right)",
    )
    line1 = ax1.plot(
        mon.index,
        mon["load_gwh"],
        color="#1d3557",
        marker="o",
        ms=5.0,
        lw=2.2,
        label="Mean daily load (left)",
    )
    ax1.set_zorder(ax2.get_zorder() + 1)
    ax1.patch.set_visible(False)

    ax1.set_title("Monthly Daily Load vs. Solar Radiation (2019–2023)")
    ax1.set_xlabel("Month")
    ax1.set_ylabel("Mean Daily Grid Load (GWh)", color="#1d3557")
    ax2.set_ylabel("Daily Mean Solar Radiation (W/m²)", color="#9a3412")
    ax1.set_xticks(range(1, 13))
    ax1.set_ylim(1150, 1540)
    ax2.set_ylim(0, 290)
    ax1.yaxis.set_major_formatter(COMMA_FMT)
    ax1.grid(True, axis="y", alpha=0.25)
    handles = [line1[0], bars]
    ax1.legend(
        handles,
        [h.get_label() for h in handles],
        loc="upper right",
        frameon=True,
        framealpha=0.92,
    )

    return _finalize_fig(fig, FIGURES_DIR / "eda_solar_monthly_daily.pdf", show=show)


def plot_eda_calendar_regimes_hourly(hourly_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Hourly Calendar Regimes: Hourly grid load (GWh) boxplot by calendar category."""
    return _plot_calendar_regimes_box(
        hourly_dev,
        y_title="Hourly Grid Load (GWh)",
        title="Hourly Load by German Calendar Category (2019–2023)",
        out_path=FIGURES_DIR / "eda_calendar_regimes_hourly.pdf",
        rasterize_fliers=True,
        show=show,
    )


def plot_eda_calendar_regimes_daily(daily_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Daily Calendar Regimes: Daily grid load (GWh) boxplot by calendar category."""
    return _plot_calendar_regimes_box(
        daily_dev,
        y_title="Daily Grid Load (GWh)",
        title="Daily Load by German Calendar Category (2019–2023)",
        out_path=FIGURES_DIR / "eda_calendar_regimes_daily.pdf",
        rasterize_fliers=False,
        show=show,
    )


def _plot_corr_heatmap(
    corr_mat: pd.DataFrame, title: str, out_path: Path, *, show: bool
) -> Path:
    short_labels = {
        "grid_load_mwh": "load",
        "time_years": "time_yr",
        "hour": "hour",
        "day_of_week": "dow",
        "month": "month",
        "day_of_year": "doy",
        "is_weekend": "weekend",
        "holiday_weight": "hol_wt",
        "is_bridge_day": "bridge",
        "is_christmas_shutdown": "xmas",
        "temp_c": "temp",
        "temp_c_mean": "temp",
        "solar_radiation_wm2": "solar",
        "solar_radiation_wm2_mean": "solar",
        "wind_speed_kmh": "wind",
        "wind_speed_kmh_mean": "wind",
    }
    renamed = corr_mat.rename(index=short_labels, columns=short_labels)

    fig, ax = plt.subplots(figsize=FIGSIZE_CORR_4_3)
    sns.heatmap(
        renamed,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        annot_kws={"size": 7.5},
        cbar_kws={"label": "Pearson r"},
        linewidths=0,
        ax=ax,
    )
    ax.grid(False)
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=45, labelsize=8.5)
    ax.tick_params(axis="y", rotation=0, labelsize=8.5)

    return _finalize_fig(fig, out_path, show=show)


def plot_eda_corr_hourly(hourly_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Hourly Correlation Matrix (2019-2023)."""
    hourly_cols = [TARGET_COL, *HOURLY_FULL_YEAR_COLS]
    return _plot_corr_heatmap(
        hourly_dev[hourly_cols].corr(),
        "Hourly Feature Correlation Matrix (2019–2023)",
        FIGURES_DIR / "eda_corr_hourly.pdf",
        show=show,
    )


def plot_eda_corr_daily(daily_dev: pd.DataFrame, *, show: bool = False) -> Path:
    """EDA Daily Correlation Matrix (2019-2023)."""
    daily_cols = [TARGET_COL, *DAILY_FULL_YEAR_COLS]
    return _plot_corr_heatmap(
        daily_dev[daily_cols].corr(),
        "Daily Feature Correlation Matrix (2019–2023)",
        FIGURES_DIR / "eda_corr_daily.pdf",
        show=show,
    )


def _plot_icl_context_scaling(
    val_models: dict[str, dict],
    *,
    task: str,
    x_labels: list[str],
    x_title: str,
    y_title: str,
    title: str,
    ref_models: list[tuple[str, str, str, str]],
    y_lim: tuple[float, float],
    offsets_by_model: dict[str, list[tuple[int, int]]],
    out_path: Path,
    show: bool = False,
) -> Path:
    fig, ax = plt.subplots(figsize=FIGSIZE_4_3)
    presets = ["3m", "1y", "max"]
    x_pos = np.arange(len(presets))

    for model_key, label, color, marker in [
        (f"{task}:timestral_209m", "Timestral-209M", "#1d3557", "o"),
        (f"{task}:timeh2o_v1", "TimeH2O-v1", "#e76f51", "s"),
    ]:
        offsets = offsets_by_model[model_key]
        sweep = val_models[model_key]["params"]["context_sweep"]
        by_preset = {entry["context_preset"]: entry["val_mae"] for entry in sweep}
        y_vals = [by_preset[p] for p in presets]
        ax.plot(x_pos, y_vals, marker=marker, lw=2.0, ms=6, color=color, label=label)
        for idx, yv in enumerate(y_vals):
            dx, dy = offsets[idx]
            ax.annotate(
                f"{yv:,.1f}",
                (x_pos[idx], yv),
                textcoords="offset points",
                xytext=(dx, dy),
                ha="center",
                fontsize=8.2,
                color=color,
            )

    for ref_key, ref_label, ref_color, ref_ls in ref_models:
        ref_mae = val_models[ref_key]["metrics"]["val_mae"]
        ax.axhline(
            ref_mae,
            color=ref_color,
            linestyle=ref_ls,
            lw=1.4,
            label=f"{ref_label} ({ref_mae:,.1f} MWh)",
        )

    ax.set_title(title)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(x_labels)
    ax.set_xlim(-0.32, len(presets) - 0.68)
    ax.set_xlabel(x_title)
    ax.set_ylabel(y_title)
    ax.set_ylim(*y_lim)
    ax.yaxis.set_major_formatter(COMMA_FMT)
    ax.grid(True, alpha=0.25)
    ax.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=8)

    return _finalize_fig(fig, out_path, show=show)


def _plot_regime_mae(
    val_models: dict[str, dict],
    *,
    task: str,
    models: list[tuple[str, str, str]],
    title: str,
    y_title: str,
    y_max: float,
    spike_threshold: float,
    out_path: Path,
    show: bool = False,
) -> Path:
    fig, ax = plt.subplots(figsize=FIGSIZE_4_3)
    metric_keys = ["val_mae_weekday", "val_mae_weekend", "val_mae_holiday"]
    metric_labels = ["Weekday", "Weekend", "Holiday"]
    gx = np.arange(len(metric_keys))
    width = 0.15

    for idx, (m_key, label, color) in enumerate(models):
        metrics = val_models[f"{task}:{m_key}"]["metrics"]
        vals = [metrics[k] for k in metric_keys]
        offset = (idx - (len(models) - 1) / 2.0) * width
        bars = ax.bar(gx + offset, vals, width=width, label=label, color=color, edgecolor="#333")
        for bar, val in zip(bars, vals):
            if val > spike_threshold:
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    val + y_max * 0.015,
                    f"{val:,.0f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.8,
                )

    ax.set_title(title)
    ax.set_xticks(gx)
    ax.set_xticklabels(metric_labels)
    ax.set_xlabel("Calendar Regime")
    ax.set_ylabel(y_title)
    ax.set_ylim(0, y_max)
    ax.yaxis.set_major_formatter(COMMA_FMT)
    ax.grid(True, axis="y", alpha=0.25)
    ax.legend(loc="upper left", frameon=True, framealpha=0.9, fontsize=8)

    return _finalize_fig(fig, out_path, show=show)


def _plot_test_shift(
    val_models: dict[str, dict],
    test_models: dict[str, dict],
    *,
    task: str,
    order: list[tuple[str, str]],
    x_title: str,
    title: str,
    x_lim: tuple[float, float],
    legend_loc: str,
    out_path: Path,
    show: bool = False,
) -> Path:
    fig, ax = plt.subplots(figsize=FIGSIZE_4_3)
    y_pos = np.arange(len(order))
    val_vals = [val_models[f"{task}:{k}"]["metrics"]["val_mae"] for k, _ in order]
    test_vals = [test_models[f"{task}:{k}"]["metrics"]["test_mae"] for k, _ in order]

    for idx, (vv, tv) in enumerate(zip(val_vals, test_vals)):
        ax.plot([vv, tv], [idx, idx], color="#adb5bd", lw=2.0, zorder=1)
    ax.scatter(val_vals, y_pos, color="#457b9d", s=50, zorder=2, label="Validation (2023)")
    ax.scatter(
        test_vals, y_pos, color="#d97706", marker="D", s=46, zorder=3, label="Locked Test (2024)"
    )

    ax.set_yticks(y_pos)
    ax.set_yticklabels([lbl for _, lbl in order])
    ax.invert_yaxis()
    ax.set_xlabel(x_title)
    ax.set_ylabel("Model")
    ax.set_title(title)
    ax.set_xlim(*x_lim)
    ax.xaxis.set_major_formatter(COMMA_FMT)
    ax.grid(True, axis="x", alpha=0.25)
    ax.legend(loc=legend_loc, frameon=True, framealpha=0.9)

    return _finalize_fig(fig, out_path, show=show)


def main() -> None:
    """Build all 17 compact 4:3 vector PDF figures for `report.md`."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    hourly_all = load_feature_dataset("hourly", repo_root=REPO_ROOT)
    daily_all = load_feature_dataset("daily", repo_root=REPO_ROOT)

    hourly_dev = hourly_all[hourly_all["year"] <= 2023].reset_index(drop=True)
    daily_dev = daily_all[daily_all["year"] <= 2023].reset_index(drop=True)

    val_models = _load_summary_models("val_2023")
    runs_csv = REPO_ROOT / "runs.csv"
    test_models = (
        _load_databricks_test_models(runs_csv)
        if runs_csv.is_file()
        else _load_summary_models("test_2024")
    )

    paths = [
        plot_eda_load_trend_hourly(hourly_dev),
        plot_eda_load_trend_daily(daily_dev),
        plot_eda_profile_by_category_hourly(hourly_dev),
        plot_eda_temp_response_hourly(hourly_dev),
        plot_eda_temp_response_daily(daily_dev),
        plot_eda_solar_heatmap_hourly(hourly_dev),
        plot_eda_solar_monthly_daily(daily_dev),
        plot_eda_calendar_regimes_hourly(hourly_dev),
        plot_eda_calendar_regimes_daily(daily_dev),
        plot_eda_corr_hourly(hourly_dev),
        plot_eda_corr_daily(daily_dev),
        _plot_icl_context_scaling(
            val_models,
            task="hourly",
            x_labels=["3m (2,184h)", "1y (8,760h)", "max (16k / 32k h)"],
            x_title="Historical Context Window (Hours)",
            y_title="Hourly Validation MAE (MWh)",
            title="Hourly ICL Context Scaling (val_2023)",
            ref_models=[
                ("hourly:spline_arx", "Spline-ARX", "#2a9d8f", "--"),
                ("hourly:lightgbm_linear", "LightGBM Linear", "#6c757d", ":"),
            ],
            y_lim=(770, 1100),
            offsets_by_model={
                "hourly:timestral_209m": [(0, -15), (0, -15), (0, -15)],
                "hourly:timeh2o_v1": [(0, 10), (0, 10), (0, 10)],
            },
            out_path=FIGURES_DIR / "val_2023_icl_context_hourly.pdf",
        ),
        _plot_icl_context_scaling(
            val_models,
            task="daily",
            x_labels=["3m (91d)", "1y (365d)", "max (1,461–1,825d)"],
            x_title="Historical Context Window (Days)",
            y_title="Daily Validation MAE (MWh)",
            title="Daily ICL Context Scaling (val_2023)",
            ref_models=[
                ("daily:sarimax", "SARIMAX", "#2a9d8f", "--"),
                ("daily:lightgbm_linear", "LightGBM Linear", "#6c757d", ":"),
            ],
            y_lim=(16500, 27200),
            offsets_by_model={
                "daily:timestral_209m": [(0, 11), (0, -15), (0, -15)],
                "daily:timeh2o_v1": [(-16, -20), (0, 10), (0, 10)],
            },
            out_path=FIGURES_DIR / "val_2023_icl_context_daily.pdf",
        ),
        _plot_regime_mae(
            val_models,
            task="hourly",
            models=[
                ("timestral_209m", "Timestral-209M", "#1d3557"),
                ("timeh2o_v1", "TimeH2O-v1", "#e76f51"),
                ("spline_arx", "Spline-ARX", "#2a9d8f"),
                ("lightgbm_linear", "LightGBM Lin.", "#457b9d"),
                ("xgboost", "XGBoost", "#e9c46a"),
            ],
            title="Hourly Validation MAE by Calendar Regime (2023)",
            y_title="Hourly Validation MAE (MWh)",
            y_max=4150,
            spike_threshold=2500,
            out_path=FIGURES_DIR / "val_2023_regime_mae_hourly.pdf",
        ),
        _plot_regime_mae(
            val_models,
            task="daily",
            models=[
                ("timestral_209m", "Timestral-209M", "#1d3557"),
                ("timeh2o_v1", "TimeH2O-v1", "#e76f51"),
                ("sarimax", "SARIMAX", "#2a9d8f"),
                ("lightgbm_linear", "LightGBM Lin.", "#457b9d"),
                ("xgboost", "XGBoost", "#e9c46a"),
            ],
            title="Daily Validation MAE by Calendar Regime (2023)",
            y_title="Daily Validation MAE (MWh)",
            y_max=102000,
            spike_threshold=60000,
            out_path=FIGURES_DIR / "val_2023_regime_mae_daily.pdf",
        ),
        _plot_test_shift(
            val_models,
            test_models,
            task="hourly",
            order=[
                ("timestral_209m", "Timestral-209M"),
                ("timeh2o_v1", "TimeH2O-v1"),
                ("spline_arx", "Spline-ARX"),
                ("ridge_arx", "Ridge-ARX"),
                ("lightgbm_linear", "LightGBM Lin."),
                ("lightgbm", "LightGBM"),
                ("random_forest", "Random Forest"),
                ("catboost", "CatBoost"),
                ("xgboost", "XGBoost"),
            ],
            x_title="Hourly MAE (MWh)",
            title="Hourly MAE Shift: 2023 Validation vs. 2024 Locked Test",
            x_lim=(780, 1320),
            legend_loc="lower left",
            out_path=FIGURES_DIR / "test_2024_shift_hourly.pdf",
        ),
        _plot_test_shift(
            val_models,
            test_models,
            task="daily",
            order=[
                ("sarimax", "SARIMAX"),
                ("catboost", "CatBoost"),
                ("spline_arx", "Spline-ARX"),
                ("timestral_209m", "Timestral-209M"),
                ("xgboost", "XGBoost"),
                ("ridge_arx", "Ridge-ARX"),
                ("random_forest", "Random Forest"),
                ("lightgbm_linear", "LightGBM Lin."),
                ("timeh2o_v1", "TimeH2O-v1"),
                ("lightgbm", "LightGBM"),
            ],
            x_title="Daily MAE (MWh)",
            title="Daily MAE Shift: 2023 Validation vs. 2024 Locked Test",
            x_lim=(17500, 33800),
            legend_loc="upper right",
            out_path=FIGURES_DIR / "test_2024_shift_daily.pdf",
        ),
    ]
    for path in paths:
        print(f"Saved {path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
