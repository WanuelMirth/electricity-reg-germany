# electricity-reg-germany

Day-ahead forecasting of German electricity grid load (`Netzlast [MWh]`) across hourly ($H = 24\text{h}$) and daily ($H = 1\text{d}$) horizons using SMARD consumption records (2019–2024), population-weighted Open-Meteo weather data, and state-weighted German calendar features.

**Team:**
- Manuel Wirth ([@WanuelMirth](https://github.com/WanuelMirth))
- Nishit Suthar ([@Nishitsuthar](https://github.com/Nishitsuthar))
- Romeo Türemis ([@rmtrms](https://github.com/rmtrms))

## Task & Evaluation Setup

- **Two resolutions, one leak-free protocol:** Both hourly (next 24 local hours) and daily (next calendar-day total) models run through one shared local-midnight rolling-origin backtester (`date_local < origin_date` for past observations; target columns stripped from future inputs).
- **Two-stage temporal split:**
  - **2023 validation (`val_2023`):** Trained/tuned on `2019–2022` and evaluated across all 365 days of `2023` locally on CPU and an NVIDIA GTX 1080 Ti GPU.
  - **Locked 2024 test (`test_2024`):** Configurations frozen from `2023` validation (`src/evaluation/frozen.py`, no re-tuning), refitted on `2019–2023`, and evaluated end-to-end across all 366 days of `2024` on Azure Databricks Serverless CPU tracked in MLflow.
- **Weather:** All models use historical observed weather (`weather_mode=observed_historical`) rather than archived day-ahead weather forecasts; reported accuracy therefore measures retrospective performance under known weather.

## Model Families

| Family | Models |
| --- | --- |
| **Baselines** | `naive_day_before`, `seasonal_naive_week_before` |
| **Tree-Based** | `random_forest`, `xgboost`, `lightgbm`, `lightgbm_linear`, `catboost` |
| **Autoregressive** | `ridge_arx`, `spline_arx`, `sarimax` |
| **Zero-Shot ICL** | `timestral_209m`, `timeh2o_v1` |

## Locked 2024 Test Results (`test_2024`, Azure Databricks)

Full metrics (`MAPE`, `sMAPE`, `MASE`) are in [`results/test_leaderboard.md`](results/test_leaderboard.md); 2023 validation results and takeaways are in [`results/validation_leaderboard.md`](results/validation_leaderboard.md) and [`results/validation_findings.md`](results/validation_findings.md).

### Hourly ($H = 24\text{h}$, 8,784 rows)

| Rank | Model | Family | MAE (MWh) | RMSE (MWh) | Weekday MAE | Weekend MAE | Holiday MAE |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `timestral_209m` | icl | **968.2** | **1,335.9** | 939.1 | **933.1** | 1,962.8 |
| 2 | `timeh2o_v1` | icl | 1,044.3 | 1,683.5 | **933.2** | 941.8 | 4,547.7 |
| 3 | `spline_arx` | ar | 1,083.7 | 1,522.8 | 1,059.8 | 1,048.1 | 1,965.4 |
| 4 | `ridge_arx` | ar | 1,092.5 | 1,541.2 | 1,063.1 | 1,064.0 | 2,033.0 |
| 5 | `lightgbm_linear` | tree | 1,196.6 | 1,549.6 | 1,158.2 | 1,212.3 | 1,922.8 |
| 6 | `lightgbm` | tree | 1,206.6 | 1,558.0 | 1,178.1 | 1,214.4 | **1,782.7** |
| 7 | `random_forest` | tree | 1,232.7 | 1,633.8 | 1,212.8 | 1,201.3 | 1,983.2 |
| 8 | `catboost` | tree | 1,238.6 | 1,635.4 | 1,218.1 | 1,205.6 | 2,019.9 |
| 9 | `xgboost` | tree | 1,247.0 | 1,652.5 | 1,205.8 | 1,255.9 | 2,103.0 |
| 10 | `naive_week_before` | baseline | 2,643.0 | 4,089.5 | 2,533.6 | 2,156.8 | 9,734.8 |
| 11 | `naive_day_before` | baseline | 3,942.2 | 5,896.9 | 3,375.0 | 5,116.4 | 5,784.0 |

### Daily ($H = 1\text{d}$, 366 rows)

| Rank | Model | Family | MAE (MWh) | RMSE (MWh) | Weekday MAE | Weekend MAE | Holiday MAE |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1 | `sarimax` | ar | **21,142.5** | 30,175.8 | 20,669.5 | **19,588.9** | 46,622.4 |
| 2 | `catboost` | tree | 22,112.8 | **29,370.1** | 21,377.6 | 22,829.0 | **32,118.2** |
| 3 | `spline_arx` | ar | 22,218.2 | 32,303.9 | 20,923.1 | 22,888.0 | 45,435.0 |
| 4 | `timestral_209m` | icl | 22,618.1 | 30,321.4 | 20,440.3 | 24,443.4 | 55,054.4 |
| 5 | `xgboost` | tree | 22,897.6 | 30,919.8 | 22,367.8 | 22,635.7 | 37,463.9 |
| 6 | `ridge_arx` | ar | 23,257.1 | 33,145.0 | 21,765.0 | 24,232.4 | 48,084.0 |
| 7 | `random_forest` | tree | 23,318.7 | 31,650.3 | 22,905.7 | 22,743.1 | 38,184.7 |
| 8 | `lightgbm_linear` | tree | 23,373.0 | 32,517.8 | 21,944.1 | 22,245.8 | 66,634.3 |
| 9 | `timeh2o_v1` | icl | 23,541.3 | 33,028.3 | **20,411.1** | 25,073.2 | 80,484.5 |
| 10 | `lightgbm` | tree | 24,283.5 | 33,177.0 | 22,250.0 | 26,541.0 | 49,341.9 |
| 11 | `naive_week_before` | baseline | 57,715.7 | 89,643.6 | 54,813.2 | 46,383.8 | 231,083.9 |
| 12 | `naive_day_before` | baseline | 88,231.1 | 124,177.8 | 73,644.6 | 118,256.7 | 137,190.4 |

## Key Findings

- **Resolution determines the best family:** Zero-shot `timestral_209m` (32k context) led hourly forecasting in both 2023 (824.2 MWh) and 2024 (968.2 MWh), ~10.7% ahead of the best classical hourly model (`spline_arx`). On daily totals (where context caps at 2,191 steps), all ten learned and ICL models compressed into a tight 21.1–24.3 GWh/day band in 2024 led by `sarimax`, `catboost`, and `spline_arx`.
- **Training range & tree recovery:** Including low-load 2023 in `2019–2023` training removed the downward extrapolation penalty that had hurt axis-aligned trees in 2023, cutting daily tree MAE by 13.8%–24.9% in 2024.
- **Accuracy vs. compute cost:** Classical models run in seconds to a few minutes on CPU, whereas hourly `timestral_209m` took ~32 minutes on a local GTX 1080 Ti GPU versus ~25.0 hours on Azure Databricks Serverless CPU (producing identical forecasts).
- **Holidays remain the main weakness:** Major German public holidays drive the largest errors across all model families, especially for `timeh2o_v1` despite its strong weekday accuracy.

## Repository Structure

```text
.github/workflows/ci-cd.yml   Lint, pytest, and Azure Databricks sync/deploy workflow
data/                         Raw SMARD CSVs, Open-Meteo cache, and processed feature CSVs
notebooks/                    Raw data audit and 2019–2023 EDA notebooks
figures/                      Vector PDF figures generated for the project report
src/
  data_loader.py              SMARD loader with Europe/Berlin DST handling
  weather.py, features.py     5-hub Open-Meteo weather & German calendar/lag builders
  evaluation/                 Splits, frozen val_2023 loader, metrics, and diagnostic plots
  models/                     BaseForecaster, backtester, baselines, trees, AR, and ICL models
  tracking/                   Portable local/Databricks MLflow logging & leaderboard renderer
scripts/                      CLI runners (baselines, trees, AR, ICL, test_2024), leaderboard,
                              figure generator, and Databricks Serverless job scripts
terraform/                    Terraform IaC for Azure Databricks & Unity Catalog
results/                      val_2023/ & test_2024/ JSON summaries and Markdown leaderboards
tests/                        Pytest unit tests
```

## Setup & Running

Requires Python 3.13 and [`uv`](https://docs.astral.sh/uv/).

```powershell
# Install dependencies (add --extra icl for GPU/ICL foundation models)
uv sync

# Run 2023 validation per model family (logs to local MLflow SQLite DB)
uv run python scripts/run_baselines.py
uv run python scripts/run_trees.py
uv run python scripts/run_autoregressive.py
uv run --extra icl python scripts/run_icl.py

# Unified locked 2024 test run (preflight check, then full execution)
uv run --extra icl python scripts/run_test_2024.py --dry-run
uv run --extra icl python scripts/run_test_2024.py --allow-test

# Rebuild Markdown leaderboards and report PDF figures
uv run python scripts/build_leaderboard.py --split test_2024
uv run python scripts/generate_report_figures.py

# Inspect local MLflow runs & plots, and run lint/tests
uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db
uv run ruff check .
uv run pytest
```

For cloud execution, merging into `main` syncs the repo to Azure Databricks and deploys the frozen-config Serverless `test_2024` workflow defined in `scripts/databricks/deploy_jobs.py` and `.github/workflows/ci-cd.yml`.

## Data & License Attribution

- **Load data:** Bundesnetzagentur | SMARD.de (`data/smard-user-guide-09-2021-data.pdf`).
- **Weather data:** Open-Meteo historical archive API.
- **ICL models:** `mistralai/Timestral-209M` (Modified MIT weights / Apache 2.0 code) and `h2oai/timeh2o-v1` (H2O Model Non-Commercial License v1.0).
