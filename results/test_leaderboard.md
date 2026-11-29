# Test Leaderboard (2024)

Primary metric: `test_mae` (MWh, lower is better). Generated from `results/test_2024/*.json`.

## Hourly (H = 24h)

| Rank | Model | Family | MAE (MWh) | RMSE (MWh) | MAPE (%) | sMAPE (%) | MASE | Weekday MAE | Weekend MAE | Holiday MAE | Source | Commit |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `timestral_209m` | icl | 968.2 | 1,335.9 | 1.86 | 1.85 | 0.393 | 939.1 | 933.1 | 1,962.8 | `icl_hourly.json` | `55e605b` |
| 2 | `timeh2o_v1` | icl | 1,044.3 | 1,683.5 | 2.03 | 2.01 | 0.424 | 933.2 | 941.8 | 4,547.7 | `icl_hourly.json` | `55e605b` |
| 3 | `spline_arx` | autoregressive | 1,081.4 | 1,506.5 | 2.05 | 2.06 | 0.439 | 1,039.8 | 1,082.0 | 2,025.8 | `autoregressive_hourly.json` | `55e605b` |
| 4 | `ridge_arx` | autoregressive | 1,082.1 | 1,522.7 | 2.06 | 2.07 | 0.439 | 1,018.1 | 1,132.9 | 2,062.1 | `autoregressive_hourly.json` | `55e605b` |
| 5 | `lightgbm_linear` | tree | 1,170.3 | 1,526.3 | 2.25 | 2.26 | 0.475 | 1,128.7 | 1,186.9 | 1,964.0 | `trees_hourly.json` | `55e605b` |
| 6 | `catboost` | tree | 1,185.6 | 1,548.1 | 2.28 | 2.28 | 0.481 | 1,154.4 | 1,168.7 | 2,055.5 | `trees_hourly.json` | `55e605b` |
| 7 | `xgboost` | tree | 1,207.9 | 1,570.3 | 2.32 | 2.33 | 0.490 | 1,168.0 | 1,234.7 | 1,866.8 | `trees_hourly.json` | `55e605b` |
| 8 | `lightgbm` | tree | 1,218.7 | 1,564.8 | 2.34 | 2.35 | 0.495 | 1,184.8 | 1,242.7 | 1,765.7 | `trees_hourly.json` | `55e605b` |
| 9 | `random_forest` | tree | 1,276.7 | 1,705.5 | 2.45 | 2.44 | 0.518 | 1,253.9 | 1,236.8 | 2,173.7 | `trees_hourly.json` | `55e605b` |
| 10 | `seasonal_naive_week_before` | baseline | 2,643.0 | 4,089.5 | 5.11 | 5.08 | 1.073 | 2,533.6 | 2,156.8 | 9,734.8 | `baselines_hourly.json` | `55e605b` |
| 11 | `naive_day_before` | baseline | 3,942.2 | 5,896.9 | 7.61 | 7.66 | 1.600 | 3,375.0 | 5,116.4 | 5,784.0 | `baselines_hourly.json` | `55e605b` |

## Daily (H = 1d)

| Rank | Model | Family | MAE (MWh) | RMSE (MWh) | MAPE (%) | sMAPE (%) | MASE | Weekday MAE | Weekend MAE | Holiday MAE | Source | Commit |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `sarimax` | autoregressive | 21,163.8 | 30,210.8 | 1.71 | 1.71 | 0.394 | 20,667.6 | 19,637.6 | 46,913.8 | `autoregressive_daily.json` | `55e605b` |
| 2 | `xgboost` | tree | 21,309.0 | 28,086.3 | 1.72 | 1.72 | 0.396 | 19,324.9 | 24,522.1 | 36,203.5 | `trees_daily.json` | `55e605b` |
| 3 | `catboost` | tree | 21,523.7 | 28,227.5 | 1.72 | 1.72 | 0.400 | 20,391.8 | 23,604.7 | 27,675.7 | `trees_daily.json` | `55e605b` |
| 4 | `spline_arx` | autoregressive | 22,514.5 | 32,398.0 | 1.83 | 1.84 | 0.419 | 19,638.2 | 27,076.4 | 45,015.0 | `autoregressive_daily.json` | `55e605b` |
| 5 | `timestral_209m` | icl | 22,618.1 | 30,321.4 | 1.83 | 1.83 | 0.421 | 20,440.3 | 24,443.4 | 55,054.4 | `icl_daily.json` | `55e605b` |
| 6 | `lightgbm_linear` | tree | 23,273.6 | 32,370.6 | 1.88 | 1.87 | 0.433 | 21,918.2 | 21,950.3 | 66,712.2 | `trees_daily.json` | `55e605b` |
| 7 | `ridge_arx` | autoregressive | 23,286.7 | 33,384.3 | 1.89 | 1.90 | 0.433 | 20,653.3 | 27,091.7 | 47,401.2 | `autoregressive_daily.json` | `55e605b` |
| 8 | `lightgbm` | tree | 23,511.8 | 31,043.0 | 1.90 | 1.90 | 0.437 | 21,511.4 | 26,114.1 | 44,553.3 | `trees_daily.json` | `55e605b` |
| 9 | `timeh2o_v1` | icl | 23,541.3 | 33,028.4 | 1.92 | 1.91 | 0.438 | 20,411.1 | 25,073.2 | 80,484.5 | `icl_daily.json` | `55e605b` |
| 10 | `random_forest` | tree | 24,061.0 | 32,619.9 | 1.93 | 1.92 | 0.447 | 23,772.6 | 23,329.4 | 37,558.8 | `trees_daily.json` | `55e605b` |
| 11 | `seasonal_naive_week_before` | baseline | 57,715.7 | 89,643.6 | 4.67 | 4.64 | 1.073 | 54,813.2 | 46,383.8 | 231,083.9 | `baselines_daily.json` | `55e605b` |
| 12 | `naive_day_before` | baseline | 88,231.1 | 124,177.8 | 7.22 | 7.27 | 1.641 | 73,644.6 | 118,256.7 | 137,190.4 | `baselines_daily.json` | `55e605b` |
