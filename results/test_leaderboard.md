# Test Leaderboard (2024)

Primary metric: `test_mae` (MWh, lower is better). Generated from `results/test_2024/*.json`.

## Hourly (H = 24h)

| Rank | Model | Family | MAE (MWh) | RMSE (MWh) | MAPE (%) | sMAPE (%) | MASE | Weekday MAE | Weekend MAE | Holiday MAE | Source | Commit |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `timestral_209m` | icl | 968.2 | 1,335.9 | 1.86 | 1.85 | 0.393 | 939.1 | 933.1 | 1,962.8 | `icl_hourly.json` | `eb8c739` |
| 2 | `timeh2o_v1` | icl | 1,044.3 | 1,683.5 | 2.03 | 2.01 | 0.424 | 933.2 | 941.8 | 4,547.7 | `icl_hourly.json` | `eb8c739` |
| 3 | `spline_arx` | autoregressive | 1,083.7 | 1,522.8 | 2.06 | 2.06 | 0.440 | 1,059.8 | 1,048.1 | 1,965.4 | `autoregressive_hourly.json` | `eb8c739` |
| 4 | `ridge_arx` | autoregressive | 1,092.5 | 1,541.2 | 2.08 | 2.08 | 0.443 | 1,063.1 | 1,064.0 | 2,033.0 | `autoregressive_hourly.json` | `eb8c739` |
| 5 | `lightgbm_linear` | tree | 1,196.6 | 1,549.6 | 2.30 | 2.31 | 0.486 | 1,158.2 | 1,212.3 | 1,922.8 | `trees_hourly.json` | `eb8c739` |
| 6 | `lightgbm` | tree | 1,206.6 | 1,558.0 | 2.31 | 2.33 | 0.490 | 1,178.1 | 1,214.4 | 1,782.7 | `trees_hourly.json` | `eb8c739` |
| 7 | `random_forest` | tree | 1,232.7 | 1,633.8 | 2.36 | 2.36 | 0.500 | 1,212.8 | 1,201.3 | 1,983.2 | `trees_hourly.json` | `eb8c739` |
| 8 | `catboost` | tree | 1,238.6 | 1,635.4 | 2.38 | 2.38 | 0.503 | 1,218.1 | 1,205.6 | 2,019.9 | `trees_hourly.json` | `eb8c739` |
| 9 | `xgboost` | tree | 1,247.0 | 1,652.5 | 2.40 | 2.40 | 0.506 | 1,205.8 | 1,255.9 | 2,103.0 | `trees_hourly.json` | `eb8c739` |
| 10 | `seasonal_naive_week_before` | baseline | 2,643.0 | 4,089.5 | 5.11 | 5.08 | 1.073 | 2,533.6 | 2,156.8 | 9,734.8 | `baselines_hourly.json` | `eb8c739` |
| 11 | `naive_day_before` | baseline | 3,942.2 | 5,896.9 | 7.61 | 7.66 | 1.600 | 3,375.0 | 5,116.4 | 5,784.0 | `baselines_hourly.json` | `eb8c739` |

## Daily (H = 1d)

| Rank | Model | Family | MAE (MWh) | RMSE (MWh) | MAPE (%) | sMAPE (%) | MASE | Weekday MAE | Weekend MAE | Holiday MAE | Source | Commit |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 1 | `sarimax` | autoregressive | 21,142.5 | 30,175.8 | 1.71 | 1.71 | 0.393 | 20,669.5 | 19,588.9 | 46,622.4 | `autoregressive_daily.json` | `eb8c739` |
| 2 | `catboost` | tree | 22,112.8 | 29,370.1 | 1.77 | 1.77 | 0.411 | 21,377.6 | 22,829.0 | 32,118.2 | `trees_daily.json` | `eb8c739` |
| 3 | `spline_arx` | autoregressive | 22,218.2 | 32,303.9 | 1.80 | 1.80 | 0.413 | 20,923.1 | 22,888.0 | 45,435.0 | `autoregressive_daily.json` | `eb8c739` |
| 4 | `timestral_209m` | icl | 22,618.1 | 30,321.4 | 1.83 | 1.83 | 0.421 | 20,440.3 | 24,443.4 | 55,054.4 | `icl_daily.json` | `eb8c739` |
| 5 | `xgboost` | tree | 22,897.6 | 30,919.8 | 1.83 | 1.82 | 0.426 | 22,367.8 | 22,635.7 | 37,463.9 | `trees_daily.json` | `eb8c739` |
| 6 | `ridge_arx` | autoregressive | 23,257.1 | 33,145.0 | 1.89 | 1.88 | 0.433 | 21,765.0 | 24,232.4 | 48,084.0 | `autoregressive_daily.json` | `eb8c739` |
| 7 | `random_forest` | tree | 23,318.7 | 31,650.3 | 1.87 | 1.86 | 0.434 | 22,905.7 | 22,743.1 | 38,184.7 | `trees_daily.json` | `eb8c739` |
| 8 | `lightgbm_linear` | tree | 23,373.0 | 32,517.8 | 1.89 | 1.88 | 0.435 | 21,944.1 | 22,245.8 | 66,634.3 | `trees_daily.json` | `eb8c739` |
| 9 | `timeh2o_v1` | icl | 23,541.3 | 33,028.3 | 1.92 | 1.91 | 0.438 | 20,411.1 | 25,073.2 | 80,484.5 | `icl_daily.json` | `eb8c739` |
| 10 | `lightgbm` | tree | 24,283.5 | 33,177.0 | 1.95 | 1.95 | 0.452 | 22,250.0 | 26,541.0 | 49,341.9 | `trees_daily.json` | `eb8c739` |
| 11 | `seasonal_naive_week_before` | baseline | 57,715.7 | 89,643.6 | 4.67 | 4.64 | 1.073 | 54,813.2 | 46,383.8 | 231,083.9 | `baselines_daily.json` | `eb8c739` |
| 12 | `naive_day_before` | baseline | 88,231.1 | 124,177.8 | 7.22 | 7.27 | 1.641 | 73,644.6 | 118,256.7 | 137,190.4 | `baselines_daily.json` | `eb8c739` |
