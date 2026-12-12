# Weight tuning for the 4 final models

Models: lgbm+sarimax, catboost+ols, xgb+ols, rf. Blend = weighted average of their price predictions.

'tuning' = the rows the weights were fitted on (models never trained on them). 'test' = later months. MdAPE = median absolute % error. 'loss' = root mean squared error of log price (rows within 0.5x-2x of the blend). `grid_on_train_rows (WRONG)` tunes on the training rows themselves and is shown only as a warning.

## A frozen: train months 1-5, tune months 6-8, test Sep-Oct

| method | weights (lgbm+sarimax / catboost+ols / xgb+ols / rf) | tuning MdAPE | tuning loss | test MdAPE | test loss | test MAPE(normal) |
|---|---|---|---|---|---|---|
| equal4 | 0.25 / 0.25 / 0.25 / 0.25 | 1.87 | 0.0308 | 2.12 | 0.0303 | 2.44 |
| blend3_no_rf | 0.33 / 0.33 / 0.33 / 0.00 | 2.00 | 0.0313 | 2.73 | 0.0340 | 2.90 |
| only_lgbm+sarimax | 1.00 / 0.00 / 0.00 / 0.00 | 1.93 | 0.0319 | 1.92 | 0.0280 | 2.23 |
| only_catboost+ols | 0.00 / 1.00 / 0.00 / 0.00 | 2.19 | 0.0325 | 3.29 | 0.0392 | 3.42 |
| only_xgb+ols | 0.00 / 0.00 / 1.00 / 0.00 | 2.27 | 0.0376 | 3.33 | 0.0400 | 3.46 |
| only_rf | 0.00 / 0.00 / 0.00 / 1.00 | 2.27 | 0.0494 | 1.77 | 0.0427 | 2.85 |
| grid | 0.45 / 0.20 / 0.00 / 0.35 | 1.79 | 0.0316 | 1.67 | 0.0281 | 2.13 |
| random | 0.42 / 0.17 / 0.03 / 0.38 | 1.78 | 0.0321 | 1.64 | 0.0284 | 2.13 |
| gradient | 0.51 / 0.36 / 0.00 / 0.12 | 1.85 | 0.0294 | 2.13 | 0.0292 | 2.38 |
| nnls | 0.32 / 0.64 / 0.00 / 0.04 | 1.96 | 0.0299 | 2.65 | 0.0334 | 2.83 |
| grid_on_train_rows (WRONG) | 0.00 / 0.00 / 0.05 / 0.95 | 2.20 | 0.0477 | 1.70 | 0.0411 | 2.73 |

## A frozen: train months 1-6, tune months 7-8, test Sep-Oct

| method | weights (lgbm+sarimax / catboost+ols / xgb+ols / rf) | tuning MdAPE | tuning loss | test MdAPE | test loss | test MAPE(normal) |
|---|---|---|---|---|---|---|
| equal4 | 0.25 / 0.25 / 0.25 / 0.25 | 3.08 | 0.0414 | 4.29 | 0.0462 | 4.31 |
| blend3_no_rf | 0.33 / 0.33 / 0.33 / 0.00 | 3.94 | 0.0477 | 5.72 | 0.0588 | 5.70 |
| only_lgbm+sarimax | 1.00 / 0.00 / 0.00 / 0.00 | 3.51 | 0.0447 | 4.71 | 0.0504 | 4.70 |
| only_catboost+ols | 0.00 / 1.00 / 0.00 / 0.00 | 4.29 | 0.0502 | 6.18 | 0.0637 | 6.21 |
| only_xgb+ols | 0.00 / 0.00 / 1.00 / 0.00 | 4.23 | 0.0529 | 6.27 | 0.0640 | 6.23 |
| only_rf | 0.00 / 0.00 / 0.00 / 1.00 | 2.09 | 0.0382 | 1.52 | 0.0260 | 1.93 |
| grid | 0.20 / 0.00 / 0.00 / 0.80 | 2.02 | 0.0359 | 1.58 | 0.0252 | 1.94 |
| random | 0.15 / 0.02 / 0.03 / 0.80 | 2.03 | 0.0359 | 1.62 | 0.0255 | 1.97 |
| gradient | 0.28 / 0.01 / 0.00 / 0.71 | 2.05 | 0.0355 | 1.73 | 0.0262 | 2.07 |
| nnls | 0.35 / 0.56 / 0.00 / 0.09 | 3.60 | 0.0444 | 5.10 | 0.0534 | 5.11 |
| grid_on_train_rows (WRONG) | 0.00 / 0.00 / 0.05 / 0.95 | 2.07 | 0.0376 | 1.49 | 0.0255 | 1.91 |

## A frozen: train months 1-7, tune months 8-8, test Sep-Oct

| method | weights (lgbm+sarimax / catboost+ols / xgb+ols / rf) | tuning MdAPE | tuning loss | test MdAPE | test loss | test MAPE(normal) |
|---|---|---|---|---|---|---|
| equal4 | 0.25 / 0.25 / 0.25 / 0.25 | 2.17 | 0.0328 | 1.28 | 0.0200 | 1.54 |
| blend3_no_rf | 0.33 / 0.33 / 0.33 / 0.00 | 2.14 | 0.0323 | 1.42 | 0.0220 | 1.70 |
| only_lgbm+sarimax | 1.00 / 0.00 / 0.00 / 0.00 | 2.59 | 0.0385 | 1.82 | 0.0262 | 2.10 |
| only_catboost+ols | 0.00 / 1.00 / 0.00 / 0.00 | 2.01 | 0.0293 | 1.42 | 0.0221 | 1.69 |
| only_xgb+ols | 0.00 / 0.00 / 1.00 / 0.00 | 2.12 | 0.0393 | 1.41 | 0.0229 | 1.72 |
| only_rf | 0.00 / 0.00 / 0.00 / 1.00 | 2.89 | 0.0444 | 1.43 | 0.0238 | 1.78 |
| grid | 0.00 / 0.85 / 0.15 / 0.00 | 1.96 | 0.0287 | 1.39 | 0.0217 | 1.66 |
| random | 0.02 / 0.75 / 0.21 / 0.02 | 1.96 | 0.0288 | 1.37 | 0.0214 | 1.64 |
| gradient | 0.00 / 0.79 / 0.20 / 0.00 | 1.96 | 0.0287 | 1.39 | 0.0216 | 1.65 |
| nnls | 0.06 / 0.81 / 0.13 / 0.00 | 1.97 | 0.0289 | 1.39 | 0.0217 | 1.66 |
| grid_on_train_rows (WRONG) | 0.00 / 0.00 / 0.05 / 0.95 | 2.80 | 0.0434 | 1.39 | 0.0232 | 1.74 |

## WA tune May-Jul, test Aug-Oct

| method | weights (lgbm+sarimax / catboost+ols / xgb+ols / rf) | tuning MdAPE | tuning loss | test MdAPE | test loss | test MAPE(normal) |
|---|---|---|---|---|---|---|
| equal4 | 0.25 / 0.25 / 0.25 / 0.25 | 1.87 | 0.0357 | 1.75 | 0.0302 | 2.28 |
| blend3_no_rf | 0.33 / 0.33 / 0.33 / 0.00 | 1.96 | 0.0341 | 1.85 | 0.0326 | 2.46 |
| only_lgbm+sarimax | 1.00 / 0.00 / 0.00 / 0.00 | 2.04 | 0.0356 | 1.98 | 0.0331 | 2.53 |
| only_catboost+ols | 0.00 / 1.00 / 0.00 / 0.00 | 2.04 | 0.0357 | 1.98 | 0.0339 | 2.60 |
| only_xgb+ols | 0.00 / 0.00 / 1.00 / 0.00 | 2.14 | 0.0393 | 1.96 | 0.0371 | 2.69 |
| only_rf | 0.00 / 0.00 / 0.00 / 1.00 | 2.42 | 0.0620 | 2.02 | 0.0346 | 2.59 |
| grid | 0.35 / 0.15 / 0.10 / 0.40 | 1.84 | 0.0387 | 1.70 | 0.0294 | 2.21 |
| random | 0.37 / 0.25 / 0.04 / 0.34 | 1.84 | 0.0369 | 1.71 | 0.0292 | 2.21 |
| gradient | 0.48 / 0.43 / 0.00 / 0.09 | 1.90 | 0.0330 | 1.80 | 0.0308 | 2.35 |
| nnls | 0.46 / 0.54 / 0.00 / 0.00 | 1.94 | 0.0330 | 1.85 | 0.0318 | 2.43 |

## WB tune May-Aug, test Sep-Oct

| method | weights (lgbm+sarimax / catboost+ols / xgb+ols / rf) | tuning MdAPE | tuning loss | test MdAPE | test loss | test MAPE(normal) |
|---|---|---|---|---|---|---|
| equal4 | 0.25 / 0.25 / 0.25 / 0.25 | 2.12 | 0.0376 | 1.38 | 0.0213 | 1.64 |
| blend3_no_rf | 0.33 / 0.33 / 0.33 / 0.00 | 2.27 | 0.0377 | 1.40 | 0.0219 | 1.68 |
| only_lgbm+sarimax | 1.00 / 0.00 / 0.00 / 0.00 | 2.36 | 0.0387 | 1.52 | 0.0232 | 1.81 |
| only_catboost+ols | 0.00 / 1.00 / 0.00 / 0.00 | 2.35 | 0.0391 | 1.54 | 0.0238 | 1.83 |
| only_xgb+ols | 0.00 / 0.00 / 1.00 / 0.00 | 2.43 | 0.0434 | 1.53 | 0.0245 | 1.85 |
| only_rf | 0.00 / 0.00 / 0.00 / 1.00 | 2.56 | 0.0585 | 1.70 | 0.0269 | 2.07 |
| grid | 0.30 / 0.20 / 0.05 / 0.45 | 2.07 | 0.0400 | 1.38 | 0.0213 | 1.65 |
| random | 0.30 / 0.20 / 0.07 / 0.44 | 2.06 | 0.0398 | 1.38 | 0.0213 | 1.65 |
| gradient | 0.45 / 0.38 / 0.00 / 0.17 | 2.15 | 0.0360 | 1.37 | 0.0210 | 1.63 |
| nnls | 0.46 / 0.54 / 0.00 / 0.00 | 2.26 | 0.0365 | 1.39 | 0.0217 | 1.68 |

## WC tune May-Sep, test Oct

| method | weights (lgbm+sarimax / catboost+ols / xgb+ols / rf) | tuning MdAPE | tuning loss | test MdAPE | test loss | test MAPE(normal) |
|---|---|---|---|---|---|---|
| equal4 | 0.25 / 0.25 / 0.25 / 0.25 | 1.93 | 0.0350 | 1.37 | 0.0212 | 1.64 |
| blend3_no_rf | 0.33 / 0.33 / 0.33 / 0.00 | 2.07 | 0.0354 | 1.32 | 0.0209 | 1.60 |
| only_lgbm+sarimax | 1.00 / 0.00 / 0.00 / 0.00 | 2.18 | 0.0364 | 1.41 | 0.0221 | 1.70 |
| only_catboost+ols | 0.00 / 1.00 / 0.00 / 0.00 | 2.15 | 0.0367 | 1.48 | 0.0229 | 1.77 |
| only_xgb+ols | 0.00 / 0.00 / 1.00 / 0.00 | 2.21 | 0.0405 | 1.48 | 0.0234 | 1.77 |
| only_rf | 0.00 / 0.00 / 0.00 / 1.00 | 2.25 | 0.0536 | 1.97 | 0.0295 | 2.31 |
| grid | 0.35 / 0.20 / 0.00 / 0.45 | 1.86 | 0.0370 | 1.43 | 0.0218 | 1.69 |
| random | 0.34 / 0.15 / 0.04 / 0.48 | 1.87 | 0.0377 | 1.44 | 0.0221 | 1.71 |
| gradient | 0.45 / 0.37 / 0.00 / 0.19 | 1.95 | 0.0338 | 1.33 | 0.0205 | 1.58 |
| nnls | 0.52 / 0.46 / 0.00 / 0.02 | 2.05 | 0.0341 | 1.31 | 0.0206 | 1.58 |

## Decision rule (design B)

Tuned weights are adopted only if they beat equal weights in all 3 scenarios and the mean improvement is at least 0.03 points.

| method | test MdAPE minus equal4 in WA / WB / WC | mean | verdict |
|---|---|---|---|
| grid | -0.05 / +0.00 / +0.05 | +0.001 | keep equal weights |
| random | -0.04 / +0.00 / +0.07 | +0.009 | keep equal weights |
| gradient | +0.04 / -0.01 / -0.05 | -0.005 | keep equal weights |
| nnls | +0.10 / +0.01 / -0.07 | +0.013 | keep equal weights |

## Weights fitted on all walk-forward folds (May-Oct, 1 and 2 months ahead)

| method | lgbm+sarimax / catboost+ols / xgb+ols / rf |
|---|---|
| grid | 0.45 / 0.15 / 0.00 / 0.40 |
| random | 0.43 / 0.14 / 0.04 / 0.39 |
| gradient | 0.46 / 0.36 / 0.00 / 0.18 |
| nnls | 0.55 / 0.42 / 0.00 / 0.03 |
