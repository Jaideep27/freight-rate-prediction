# Models vs the benchmark (blend3)

Numbers are the median absolute % error (MdAPE, lower is better). 'vs benchmark' is the model's mean minus the benchmark's mean (negative = better than the benchmark). 'beats benchmark' counts the test months where the model had the lower error. All models in a scenario use the same cleaned training rows and the same test months. Benchmark = average of lgbm+sarimax, catboost+ols and xgb+ols, trained on all months from January.

### Train Jan-Jun (months 1-6)

| model | Jul | Aug | Sep | Oct | mean | vs benchmark | beats benchmark |
|---|---|---|---|---|---|---|---|
| plain:rf | 1.45 | 3.20 | 1.16 | 1.93 | 1.94 | -2.97 | 4/4 |
| plain:extra | 1.53 | 2.86 | 1.25 | 2.13 | 1.94 | -2.96 | 4/4 |
| two_stage:lgbm:ets | 3.28 | 2.30 | 1.64 | 1.37 | 2.15 | -2.76 | 3/4 |
| plain:lgbm | 2.22 | 3.37 | 1.73 | 2.50 | 2.46 | -2.45 | 4/4 |
| plain:xgb | 2.15 | 3.23 | 1.81 | 2.78 | 2.49 | -2.42 | 4/4 |
| plain:catboost | 2.62 | 3.39 | 1.95 | 2.17 | 2.53 | -2.37 | 4/4 |
| plain:hgb | 2.08 | 3.66 | 1.42 | 3.00 | 2.54 | -2.37 | 4/4 |
| plain:tree | 2.10 | 4.94 | 1.93 | 2.52 | 2.87 | -2.03 | 4/4 |
| two_stage:catboost:sarimax | 2.46 | 4.77 | 4.50 | 4.86 | 4.15 | -0.76 | 4/4 |
| two_stage:xgb:sarimax | 2.47 | 4.71 | 4.59 | 4.86 | 4.16 | -0.75 | 4/4 |
| two_stage:lgbm:sarimax | 2.51 | 4.74 | 4.50 | 4.89 | 4.16 | -0.74 | 4/4 |
| **blend3 (benchmark)** | 2.74 | 5.44 | 5.51 | 5.93 | 4.91 | - | - |
| two_stage:mlp:ols | 2.87 | 5.71 | 5.88 | 6.40 | 5.22 | +0.31 | 0/4 |
| two_stage:hgb:ols | 2.85 | 5.86 | 6.02 | 6.40 | 5.28 | +0.38 | 0/4 |
| two_stage:catboost:ols | 2.86 | 5.89 | 5.93 | 6.46 | 5.28 | +0.38 | 0/4 |
| two_stage:xgb:ols | 2.87 | 5.81 | 6.03 | 6.50 | 5.30 | +0.40 | 0/4 |
| two_stage:lgbm:ols | 2.92 | 5.85 | 5.98 | 6.48 | 5.31 | +0.40 | 0/4 |
| two_stage:rf:ols | 2.95 | 5.84 | 6.03 | 6.43 | 5.31 | +0.41 | 0/4 |
| two_stage:extra:ols | 2.97 | 5.88 | 5.95 | 6.51 | 5.33 | +0.42 | 0/4 |
| two_stage:tree:ols | 3.09 | 5.85 | 6.21 | 6.55 | 5.43 | +0.52 | 0/4 |
| two_stage:ridge:ols | 3.04 | 6.16 | 5.62 | 6.89 | 5.43 | +0.52 | 0/4 |
| two_stage:sgd:ols | 3.13 | 6.18 | 5.61 | 6.91 | 5.46 | +0.55 | 0/4 |
| rate_per_mile | 6.19 | 7.17 | 6.91 | 6.68 | 6.74 | +1.83 | 0/4 |
| plain:ridge | 3.82 | 8.35 | 8.51 | 9.98 | 7.66 | +2.76 | 0/4 |
| plain:sgd | 3.85 | 8.41 | 8.60 | 10.10 | 7.74 | +2.83 | 0/4 |
| two_stage:lgbm:prophet | 4.67 | 10.27 | 11.73 | 12.87 | 9.89 | +4.98 | 0/4 |
| plain:mlp | 3.60 | 11.07 | 15.41 | 14.96 | 11.26 | +6.36 | 0/4 |

### Train Jan-Aug (months 1-8)

| model | Sep | Oct | mean | vs benchmark | beats benchmark |
|---|---|---|---|---|---|
| two_stage:xgb:sarimax | 1.39 | 1.29 | 1.34 | -0.10 | 2/2 |
| two_stage:catboost:sarimax | 1.42 | 1.31 | 1.36 | -0.07 | 2/2 |
| two_stage:lgbm:sarimax | 1.42 | 1.38 | 1.40 | -0.04 | 2/2 |
| **blend3 (benchmark)** | 1.46 | 1.41 | 1.44 | - | - |
| two_stage:hgb:ols | 1.59 | 1.66 | 1.62 | +0.18 | 0/2 |
| two_stage:xgb:ols | 1.70 | 1.67 | 1.68 | +0.25 | 0/2 |
| two_stage:catboost:ols | 1.74 | 1.68 | 1.71 | +0.27 | 0/2 |
| two_stage:lgbm:ols | 1.75 | 1.69 | 1.72 | +0.28 | 0/2 |
| two_stage:extra:ols | 1.82 | 1.67 | 1.74 | +0.31 | 0/2 |
| two_stage:rf:ols | 1.76 | 1.75 | 1.76 | +0.32 | 0/2 |
| plain:rf | 1.74 | 2.13 | 1.94 | +0.50 | 0/2 |
| plain:hgb | 2.00 | 1.97 | 1.98 | +0.55 | 0/2 |
| two_stage:lgbm:prophet | 1.99 | 2.04 | 2.02 | +0.58 | 0/2 |
| two_stage:sgd:ols | 2.12 | 1.93 | 2.02 | +0.59 | 0/2 |
| two_stage:ridge:ols | 2.17 | 1.90 | 2.04 | +0.60 | 0/2 |
| two_stage:mlp:ols | 2.06 | 2.03 | 2.05 | +0.61 | 0/2 |
| plain:lgbm | 2.10 | 2.07 | 2.09 | +0.65 | 0/2 |
| plain:extra | 1.98 | 2.20 | 2.09 | +0.65 | 0/2 |
| plain:catboost | 2.17 | 2.18 | 2.17 | +0.74 | 0/2 |
| plain:ridge | 2.38 | 2.00 | 2.19 | +0.75 | 0/2 |
| plain:xgb | 2.19 | 2.20 | 2.19 | +0.75 | 0/2 |
| plain:sgd | 2.37 | 2.03 | 2.20 | +0.76 | 0/2 |
| two_stage:tree:ols | 2.23 | 2.17 | 2.20 | +0.77 | 0/2 |
| plain:tree | 2.22 | 2.64 | 2.43 | +0.99 | 0/2 |
| two_stage:lgbm:ets | 2.60 | 2.34 | 2.47 | +1.03 | 0/2 |
| plain:mlp | 2.95 | 2.14 | 2.54 | +1.10 | 0/2 |
| rate_per_mile | 6.94 | 6.70 | 6.82 | +5.38 | 0/2 |

### Train Jan-Sep (months 1-9)

| model | Oct | mean | vs benchmark | beats benchmark |
|---|---|---|---|---|
| **blend3 (benchmark)** | 1.24 | 1.24 | - | - |
| two_stage:hgb:ols | 1.24 | 1.24 | +0.00 | 0/1 |
| two_stage:xgb:ols | 1.31 | 1.31 | +0.07 | 0/1 |
| two_stage:catboost:ols | 1.33 | 1.33 | +0.09 | 0/1 |
| two_stage:extra:ols | 1.35 | 1.35 | +0.11 | 0/1 |
| two_stage:rf:ols | 1.35 | 1.35 | +0.11 | 0/1 |
| two_stage:lgbm:ols | 1.39 | 1.39 | +0.15 | 0/1 |
| two_stage:xgb:sarimax | 1.40 | 1.40 | +0.16 | 0/1 |
| two_stage:lgbm:prophet | 1.40 | 1.40 | +0.16 | 0/1 |
| two_stage:catboost:sarimax | 1.40 | 1.40 | +0.16 | 0/1 |
| two_stage:lgbm:sarimax | 1.44 | 1.44 | +0.20 | 0/1 |
| two_stage:mlp:ols | 1.68 | 1.68 | +0.44 | 0/1 |
| plain:hgb | 1.80 | 1.80 | +0.56 | 0/1 |
| plain:ridge | 1.81 | 1.81 | +0.57 | 0/1 |
| two_stage:ridge:ols | 1.81 | 1.81 | +0.57 | 0/1 |
| plain:rf | 1.83 | 1.83 | +0.59 | 0/1 |
| two_stage:sgd:ols | 1.83 | 1.83 | +0.59 | 0/1 |
| plain:extra | 1.84 | 1.84 | +0.60 | 0/1 |
| plain:sgd | 1.85 | 1.85 | +0.61 | 0/1 |
| plain:lgbm | 1.88 | 1.88 | +0.64 | 0/1 |
| plain:xgb | 1.89 | 1.89 | +0.65 | 0/1 |
| two_stage:tree:ols | 1.91 | 1.91 | +0.67 | 0/1 |
| plain:mlp | 1.98 | 1.98 | +0.74 | 0/1 |
| plain:catboost | 2.01 | 2.01 | +0.76 | 0/1 |
| plain:tree | 2.31 | 2.31 | +1.07 | 0/1 |
| two_stage:lgbm:ets | 3.42 | 3.42 | +2.18 | 0/1 |
| rate_per_mile | 6.74 | 6.74 | +5.50 | 0/1 |

### All three scenarios together

| model | Train Jan-Jun (months 1-6) | Train Jan-Aug (months 1-8) | Train Jan-Sep (months 1-9) | average gap | months beating benchmark |
|---|---|---|---|---|---|
| plain:rf | -2.97 | +0.50 | +0.59 | -0.63 | 4/7 |
| plain:extra | -2.96 | +0.65 | +0.60 | -0.57 | 4/7 |
| plain:hgb | -2.37 | +0.55 | +0.56 | -0.42 | 4/7 |
| plain:lgbm | -2.45 | +0.65 | +0.64 | -0.39 | 4/7 |
| plain:xgb | -2.42 | +0.75 | +0.65 | -0.34 | 4/7 |
| plain:catboost | -2.37 | +0.74 | +0.76 | -0.29 | 4/7 |
| two_stage:xgb:sarimax | -0.75 | -0.10 | +0.16 | -0.23 | 6/7 |
| two_stage:catboost:sarimax | -0.76 | -0.07 | +0.16 | -0.22 | 6/7 |
| two_stage:lgbm:sarimax | -0.74 | -0.04 | +0.20 | -0.20 | 6/7 |
| blend3 | +0.00 | +0.00 | +0.00 | +0.00 | 0/7 |
| plain:tree | -2.03 | +0.99 | +1.07 | +0.01 | 4/7 |
| two_stage:lgbm:ets | -2.76 | +1.03 | +2.18 | +0.15 | 3/7 |
| two_stage:hgb:ols | +0.38 | +0.18 | +0.00 | +0.19 | 0/7 |
| two_stage:xgb:ols | +0.40 | +0.25 | +0.07 | +0.24 | 0/7 |
| two_stage:catboost:ols | +0.38 | +0.27 | +0.09 | +0.25 | 0/7 |
| two_stage:lgbm:ols | +0.40 | +0.28 | +0.15 | +0.28 | 0/7 |
| two_stage:rf:ols | +0.41 | +0.32 | +0.11 | +0.28 | 0/7 |
| two_stage:extra:ols | +0.42 | +0.31 | +0.11 | +0.28 | 0/7 |
| two_stage:mlp:ols | +0.31 | +0.61 | +0.44 | +0.45 | 0/7 |
| two_stage:ridge:ols | +0.52 | +0.60 | +0.57 | +0.56 | 0/7 |
| two_stage:sgd:ols | +0.55 | +0.59 | +0.59 | +0.58 | 0/7 |
| two_stage:tree:ols | +0.52 | +0.77 | +0.67 | +0.65 | 0/7 |
| plain:ridge | +2.76 | +0.75 | +0.57 | +1.36 | 0/7 |
| plain:sgd | +2.83 | +0.76 | +0.61 | +1.40 | 0/7 |
| two_stage:lgbm:prophet | +4.98 | +0.58 | +0.16 | +1.91 | 0/7 |
| plain:mlp | +6.36 | +1.10 | +0.74 | +2.73 | 0/7 |
| rate_per_mile | +1.83 | +5.38 | +5.50 | +4.24 | 0/7 |
