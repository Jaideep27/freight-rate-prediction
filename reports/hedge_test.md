# Random-forest hedge test

Mean MdAPE over all later test months (lower is better). Scenario = train on months 1..L.

| scenario | blend3 | blend4 | mix80_20 | mix50_50 | plain:rf |
|---|---|---|---|---|---|
| holdout_train_1-4 | 3.11 | 2.49 | 2.61 | 2.02 | 2.45 |
| holdout_train_1-5 | 2.37 | 2.04 | 2.10 | 1.88 | 2.29 |
| holdout_train_1-6 | 4.91 | 3.78 | 4.00 | 2.73 | 1.94 |
| holdout_train_1-7 | 1.66 | 1.57 | 1.58 | 1.57 | 1.93 |
| holdout_train_1-8 | 1.44 | 1.46 | 1.45 | 1.57 | 1.94 |
| holdout_train_1-9 | 1.24 | 1.26 | 1.25 | 1.36 | 1.83 |

Gap to blend3 (points; negative = better than blend3):

| scenario | blend3 | blend4 | mix80_20 | mix50_50 | plain:rf |
|---|---|---|---|---|---|
| holdout_train_1-4 | +0.00 | -0.62 | -0.51 | -1.09 | -0.66 |
| holdout_train_1-5 | +0.00 | -0.34 | -0.27 | -0.49 | -0.09 |
| holdout_train_1-6 | +0.00 | -1.12 | -0.90 | -2.17 | -2.97 |
| holdout_train_1-7 | +0.00 | -0.09 | -0.09 | -0.09 | +0.26 |
| holdout_train_1-8 | +0.00 | +0.03 | +0.01 | +0.13 | +0.50 |
| holdout_train_1-9 | +0.00 | +0.02 | +0.01 | +0.12 | +0.59 |

Decision rule: lower the error in L=5,6 on average AND cost at most 0.05 points in L=8,9 on average.

| candidate | mean gap L=5,6 | mean gap L=8,9 | verdict |
|---|---|---|---|
| blend4 | -0.73 | +0.02 | ADOPT |
| mix80_20 | -0.59 | +0.01 | ADOPT |
| mix50_50 | -1.33 | +0.12 | do not adopt |
