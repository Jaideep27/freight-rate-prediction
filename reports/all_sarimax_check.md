# All-SARIMAX blend check

Mean MdAPE over all later test months (lower is better). Scenario = train on months 1..L. Every blend has the plain random forest as 4th member.

| scenario | current | all_sarimax | all_ols |
|---|---|---|---|
| holdout_train_1-4 | 2.49 | 2.31 | 2.59 |
| holdout_train_1-5 | 2.04 | 1.70 | 2.24 |
| holdout_train_1-6 | 3.78 | 3.21 | 4.06 |
| holdout_train_1-7 | 1.57 | 1.76 | 1.53 |
| holdout_train_1-8 | 1.46 | 1.27 | 1.64 |
| holdout_train_1-9 | 1.26 | 1.26 | 1.30 |

Gap to current (points; negative = better than current):

| scenario | current | all_sarimax | all_ols |
|---|---|---|---|
| holdout_train_1-4 | +0.00 | -0.18 | +0.10 |
| holdout_train_1-5 | +0.00 | -0.34 | +0.20 |
| holdout_train_1-6 | +0.00 | -0.57 | +0.28 |
| holdout_train_1-7 | +0.00 | +0.18 | -0.05 |
| holdout_train_1-8 | +0.00 | -0.19 | +0.18 |
| holdout_train_1-9 | +0.00 | -0.01 | +0.04 |

Decision rule: all_sarimax is better in at least 5 of 6 scenarios AND mean gain at least 0.05 points.

| scenarios better | mean gain (points) | verdict |
|---|---|---|
| 5 of 6 | +0.183 | SWITCH to all_sarimax |
