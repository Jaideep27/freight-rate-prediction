# Training-pattern experiments

All numbers are the median absolute % error (MdAPE, lower is better), averaged over the folds named in each section. Every row of every run is in `reports/experiment_log.csv`.

Models: `lgbm+sarimax`, `catboost+ols`, `xgb+ols` and `blend3` (their average).

## Experiment 1: train on the first L months, test on ALL later months

Mean MdAPE over every later month (a longer training set has fewer, later test months).

| setting | blend3 | lgbm+sarimax | catboost+ols | xgb+ols |
|---|---|---|---|---|
| holdout_train_1-3 | 6.71 | 7.36 | 6.57 | 6.23 |
| holdout_train_1-4 | 3.11 | 2.98 | 3.22 | 3.35 |
| holdout_train_1-5 | 2.37 | 1.96 | 2.71 | 2.78 |
| holdout_train_1-6 | 4.91 | 4.16 | 5.28 | 5.30 |
| holdout_train_1-7 | 1.66 | 2.07 | 1.62 | 1.65 |
| holdout_train_1-8 | 1.44 | 1.40 | 1.71 | 1.68 |
| holdout_train_1-9 | 1.24 | 1.44 | 1.33 | 1.31 |

blend3 by how far ahead the month is predicted (h1 = the month right after training):

| setting | h1 | h2 | h3+ |
|---|---|---|---|
| holdout_train_1-3 | 3.80 | 3.92 | 7.85 |
| holdout_train_1-4 | 1.34 | 1.71 | 3.91 |
| holdout_train_1-5 | 1.56 | 1.68 | 2.88 |
| holdout_train_1-6 | 2.74 | 5.44 | 5.72 |
| holdout_train_1-7 | 2.14 | 1.53 | 1.33 |
| holdout_train_1-8 | 1.46 | 1.41 |  |
| holdout_train_1-9 | 1.24 |  |  |

## Experiment 3: sliding window length (walk-forward)

Set A folds: Aug h1, Sep h1, Sep h2, Oct h1, Oct h2 (windows up to 7 months).

| setting | blend3 | lgbm+sarimax | catboost+ols | xgb+ols |
|---|---|---|---|---|
| slide_W2 | 2.75 | 2.84 | 2.74 | 2.90 |
| slide_W3 | 2.63 | 2.66 | 2.69 | 2.78 |
| slide_W4 | 1.78 | 1.99 | 1.79 | 1.89 |
| slide_W5 | 1.57 | 1.67 | 1.66 | 1.69 |
| slide_W6 | 1.63 | 1.79 | 1.71 | 1.75 |
| slide_W7 | 1.59 | 1.72 | 1.68 | 1.70 |
| expanding | 1.56 | 1.75 | 1.65 | 1.66 |

Set B folds: Sep h1, Oct h1, Oct h2 (windows up to 8 months).

| setting | blend3 | lgbm+sarimax | catboost+ols | xgb+ols |
|---|---|---|---|---|
| slide_W2 | 2.61 | 2.75 | 2.60 | 2.68 |
| slide_W3 | 3.21 | 3.14 | 3.23 | 3.32 |
| slide_W4 | 1.78 | 1.89 | 1.82 | 1.84 |
| slide_W5 | 1.48 | 1.48 | 1.61 | 1.63 |
| slide_W6 | 1.54 | 1.48 | 1.71 | 1.71 |
| slide_W7 | 1.42 | 1.37 | 1.64 | 1.62 |
| slide_W8 | 1.37 | 1.46 | 1.59 | 1.56 |
| expanding | 1.37 | 1.41 | 1.58 | 1.56 |

## Experiments 4 and 5: split windows and recency weights (blend3)

Folds: test months May-Oct, horizon 1 and 2 (12 folds). `slide_W` and `expanding` are the reference patterns. W=3/4/6 windows that would start before January are not run in exp3, so their fold counts are lower.

| setting | folds May-Aug | MdAPE May-Aug | folds Sep-Oct | MdAPE Sep-Oct |
|---|---|---|---|---|
| expanding | 8.00 | 2.57 | 4.00 | 1.41 |
| expanding_halflife_2 | 8.00 | 2.54 | 4.00 | 1.43 |
| expanding_halflife_3 | 8.00 | 2.54 | 4.00 | 1.41 |
| expanding_halflife_4 | 8.00 | 2.56 | 4.00 | 1.42 |
| expanding_halflife_6 | 8.00 | 2.54 | 4.00 | 1.41 |
| split_trendAll_loadW3 | 8.00 | 2.52 | 4.00 | 1.44 |
| split_trendAll_loadW4 | 8.00 | 2.58 | 4.00 | 1.44 |
| split_trendAll_loadW6 | 8.00 | 2.57 | 4.00 | 1.39 |
| slide_W3 | 8.00 | 2.80 | 4.00 | 2.80 |
| slide_W4 | 7.00 | 2.45 | 4.00 | 1.70 |
| slide_W6 | 3.00 | 3.44 | 4.00 | 1.51 |
