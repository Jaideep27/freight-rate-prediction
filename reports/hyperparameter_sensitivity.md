# Hyperparameter sensitivity of the four final models

One setting is changed at a time; the other three members keep their defaults. Walk-forward, one month ahead, test months May-Oct (training = Jan .. month before).

Default blend MdAPE by month: 5: 1.24, 6: 1.82, 7: 2.16, 8: 2.17, 9: 1.43, 10: 1.26; mean 1.680.

Rule set before the run: 'clearly better' = lower blend error in at least 5 of 6 months AND mean gain of at least 0.05 points.

## lgbm+sarimax

| setting | member MdAPE (mean May-Oct) | member MdAPE (Sep-Oct) | member log loss | blend MdAPE (mean) | blend change vs default | months blend better | clearly better? | fit seconds |
|---|---|---|---|---|---|---|---|---|
| default | 1.869 | 1.431 | 0.0283 | 1.680 | +0.000 | 0/6 | no | 5 |
| n_estimators=100 | 2.280 | 1.911 | 0.0363 | 1.741 | +0.061 | 1/6 | no | 1 |
| n_estimators=200 | 1.955 | 1.534 | 0.0297 | 1.692 | +0.011 | 2/6 | no | 2 |
| n_estimators=800 | 1.839 | 1.357 | 0.0279 | 1.673 | -0.007 | 4/6 | no | 8 |
| learning_rate=0.02 | 2.045 | 1.619 | 0.0317 | 1.706 | +0.026 | 2/6 | no | 5 |
| learning_rate=0.10 | 1.837 | 1.372 | 0.0278 | 1.669 | -0.011 | 4/6 | no | 4 |
| num_leaves=15 | 1.917 | 1.496 | 0.0285 | 1.685 | +0.005 | 1/6 | no | 3 |
| num_leaves=63 | 1.885 | 1.361 | 0.0288 | 1.684 | +0.004 | 2/6 | no | 6 |
| min_child_samples=50 | 1.855 | 1.418 | 0.0280 | 1.684 | +0.004 | 2/6 | no | 5 |

## catboost+ols

| setting | member MdAPE (mean May-Oct) | member MdAPE (Sep-Oct) | member log loss | blend MdAPE (mean) | blend change vs default | months blend better | clearly better? | fit seconds |
|---|---|---|---|---|---|---|---|---|
| default | 1.820 | 1.534 | 0.0271 | 1.680 | +0.000 | 0/6 | no | 17 |
| iterations=250 | 1.885 | 1.644 | 0.0277 | 1.690 | +0.010 | 1/6 | no | 9 |
| iterations=1000 | 1.812 | 1.424 | 0.0273 | 1.677 | -0.004 | 4/6 | no | 34 |
| depth=4 | 1.863 | 1.641 | 0.0276 | 1.689 | +0.008 | 2/6 | no | 12 |
| depth=8 | 1.811 | 1.476 | 0.0268 | 1.680 | -0.000 | 4/6 | no | 27 |
| learning_rate=0.03 | 1.834 | 1.596 | 0.0269 | 1.687 | +0.006 | 2/6 | no | 17 |
| learning_rate=0.12 | 1.849 | 1.497 | 0.0275 | 1.688 | +0.008 | 4/6 | no | 17 |

## xgb+ols

| setting | member MdAPE (mean May-Oct) | member MdAPE (Sep-Oct) | member log loss | blend MdAPE (mean) | blend change vs default | months blend better | clearly better? | fit seconds |
|---|---|---|---|---|---|---|---|---|
| default | 1.866 | 1.504 | 0.0302 | 1.680 | +0.000 | 0/6 | no | 12 |
| n_estimators=200 | 1.953 | 1.606 | 0.0319 | 1.687 | +0.007 | 2/6 | no | 5 |
| n_estimators=800 | 1.867 | 1.420 | 0.0297 | 1.682 | +0.002 | 4/6 | no | 19 |
| max_depth=4 | 1.956 | 1.683 | 0.0300 | 1.696 | +0.016 | 2/6 | no | 8 |
| max_depth=8 | 1.935 | 1.427 | 0.0318 | 1.675 | -0.005 | 5/6 | no | 14 |
| learning_rate=0.025 | 1.973 | 1.610 | 0.0327 | 1.694 | +0.014 | 1/6 | no | 10 |
| learning_rate=0.10 | 1.881 | 1.427 | 0.0291 | 1.684 | +0.004 | 4/6 | no | 10 |

## rf

| setting | member MdAPE (mean May-Oct) | member MdAPE (Sep-Oct) | member log loss | blend MdAPE (mean) | blend change vs default | months blend better | clearly better? | fit seconds |
|---|---|---|---|---|---|---|---|---|
| default | 2.211 | 1.788 | 0.0366 | 1.680 | +0.000 | 0/6 | no | 31 |
| n_estimators=75 | 2.271 | 1.795 | 0.0405 | 1.704 | +0.024 | 3/6 | no | 17 |
| n_estimators=300 | 2.186 | 1.784 | 0.0354 | 1.670 | -0.010 | 6/6 | no | 65 |
| min_samples_leaf=2 | 2.182 | 1.791 | 0.0369 | 1.690 | +0.010 | 3/6 | no | 38 |
| min_samples_leaf=10 | 2.304 | 1.852 | 0.0374 | 1.671 | -0.010 | 3/6 | no | 28 |
| min_samples_leaf=20 | 2.480 | 1.904 | 0.0414 | 1.684 | +0.003 | 4/6 | no | 25 |
| max_features=0.4 | 2.444 | 1.989 | 0.0491 | 1.723 | +0.043 | 1/6 | no | 21 |
| max_features=1.0 | 2.068 | 1.757 | 0.0344 | 1.637 | -0.044 | 4/6 | no | 47 |

## Summary

- Variants tested: 27
- Largest blend improvement: -0.044 points
- Largest blend worsening: +0.061 points
- Variants that are 'clearly better': 0
