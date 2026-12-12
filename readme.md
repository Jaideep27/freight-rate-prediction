# Freight Rate Prediction Challenge

Predict `posted_rate` (the price of a truck load) for the 12,000 loads in
`data/validation.csv` (Nov-Dec 2025), using the 48,000 priced loads in
`data/train_test.csv` (Jan-Oct 2025). The write-up is `reports/freight_rate_report.pdf`.

## Results at a glance

Error is the median absolute % error (MdAPE, lower is better). Every test uses only
earlier months to predict a later month (never a random split).

| Test | Final model | Comparison |
|---|---|---|
| Train Jan-Aug, test Sep-Oct | 1.27% | 6.82% for a rate-per-mile baseline, 2.09% for a plain LightGBM |
| One month ahead, test months May-Oct (mean) | 1.65% on unseen months, 1.00% on training rows | |
| Loads predicted within 5% of the true price (same test) | 92.7% | |
| December chart (Lexington to Fort Wayne, 360 mi, Dry Van) | $825.54 to $843.84 | smooth weekly cycle with a slow rise |

Main limits: only 1 to 6 test months per scenario, December is two months past the last
training month, and the hyperparameters are standard defaults (a sensitivity check found
no clearly better setting). Details in the report, section 8.

## How to check the results

1. Read `reports/freight_rate_report.pdf` (6 pages: data fixes, validation, models, results, December chart).
2. Look at the submission files without running anything: `validation_predictions.csv`
   (12,000 rows) and `data/december_chart_inputs.csv` (31 rows, filled).
3. See where each number comes from: every run is a row in `reports/experiment_log.csv`,
   and each experiment has a readable table in `reports/*.md`.
4. Re-run it yourself (needs Spotter's data files in `data/`, which are not in this repo):
   `python predict.py`, then `python score.py ...` (commands in "Run it" below).
   Training takes a few minutes. The experiments are in `validation/`.

## Approach and why

- The data are 48,000 separate loads, not one time series. Distance, equipment and weight
  explain most of the price, while the market level (`market_index`) and a slow upward drift
  (about 0.64% a month) move all prices together.
- Tree models predict the load part well but cannot extrapolate a drift. So each main model has
  two stages: a small trend model for the market and drift, then a boosted tree model for the load.
- A random forest without the trend stage is the fourth member. It protects against the case
  where the history is too short to estimate the trend.
- Everything was validated by time, because the real task predicts the future from the past.
  Settings were chosen on earlier months and reported on later ones.
- Rules for choices (add the forest, change the blend weights, change hyperparameters, use the
  SARIMAX trend for all three boosted models) were written before each test. Tuned weights and tuned
  settings did not beat the simple defaults, so the simple version was kept. The SARIMAX-for-all rule
  was passed (5 of 6 scenarios, mean gain 0.18 points), so it was adopted. That rule was written after
  the benchmark table had already shown SARIMAX ahead, so it is a less independent check than the others.
  The hedge, weight and sensitivity tests ran on the version of the blend that had the linear trend for
  CatBoost and XGBoost.

## Final model

The final prediction is the plain average of four models, all trained on every
month from January to October (defined in `src/final_model.py`):

| Model | What it does |
|---|---|
| LightGBM + SARIMAX trend | a time-series trend model for the daily market level and slow price drift, then LightGBM for everything about the load |
| CatBoost + SARIMAX trend | same idea, with CatBoost |
| XGBoost + SARIMAX trend | same idea, with XGBoost |
| Random forest (no trend stage) | a hedge: it stays good when the training history is too short to estimate the trend |

All models predict `log(rate)`. Loads with prices 2x off the model are treated as
entry errors and dropped from training (the models are refitted without them).

Main data fixes (see `src/data_prep.py`): negative weights are made positive,
missing weights get the median of their equipment type, `market_index` is
replaced by that day's median (the differences between loads on the same day
are noise), and the December chart rows get their missing inputs
(`market_index`, `quote_signal`, coordinates) from `validation.csv`, the training
median and the city names.

## Folder layout

```
predict.py                  final model -> validation_predictions.csv and the December chart inputs
score.py                    Spotter's checker (unchanged)
validation_predictions.csv  the submission file (12,000 rows)
requirements.txt

src/                        the model code, shared by everything else
    data_prep.py            loading, cleaning, features
    model.py                baseline, plain LightGBM, two-stage model, training-window helpers
    candidates.py           all candidate regressors and trend models (Prophet, SARIMAX, ETS, ...)
    final_model.py          the four final members and the equal-weight average
    experiment_log.py       writes every run to reports/experiment_log.csv

validation/                 every experiment (run as  python -m validation.<name>)
    evaluate.py             walk-forward validation, setup chosen on May-Aug, reported on Sep-Oct
    compare_models.py       23 model setups on the same folds
    training_patterns.py    train on the first L months, sliding windows, recency weights, split windows
    benchmark_scenarios.py  every model against the 3-model blend (train Jan-Jun, Jan-Aug, Jan-Sep)
    hedge_test.py           does a random forest protect against a short history? (rule set before the test)
    all_sarimax_check.py    SARIMAX trend for all three boosted models vs only LightGBM (adopted)
    final_blend_check.py    training error vs test error of the final blend, one month ahead
    weight_tuning.py        blend weights by grid, random search, gradient descent, NNLS (not adopted)
    sensitivity_check.py    27 one-at-a-time hyperparameter changes (none clearly better)
    member_disagreement.py  how the four models differ on Nov-Dec and the December lane

reporting/make_report.py    builds reports/freight_rate_report.pdf from the result files
reports/                    all results: *.md tables, *.json, charts, experiment_log.csv, the PDF report
data/                       Spotter's four data files (the raw CSVs are not committed)
```

Every run is recorded in `reports/experiment_log.csv`. Summaries:
`reports/experiment_summary.md`, `reports/benchmark_scenarios.md`,
`reports/hedge_test.md`, `reports/all_sarimax_check.md`, `reports/final_blend_train_vs_test.md`,
`reports/weight_tuning.md`, `reports/hyperparameter_sensitivity.md`,
`reports/model_comparison.json`, `reports/metrics.json`.

Headline: with training on Jan-Aug and testing on Sep-Oct, the final blend has a
median absolute error of 1.27% (`reports/all_sarimax_check.md`), against 6.82% for a
rate-per-mile baseline (`reports/benchmark_scenarios.md`).

## Run it

Developed and run with Python 3.13 (Windows).

```bash
python -m pip install -r requirements.txt
```

Put Spotter's data files in `data/` with these names:
`train_test.csv`, `validation.csv`, `validation_predictions_template.csv`,
`december_chart_inputs.csv`.

Create the final predictions and check them with Spotter's scorer:

```bash
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

`predict.py` writes `validation_predictions.csv` (12,000 rows) and fills
`predicted_rate` in `data/december_chart_inputs.csv`. `score.py` checks both files
and creates `scorer_results/candidate_december.png`.

To repeat the experiments (each takes a few minutes up to about 16 minutes):

```bash
python -m validation.evaluate
python -m validation.compare_models
python -m validation.training_patterns
python -m validation.benchmark_scenarios
python -m validation.hedge_test
python -m validation.all_sarimax_check
python -m validation.final_blend_check
python -m validation.weight_tuning --refit
python -m validation.sensitivity_check
python -m validation.member_disagreement > reports/member_disagreement.txt
python -m reporting.make_report
```

Run everything from the project folder (the folder that contains `src/`), as
`python -m ...` or `python predict.py`.
