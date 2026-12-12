"""Hyperparameter sensitivity of the four final models.

Run:  python -m validation.sensitivity_check

Question: do the standard settings used in the final models (400 trees, depth 6, ...) matter?
For each of the four members we change ONE setting at a time (everything else stays at the
default), keep the other three members at their defaults, and measure the walk-forward
one-month-ahead error for test months May ... Oct (training always Jan .. T-1, expanding).

Two numbers per variant:
  member MdAPE   median abs % error of that member alone
  blend MdAPE    median abs % error of the equal-weight blend with this variant swapped in

Rule written BEFORE the run: a variant counts as "clearly better" only if the blend error is
lower than the default blend in at least 5 of the 6 test months AND the mean improvement is at
least 0.05 points. Otherwise the defaults stay. (Even then, the variant was found on these same
months, so it would need a fresh check before it replaced the default.)

Outputs: reports/hyperparameter_sensitivity.md / .json, rows in reports/experiment_log.csv
(family exp10_sensitivity).
"""

import json
import os
import time
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import RandomForestRegressor

from validation.evaluate import score_predictions
from validation.final_blend_check import detailed_scores
from src.candidates import FrameRegressor, N_JOBS, make_trend
from src.data_prep import (
    LOAD_FEATURES,
    PLAIN_FEATURES,
    TRAIN_PATH,
    get_weight_medians,
    load_csv,
    prepare_data,
)
from src.experiment_log import LOG_PATH, make_log_row, save_log
from src.model import LGBM_SETTINGS, build_daily_residuals, clean_training_rows, select_window

warnings.filterwarnings("ignore")

MARKDOWN_PATH = os.path.join("reports", "hyperparameter_sensitivity.md")
JSON_PATH = os.path.join("reports", "hyperparameter_sensitivity.json")
TEST_MONTHS = [5, 6, 7, 8, 9, 10]
MIN_MONTHS_BETTER = 5
MIN_MEAN_GAIN = 0.05

CATBOOST_DEFAULTS = {"iterations": 500, "depth": 6, "learning_rate": 0.06, "random_seed": 42,
                     "verbose": 0, "thread_count": N_JOBS, "allow_writing_files": False}
XGB_DEFAULTS = {"n_estimators": 400, "learning_rate": 0.05, "max_depth": 6, "subsample": 0.8,
                "colsample_bytree": 0.8, "n_jobs": N_JOBS, "random_state": 42}
RF_DEFAULTS = {"n_estimators": 150, "min_samples_leaf": 5, "max_features": 0.7,
               "n_jobs": N_JOBS, "random_state": 42}

# member key -> (readable name, trend name or None, feature list, estimator maker)
MEMBERS = ["lgbm", "catboost", "xgb", "rf"]
TREND_OF_MEMBER = {"lgbm": "sarimax", "catboost": "ols", "xgb": "ols", "rf": None}
NAME_OF_MEMBER = {"lgbm": "lgbm+sarimax", "catboost": "catboost+ols", "xgb": "xgb+ols", "rf": "rf"}

# Variants: member -> list of (label, changed settings). The default is added automatically.
VARIANTS = {
    "lgbm": [
        ("n_estimators=100", {"n_estimators": 100}),
        ("n_estimators=200", {"n_estimators": 200}),
        ("n_estimators=800", {"n_estimators": 800}),
        ("learning_rate=0.02", {"learning_rate": 0.02}),
        ("learning_rate=0.10", {"learning_rate": 0.10}),
        ("num_leaves=15", {"num_leaves": 15}),
        ("num_leaves=63", {"num_leaves": 63}),
        ("min_child_samples=50", {"min_child_samples": 50}),
    ],
    "catboost": [
        ("iterations=250", {"iterations": 250}),
        ("iterations=1000", {"iterations": 1000}),
        ("depth=4", {"depth": 4}),
        ("depth=8", {"depth": 8}),
        ("learning_rate=0.03", {"learning_rate": 0.03}),
        ("learning_rate=0.12", {"learning_rate": 0.12}),
    ],
    "xgb": [
        ("n_estimators=200", {"n_estimators": 200}),
        ("n_estimators=800", {"n_estimators": 800}),
        ("max_depth=4", {"max_depth": 4}),
        ("max_depth=8", {"max_depth": 8}),
        ("learning_rate=0.025", {"learning_rate": 0.025}),
        ("learning_rate=0.10", {"learning_rate": 0.10}),
    ],
    "rf": [
        ("n_estimators=75", {"n_estimators": 75}),
        ("n_estimators=300", {"n_estimators": 300}),
        ("min_samples_leaf=2", {"min_samples_leaf": 2}),
        ("min_samples_leaf=10", {"min_samples_leaf": 10}),
        ("min_samples_leaf=20", {"min_samples_leaf": 20}),
        ("max_features=0.4", {"max_features": 0.4}),
        ("max_features=1.0", {"max_features": 1.0}),
    ],
}


def make_estimator_with(member, changes):
    """Build one untrained estimator: the member's defaults, then the changed settings."""
    if member == "lgbm":
        settings = dict(LGBM_SETTINGS)
        settings.update(changes)
        return lgb.LGBMRegressor(**settings)
    if member == "catboost":
        settings = dict(CATBOOST_DEFAULTS)
        settings.update(changes)
        return CatBoostRegressor(**settings)
    if member == "xgb":
        settings = dict(XGB_DEFAULTS)
        settings.update(changes)
        return xgb.XGBRegressor(**settings)
    if member == "rf":
        settings = dict(RF_DEFAULTS)
        settings.update(changes)
        return RandomForestRegressor(**settings)
    raise ValueError("Unknown member: " + member)


def predict_variant(member, changes, clean_train, test_frame, trend_by_name):
    """Train one member with the changed settings and return its price predictions for test_frame."""
    log_rate = np.log(clean_train["posted_rate"].to_numpy())
    trend_name = TREND_OF_MEMBER[member]
    if trend_name is None:
        regressor = FrameRegressor("rf", PLAIN_FEATURES)
        regressor.estimator = make_estimator_with(member, changes)
        regressor.fit(clean_train, log_rate)
        return np.exp(regressor.predict(test_frame))

    trend = trend_by_name[trend_name]
    remaining = log_rate - trend.contribution(clean_train)
    regressor = FrameRegressor(member, LOAD_FEATURES)
    regressor.estimator = make_estimator_with(member, changes)
    regressor.fit(clean_train, remaining)
    return np.exp(regressor.predict(test_frame) + trend.contribution(test_frame))


def main():
    raw = load_csv(TRAIN_PATH)
    labelled = prepare_data(raw, get_weight_medians(raw))

    # predictions[(member, label)][month] = array of price predictions
    predictions = {}
    actuals = {}
    train_sizes = {}
    train_months_used = {}
    seconds = {}
    for member in MEMBERS:
        predictions[(member, "default")] = {}
        seconds[(member, "default")] = 0.0
        for label, changes in VARIANTS[member]:
            predictions[(member, label)] = {}
            seconds[(member, label)] = 0.0

    for test_month in TEST_MONTHS:
        train_frame = select_window(labelled, test_month - 1, "expanding")
        clean_train = clean_training_rows(train_frame)
        test_frame = labelled[labelled["month_number"] == test_month]
        actuals[test_month] = test_frame["posted_rate"].to_numpy()
        train_sizes[test_month] = len(clean_train)
        train_months_used[test_month] = sorted(train_frame["month_number"].unique().tolist())

        # the trend models do not depend on the load model's settings: fit them once per fold
        trend_by_name = {}
        for trend_name in ["sarimax", "ols"]:
            trend = make_trend(trend_name)
            trend.fit(build_daily_residuals(clean_train))
            trend_by_name[trend_name] = trend

        for member in MEMBERS:
            all_versions = [("default", {})] + VARIANTS[member]
            for label, changes in all_versions:
                started = time.time()
                predictions[(member, label)][test_month] = predict_variant(
                    member, changes, clean_train, test_frame, trend_by_name)
                seconds[(member, label)] += time.time() - started
        print("  done test month", test_month, flush=True)

    # ---- blends: default blend, and each variant swapped into the default blend ----
    def blend_for(test_month, swapped_member, swapped_label):
        member_predictions = []
        for member in MEMBERS:
            label = "default"
            if member == swapped_member:
                label = swapped_label
            member_predictions.append(predictions[(member, label)][test_month])
        return np.mean(member_predictions, axis=0)

    default_blend_mdape = {}
    for test_month in TEST_MONTHS:
        default_blend_mdape[test_month] = score_predictions(
            actuals[test_month], blend_for(test_month, "none", "default"))["mdape"]

    results = []
    log_rows = []
    for member in MEMBERS:
        all_versions = [("default", {})] + VARIANTS[member]
        for label, changes in all_versions:
            member_mdape = []
            member_rmse = []
            blend_mdape = []
            for test_month in TEST_MONTHS:
                member_scores = detailed_scores(actuals[test_month], predictions[(member, label)][test_month])
                member_mdape.append(member_scores["mdape"])
                member_rmse.append(member_scores["rmse_log_normal"])
                blend_prediction = blend_for(test_month, member, label)
                blend_mdape.append(score_predictions(actuals[test_month], blend_prediction)["mdape"])
                log_rows.append(make_log_row(
                    "exp10_sensitivity", NAME_OF_MEMBER[member] + " | " + label, NAME_OF_MEMBER[member],
                    train_months_used[test_month], True, train_sizes[test_month], test_month, 1,
                    len(actuals[test_month]), member_scores, seconds[(member, label)]))

            months_better = 0
            for index in range(len(TEST_MONTHS)):
                if blend_mdape[index] < default_blend_mdape[TEST_MONTHS[index]]:
                    months_better += 1
            default_mean = float(np.mean(list(default_blend_mdape.values())))
            results.append({
                "member": NAME_OF_MEMBER[member], "label": label,
                "member_mdape_mean": float(np.mean(member_mdape)),
                "member_mdape_sep_oct": float(np.mean(member_mdape[-2:])),
                "member_rmse_log_mean": float(np.mean(member_rmse)),
                "blend_mdape_mean": float(np.mean(blend_mdape)),
                "blend_mdape_sep_oct": float(np.mean(blend_mdape[-2:])),
                "blend_change_vs_default": float(np.mean(blend_mdape)) - default_mean,
                "months_blend_better": months_better,
                "clearly_better": (months_better >= MIN_MONTHS_BETTER
                                   and default_mean - float(np.mean(blend_mdape)) >= MIN_MEAN_GAIN),
                "fit_seconds_total": seconds[(member, label)],
                "blend_mdape_by_month": blend_mdape,
            })

    old_log = pd.read_csv(LOG_PATH)
    old_log = old_log[old_log["family"] != "exp10_sensitivity"]
    save_log(old_log.to_dict("records") + log_rows)

    # ---- report ----
    default_mean = float(np.mean(list(default_blend_mdape.values())))
    lines = ["# Hyperparameter sensitivity of the four final models\n",
             "One setting is changed at a time; the other three members keep their defaults. "
             "Walk-forward, one month ahead, test months May-Oct (training = Jan .. month before).\n",
             "Default blend MdAPE by month: " + ", ".join(
                 str(month) + ": " + format(default_blend_mdape[month], ".2f") for month in TEST_MONTHS)
             + "; mean " + format(default_mean, ".3f") + ".\n",
             "Rule set before the run: 'clearly better' = lower blend error in at least "
             + str(MIN_MONTHS_BETTER) + " of 6 months AND mean gain of at least "
             + str(MIN_MEAN_GAIN) + " points.\n"]
    for member in MEMBERS:
        lines.append("## " + NAME_OF_MEMBER[member] + "\n")
        lines.append("| setting | member MdAPE (mean May-Oct) | member MdAPE (Sep-Oct) | member log loss | "
                     "blend MdAPE (mean) | blend change vs default | months blend better | clearly better? | fit seconds |")
        lines.append("|---|---|---|---|---|---|---|---|---|")
        for entry in results:
            if entry["member"] != NAME_OF_MEMBER[member]:
                continue
            lines.append("| " + entry["label"] + " | " + format(entry["member_mdape_mean"], ".3f") + " | "
                         + format(entry["member_mdape_sep_oct"], ".3f") + " | "
                         + format(entry["member_rmse_log_mean"], ".4f") + " | "
                         + format(entry["blend_mdape_mean"], ".3f") + " | "
                         + format(entry["blend_change_vs_default"], "+.3f") + " | "
                         + str(entry["months_blend_better"]) + "/6 | "
                         + ("yes" if entry["clearly_better"] else "no") + " | "
                         + format(entry["fit_seconds_total"], ".0f") + " |")
        lines.append("")

    all_changes = [entry["blend_change_vs_default"] for entry in results if entry["label"] != "default"]
    lines.append("## Summary\n")
    lines.append("- Variants tested: " + str(len(all_changes)))
    lines.append("- Largest blend improvement: " + format(min(all_changes), "+.3f") + " points")
    lines.append("- Largest blend worsening: " + format(max(all_changes), "+.3f") + " points")
    lines.append("- Variants that are 'clearly better': "
                 + str(sum(1 for entry in results if entry["clearly_better"] and entry["label"] != "default")))
    with open(MARKDOWN_PATH, "w") as markdown_file:
        markdown_file.write("\n".join(lines) + "\n")
    with open(JSON_PATH, "w") as json_file:
        json.dump({"default_blend_mdape_by_month": default_blend_mdape, "results": results}, json_file, indent=2)

    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
