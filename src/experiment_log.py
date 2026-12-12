"""One place that records every experiment, so nothing is lost.

Every run (one setting x one model x one test month) becomes one row of
reports/experiment_log.csv. Older results (evaluate.py and compare_models.py)
are imported into the same table, so the final choice can look at everything.

Columns:
    family            which experiment this belongs to
    setting           the training pattern, e.g. "holdout_train_1-8" or "slide_W5"
    spec              the model, e.g. "two_stage:lgbm:sarimax" or "blend3"
    train_months      the months used for training, e.g. "1-8"
    n_train_months    how many months that is
    window_complete   True if the window had its full requested length
    n_train_rows      number of training rows after cleaning
    test_month        month that was predicted (1 = January ... 10 = October)
    horizon           months between the end of training and the test month
    n_test_rows       number of rows in the test month
    mdape, mape, within_5_percent, bias_percent    the scores (percent)
    fit_seconds       time to train
    source            "new" or "imported"
"""

import json
import os

import pandas as pd

LOG_PATH = os.path.join("reports", "experiment_log.csv")
EVALUATE_JSON = os.path.join("reports", "metrics.json")
BAKEOFF_JSON = os.path.join("reports", "model_comparison.json")

LOG_COLUMNS = [
    "family", "setting", "spec", "train_months", "n_train_months", "window_complete",
    "n_train_rows", "test_month", "horizon", "n_test_rows",
    "mdape", "mape", "within_5_percent", "bias_percent", "fit_seconds", "source",
]


def describe_months(months):
    """Turn a list of month numbers into text: [1,2,3,4] -> '1-4'."""
    months = sorted(months)
    if len(months) == 0:
        return ""
    is_one_block = (months[-1] - months[0] + 1) == len(months)
    if is_one_block:
        return str(months[0]) + "-" + str(months[-1])
    return ",".join(str(month) for month in months)


def make_log_row(family, setting, spec, train_months, window_complete, n_train_rows,
                 test_month, horizon, n_test_rows, scores, fit_seconds, source="new"):
    """Build one log row (a dict with exactly the LOG_COLUMNS)."""
    return {
        "family": family,
        "setting": setting,
        "spec": spec,
        "train_months": describe_months(train_months),
        "n_train_months": len(train_months),
        "window_complete": window_complete,
        "n_train_rows": n_train_rows,
        "test_month": test_month,
        "horizon": horizon,
        "n_test_rows": n_test_rows,
        "mdape": round(scores["mdape"], 4),
        "mape": round(scores["mape"], 4),
        "within_5_percent": round(scores["within_5_percent"], 3),
        "bias_percent": round(scores["bias_percent"], 4),
        "fit_seconds": fit_seconds,
        "source": source,
    }


def rows_from_old_folds(old_folds, family):
    """Convert fold records of evaluate.py / compare_models.py into log rows."""
    rows = []
    for record in old_folds:
        window = record["window"]
        months = record["train_months"]
        if isinstance(window, int) or str(window).isdigit():
            complete = len(months) == int(window)
        elif window == "expanding":
            complete = True
        else:
            complete = None   # blends / averages of several windows
        rows.append(make_log_row(
            family, "window_" + str(window), record["model"], months, complete,
            record["n_train_rows"], record["test_month"], record["horizon"], record["n_test_rows"],
            record, record.get("fit_seconds"), source="imported",
        ))
    return rows


def import_previous_results():
    """Read the results of evaluate.py and compare_models.py as log rows."""
    rows = []
    if os.path.exists(EVALUATE_JSON):
        with open(EVALUATE_JSON) as json_file:
            rows.extend(rows_from_old_folds(json.load(json_file)["all_folds"], "v1_walkforward_evaluate"))
    if os.path.exists(BAKEOFF_JSON):
        with open(BAKEOFF_JSON) as json_file:
            rows.extend(rows_from_old_folds(json.load(json_file)["all_folds"], "v2_model_bakeoff"))
    return rows


def save_log(rows):
    """Write all rows to reports/experiment_log.csv and return them as a DataFrame."""
    os.makedirs("reports", exist_ok=True)
    table = pd.DataFrame(rows, columns=LOG_COLUMNS)
    table.to_csv(LOG_PATH, index=False)
    return table
