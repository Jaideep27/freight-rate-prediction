"""Model bake-off: many model families on the SAME walk-forward folds.

Run:  python -m validation.compare_models

Same protocol as evaluate.py:
  - test months May-Oct, horizon 1 and 2 (training always BEFORE the test month)
  - setups are CHOSEN on May-Aug and REPORTED on Sep-Oct (nested validation)
  - every candidate trains on the same cleaned rows (entry errors removed with
    the same rule), so the comparison is about the model, not the cleaning

Two families are compared:
  A) load-level regressors: ridge, sgd (gradient descent), tree, rf, extra,
     hgb, xgb, lgbm, catboost, mlp - each "plain" and inside the "two_stage"
     wrapper (a linear trend is removed first, because trees cannot continue
     an upward drift)
  B) trend models for the daily market/time part, with LightGBM for the loads:
     ols (current), prophet, sarimax, ets

Results: reports/model_comparison.json and reports/model_comparison_all.png
"""

import json
import os
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from validation.evaluate import (
    HORIZONS,
    MONTH_NAMES,
    REPORT_FOLDER,
    REPORT_MONTHS,
    SELECTION_MONTHS,
    TEST_MONTHS,
    TRAIN_PATH,
    make_record,
    summarise,
)
from src.candidates import REGRESSOR_NAMES, TREND_NAMES, fit_spec, predict_spec
from src.data_prep import get_weight_medians, load_csv, prepare_data
from src.model import clean_training_rows, fit_rate_per_mile, predict_rate_per_mile, select_window

warnings.filterwarnings("ignore")

WINDOWS = [6, "expanding"]       # the two best windows from evaluate.py
OUTPUT_JSON = os.path.join(REPORT_FOLDER, "model_comparison.json")
OUTPUT_CHART = os.path.join(REPORT_FOLDER, "model_comparison_all.png")


def build_specs():
    """The list of candidate specs: family A (plain and two-stage) and family B."""
    specs = []
    for regressor in REGRESSOR_NAMES:
        specs.append("plain:" + regressor)
        specs.append("two_stage:" + regressor + ":ols")
    for trend in TREND_NAMES:
        if trend != "ols":
            specs.append("two_stage:lgbm:" + trend)
    return specs


def run_one_fold(labelled, test_month, horizon, specs, stored_predictions):
    """Run every candidate for one test month and one horizon."""
    last_train_month = test_month - horizon
    test_frame = labelled[labelled["month_number"] == test_month]
    actual = test_frame["posted_rate"].to_numpy()
    records = []

    for window in WINDOWS:
        train_frame = select_window(labelled, last_train_month, window)
        clean_train = clean_training_rows(train_frame)
        months_used = sorted(train_frame["month_number"].unique().tolist())

        # reference: the plain rate-per-mile baseline
        baseline_model = fit_rate_per_mile(train_frame)
        baseline_prediction = predict_rate_per_mile(baseline_model, test_frame)
        records.append(make_record("rate_per_mile", window, horizon, test_month,
                                   months_used, len(train_frame), actual, baseline_prediction))

        for spec in specs:
            start = time.time()
            try:
                model = fit_spec(spec, clean_train)
                predicted = predict_spec(model, test_frame)
            except Exception as error:
                print("   FAILED", spec, window, type(error).__name__, str(error)[:80], flush=True)
                continue
            record = make_record(spec, window, horizon, test_month, months_used,
                                 len(clean_train), actual, predicted)
            record["fit_seconds"] = round(time.time() - start, 2)
            records.append(record)
            stored_predictions[(spec, str(window), horizon, test_month)] = predicted
    return records


def best_window_per_setup(table):
    """From a sorted summary table keep only the best window of each model."""
    seen = set()
    best_rows = []
    for row in table:
        if row["model"] in seen:
            continue
        seen.add(row["model"])
        best_rows.append(row)
    return best_rows


def add_blends(labelled, records, stored_predictions):
    """Add 'blend_top3' and 'blend_top5': the average of the best setups.

    The best setups are picked on the SELECTION months only.
    """
    selection_table = summarise(records, SELECTION_MONTHS)
    best_rows = best_window_per_setup([row for row in selection_table if row["model"] != "rate_per_mile"])

    for blend_size in [3, 5]:
        members = best_rows[:blend_size]
        for test_month in TEST_MONTHS:
            actual = labelled[labelled["month_number"] == test_month]["posted_rate"].to_numpy()
            for horizon in HORIZONS:
                member_predictions = []
                for member in members:
                    key = (member["model"], member["window"], horizon, test_month)
                    member_predictions.append(stored_predictions[key])
                blended = np.mean(member_predictions, axis=0)
                records.append(make_record("blend_top" + str(blend_size), "mixed", horizon,
                                           test_month, [], 0, actual, blended))
    names = {}
    for blend_size in [3, 5]:
        names["blend_top" + str(blend_size)] = [row["model"] + " (window " + row["window"] + ")"
                                                for row in best_rows[:blend_size]]
    return names


def average_fit_seconds(records):
    """Average training+prediction time per spec, in seconds."""
    totals = {}
    counts = {}
    for record in records:
        if "fit_seconds" not in record:
            continue
        name = record["model"]
        totals[name] = totals.get(name, 0.0) + record["fit_seconds"]
        counts[name] = counts.get(name, 0) + 1
    return {name: round(totals[name] / counts[name], 2) for name in totals}


def save_chart(selection_table, report_table):
    """Bar chart: for each model, its best window, selection vs report score."""
    selection_rows = best_window_per_setup(selection_table)
    report_by_key = {}
    for row in report_table:
        report_by_key[(row["model"], row["window"])] = row

    selection_rows = selection_rows[:22]
    names = [row["model"] + " [" + row["window"] + "]" for row in selection_rows]
    selection_scores = [row["mdape_mean"] for row in selection_rows]
    report_scores = [report_by_key[(row["model"], row["window"])]["mdape_mean"] for row in selection_rows]

    positions = np.arange(len(names))
    figure, axis = plt.subplots(figsize=(10, 9))
    axis.barh(positions - 0.2, selection_scores, height=0.4, color="#8AA7AD", label="Selection folds (May-Aug)")
    axis.barh(positions + 0.2, report_scores, height=0.4, color="#064A56", label="Report folds (Sep-Oct)")
    axis.set_yticks(positions)
    axis.set_yticklabels(names, fontsize=8)
    axis.invert_yaxis()
    axis.set_xlabel("Median abs % error (lower is better)")
    axis.set_title("Model bake-off: best window of each model, sorted by selection score")
    axis.legend()
    figure.tight_layout()
    figure.savefig(OUTPUT_CHART, dpi=150)
    plt.close(figure)


def print_table(title, table, limit):
    """Print the best rows of a summary table."""
    print(title)
    for row in table[:limit]:
        print(f"  {row['model']:26s} window={row['window']:9s} MdAPE {row['mdape_mean']:.2f}% "
              f"(std {row['mdape_std']:.2f}, h1 {row['mdape_horizon1']:.2f}, h2 {row['mdape_horizon2']:.2f})")


def main():
    start_time = time.time()
    raw = load_csv(TRAIN_PATH)
    labelled = prepare_data(raw, get_weight_medians(raw))
    specs = build_specs()
    print(len(specs), "candidate specs x", len(WINDOWS), "windows x", len(TEST_MONTHS) * len(HORIZONS), "folds", flush=True)

    records = []
    stored_predictions = {}
    for test_month in TEST_MONTHS:
        for horizon in HORIZONS:
            records.extend(run_one_fold(labelled, test_month, horizon, specs, stored_predictions))
            print(f"done {MONTH_NAMES[test_month]} h{horizon}  ({time.time() - start_time:.0f}s)", flush=True)

    blend_members = add_blends(labelled, records, stored_predictions)
    selection_table = summarise(records, SELECTION_MONTHS)
    report_table = summarise(records, REPORT_MONTHS)

    results = {
        "description": "Bake-off of model families on walk-forward folds. Chosen on May-Aug, reported on Sep-Oct.",
        "windows_tested": [str(window) for window in WINDOWS],
        "specs": specs,
        "blend_members_chosen_on_selection_months": blend_members,
        "selection_table": selection_table,
        "report_table": report_table,
        "average_fit_seconds": average_fit_seconds(records),
        "all_folds": records,
        "run_seconds": round(time.time() - start_time, 1),
    }
    os.makedirs(REPORT_FOLDER, exist_ok=True)
    with open(OUTPUT_JSON, "w") as output_file:
        json.dump(results, output_file, indent=2)
    save_chart(selection_table, report_table)

    print()
    print_table("SELECTION folds (May-Aug), best 15:", selection_table, 15)
    print_table("REPORT folds (Sep-Oct), best 15:", report_table, 15)
    print("Blend members:", blend_members)
    print("Total seconds:", results["run_seconds"])


if __name__ == "__main__":
    main()
