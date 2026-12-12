"""Walk-forward validation: compares models and windows, picks the best setup.

Run:  python -m validation.evaluate

How the folds work (training months ALWAYS come before the test month):
  - Test month T is one of May ... October.
  - horizon 1: train on months up to T-1  (November is 1 month ahead)
  - horizon 2: train on months up to T-2  (December is 2 months ahead)
  - Training window: last 3, 4 or 6 months, or "expanding" (from January).

Choosing vs. reporting (nested validation):
  - The setup is CHOSEN using test months May-Aug only.
  - The score of that setup is REPORTED on test months Sep-Oct, which were
    not used for choosing anything.

Results go to reports/metrics.json and two charts in reports/.
"""

import json
import os
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_prep import TRAIN_PATH, get_weight_medians, load_csv, prepare_data
from src.model import fit_and_predict, select_window

REPORT_FOLDER = "reports"
MONTH_NAMES = {5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}

SELECTION_MONTHS = [5, 6, 7, 8]   # used to choose the setup
REPORT_MONTHS = [9, 10]           # used only to report the chosen setup
TEST_MONTHS = SELECTION_MONTHS + REPORT_MONTHS
HORIZONS = [1, 2]
SLIDING_WINDOWS = [3, 4, 6]
ALL_WINDOWS = SLIDING_WINDOWS + ["expanding"]


def percent_errors(actual, predicted):
    """Absolute percentage error of every row, in percent."""
    return np.abs(predicted - actual) / actual * 100.0


def score_predictions(actual, predicted):
    """Metrics for one fold. All numbers are in percent."""
    errors = percent_errors(actual, predicted)
    return {
        "mdape": float(np.median(errors)),                  # median abs % error (main metric)
        "mape": float(np.mean(errors)),                     # mean abs % error
        "within_5_percent": float(np.mean(errors <= 5.0) * 100.0),
        "bias_percent": float(np.median((predicted - actual) / actual) * 100.0),
    }


def make_record(model_name, window, horizon, test_month, train_months, n_train, actual, predicted):
    """One result row for one (model, window, horizon, test month)."""
    record = {
        "model": model_name,
        "window": window,
        "horizon": horizon,
        "test_month": test_month,
        "train_months": train_months,
        "n_train_rows": n_train,
        "n_test_rows": int(len(actual)),
    }
    record.update(score_predictions(actual, predicted))
    return record


def run_one_fold(labelled, test_month, horizon):
    """Run every model and window for one test month and one horizon."""
    last_train_month = test_month - horizon
    test_frame = labelled[labelled["month_number"] == test_month]
    actual = test_frame["posted_rate"].to_numpy()
    records = []
    two_stage_predictions = []

    # the rate-per-mile baseline: one fit per window
    # then plain LightGBM, two-stage, and two-stage split
    for model_name in ["rate_per_mile", "plain_lgbm", "two_stage", "two_stage_split"]:
        for window in ALL_WINDOWS:
            if model_name == "two_stage_split" and window == "expanding":
                continue   # identical to "two_stage" with expanding window
            train_frame = select_window(labelled, last_train_month, window)
            predicted = fit_and_predict(model_name, window, labelled, last_train_month, test_frame)
            record = make_record(
                model_name, window, horizon, test_month,
                sorted(train_frame["month_number"].unique().tolist()),
                int(len(train_frame)), actual, predicted,
            )
            records.append(record)
            if model_name == "two_stage":
                two_stage_predictions.append(predicted)

    # average of the four two-stage models trained on different windows
    average_prediction = np.mean(two_stage_predictions, axis=0)
    records.append(make_record(
        "two_stage_average", "all", horizon, test_month, [], 0, actual, average_prediction,
    ))
    return records


def setup_key(record):
    """A setup is a model plus a window, e.g. ('two_stage', 6)."""
    return (record["model"], str(record["window"]))


def summarise(records, months):
    """Mean and spread of MdAPE per setup over the given test months.

    Returns a list of dicts, one per setup, sorted from best to worst.
    """
    values_by_setup = {}
    for record in records:
        if record["test_month"] not in months:
            continue
        key = setup_key(record)
        if key not in values_by_setup:
            values_by_setup[key] = {"mdape": [], "mape": [], "h1": [], "h2": []}
        values_by_setup[key]["mdape"].append(record["mdape"])
        values_by_setup[key]["mape"].append(record["mape"])
        if record["horizon"] == 1:
            values_by_setup[key]["h1"].append(record["mdape"])
        else:
            values_by_setup[key]["h2"].append(record["mdape"])

    rows = []
    for key, values in values_by_setup.items():
        rows.append({
            "model": key[0],
            "window": key[1],
            "n_folds": len(values["mdape"]),
            "mdape_mean": float(np.mean(values["mdape"])),
            "mdape_std": float(np.std(values["mdape"])),
            "mdape_worst_fold": float(np.max(values["mdape"])),
            "mdape_horizon1": float(np.mean(values["h1"])),
            "mdape_horizon2": float(np.mean(values["h2"])),
            "mape_mean": float(np.mean(values["mape"])),
        })
    rows.sort(key=lambda row: row["mdape_mean"])
    return rows


def make_charts(records, selected, report_table):
    """Save two charts: score by setup, and score by test month."""
    os.makedirs(REPORT_FOLDER, exist_ok=True)

    # Chart 1: mean MdAPE on the report months for the best window of each model
    best_per_model = {}
    for row in report_table:
        if row["model"] not in best_per_model:
            best_per_model[row["model"]] = row
    # (report_table is sorted, so the first row of each model is its best window)
    names = list(best_per_model.keys())
    values = [best_per_model[name]["mdape_mean"] for name in names]
    labels = [name + "\n(window " + best_per_model[name]["window"] + ")" for name in names]
    figure, axis = plt.subplots(figsize=(9, 4.5))
    axis.bar(labels, values, color="#064A56")
    axis.set_ylabel("Median abs % error (Sep-Oct folds)")
    axis.set_title("Report folds: best window of each model")
    for index, value in enumerate(values):
        axis.text(index, value, f"{value:.2f}%", ha="center", va="bottom", fontsize=9)
    figure.tight_layout()
    figure.savefig(os.path.join(REPORT_FOLDER, "model_comparison.png"), dpi=150)
    plt.close(figure)

    # Chart 2: MdAPE per test month for the selected setup vs two baselines
    figure, axis = plt.subplots(figsize=(9, 4.5))
    lines = [
        ("selected: " + selected["model"] + " / " + selected["window"], selected["model"], selected["window"], "#064A56"),
        ("plain_lgbm / 6", "plain_lgbm", "6", "#C75B12"),
        ("rate_per_mile / expanding", "rate_per_mile", "expanding", "#8A8A8A"),
    ]
    for label, model_name, window, color in lines:
        for horizon, style in [(1, "-"), (2, "--")]:
            months = []
            scores = []
            for record in records:
                if record["model"] == model_name and str(record["window"]) == window and record["horizon"] == horizon:
                    months.append(record["test_month"])
                    scores.append(record["mdape"])
            order = np.argsort(months)
            months = np.array(months)[order]
            scores = np.array(scores)[order]
            axis.plot(months, scores, style, marker="o", color=color, label=label + f" (h={horizon})")
    axis.axvline(8.5, color="#999999", linewidth=1)
    axis.text(8.55, axis.get_ylim()[1] * 0.95, "report folds", fontsize=9, color="#555555", va="top")
    axis.set_xticks(TEST_MONTHS)
    axis.set_xticklabels([MONTH_NAMES[month] for month in TEST_MONTHS])
    axis.set_ylabel("Median abs % error")
    axis.set_title("Error by test month (solid: 1 month ahead, dashed: 2 months ahead)")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(os.path.join(REPORT_FOLDER, "error_by_month.png"), dpi=150)
    plt.close(figure)


def main():
    start_time = time.time()
    raw = load_csv(TRAIN_PATH)
    weight_medians = get_weight_medians(raw)
    labelled = prepare_data(raw, weight_medians)

    records = []
    for test_month in TEST_MONTHS:
        for horizon in HORIZONS:
            fold_records = run_one_fold(labelled, test_month, horizon)
            records.extend(fold_records)
            print(f"done test month {MONTH_NAMES[test_month]} horizon {horizon}  ({time.time() - start_time:.0f}s)", flush=True)

    selection_table = summarise(records, SELECTION_MONTHS)
    best = selection_table[0]
    selected = {"model": best["model"], "window": best["window"]}

    # the report table lists every setup on the report months,
    # but the "selected" setup was chosen using May-Aug only
    report_table = summarise(records, REPORT_MONTHS)

    selected_report_row = None
    for row in report_table:
        if row["model"] == selected["model"] and row["window"] == selected["window"]:
            selected_report_row = row

    metrics = {
        "description": "Walk-forward validation. Setup chosen on test months May-Aug, reported on Sep-Oct.",
        "selection_months": [MONTH_NAMES[month] for month in SELECTION_MONTHS],
        "report_months": [MONTH_NAMES[month] for month in REPORT_MONTHS],
        "selected_setup": selected,
        "selected_setup_selection_scores": best,
        "selected_setup_report_scores": selected_report_row,
        "selection_table": selection_table,
        "report_table": report_table,
        "all_folds": records,
        "weight_medians": weight_medians,
        "run_seconds": round(time.time() - start_time, 1),
    }
    os.makedirs(REPORT_FOLDER, exist_ok=True)
    with open(os.path.join(REPORT_FOLDER, "metrics.json"), "w") as metrics_file:
        json.dump(metrics, metrics_file, indent=2)

    make_charts(records, selected, report_table)

    print()
    print("Selection months (May-Aug), best 8 setups:")
    for row in selection_table[:8]:
        print(f"  {row['model']:18s} window={row['window']:10s} MdAPE mean {row['mdape_mean']:.2f}%  (h1 {row['mdape_horizon1']:.2f}%, h2 {row['mdape_horizon2']:.2f}%)")
    print("Report months (Sep-Oct), best 8 setups:")
    for row in report_table[:8]:
        print(f"  {row['model']:18s} window={row['window']:10s} MdAPE mean {row['mdape_mean']:.2f}%  (h1 {row['mdape_horizon1']:.2f}%, h2 {row['mdape_horizon2']:.2f}%)")
    print("Selected setup:", selected)
    print("Its report score:", selected_report_row)


if __name__ == "__main__":
    main()
