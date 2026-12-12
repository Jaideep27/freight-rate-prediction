"""Training-pattern experiments. Every run is written to reports/experiment_log.csv.

Run:  python -m validation.training_patterns

All validation here is by TIME: a model only ever predicts months AFTER the
months it was trained on. (Random or leave-one-month-out folds would train on
the future, so they are not used.)

Experiments (the models are the three members of the final blend, plus their
average "blend3"):
  exp1_holdout    Train on months 1..L (L = 3..9), test on ALL later months.
                  "Train 8 months, test the rest" and all its cousins.
  exp3_sliding    Train on only the last W months (W = 2..8) or on everything
                  ("expanding"), walk-forward, horizon 1 and 2.
                  (the expanding version is the same idea as sklearn's TimeSeriesSplit)
  exp4_split      Trend part trained on ALL history, load part only on the last W months.
  exp5_recency    Train on everything, but recent months count more
                  (weight halves every `half_life` months).
Older results (evaluate.py and compare_models.py) are imported into the same log.

Outputs: reports/experiment_log.csv, reports/experiment_summary.md and two charts.
"""

import os
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from validation.evaluate import score_predictions
from src.candidates import fit_spec, predict_spec
from src.data_prep import TRAIN_PATH, get_weight_medians, load_csv, prepare_data
from src.experiment_log import import_previous_results, make_log_row, save_log
from src.model import clean_training_rows, select_window

warnings.filterwarnings("ignore")

SUMMARY_PATH = os.path.join("reports", "experiment_summary.md")

# The three members of the final blend.
SPECS = ["two_stage:lgbm:sarimax", "two_stage:catboost:ols", "two_stage:xgb:ols"]
SHORT_NAMES = {
    "two_stage:lgbm:sarimax": "lgbm+sarimax",
    "two_stage:catboost:ols": "catboost+ols",
    "two_stage:xgb:ols": "xgb+ols",
    "blend3": "blend3",
}

HOLDOUT_LENGTHS = [3, 4, 5, 6, 7, 8, 9]
SLIDING_LENGTHS = [2, 3, 4, 5, 6, 7, 8]
SPLIT_LENGTHS = [3, 4, 6]
HALF_LIVES = [2, 3, 4, 6]
WALK_TEST_MONTHS = [5, 6, 7, 8, 9, 10]

# Folds that EVERY sliding window up to 7 months (set A) / 8 months (set B) can be scored on.
COMMON_FOLDS_A = [(8, 1), (9, 1), (9, 2), (10, 1), (10, 2)]
COMMON_FOLDS_B = [(9, 1), (10, 1), (10, 2)]
ALL_WALK_FOLDS = [(month, horizon) for month in WALK_TEST_MONTHS for horizon in [1, 2]]


# ---------------------------------------------------------------------------
# Fitting and scoring
# ---------------------------------------------------------------------------

def make_recency_weights(clean_train, half_life):
    """Weight of each training row: 1.0 for the newest day, halved every half_life months."""
    months = clean_train["months_since_start"].to_numpy()
    age_in_months = months.max() - months
    return 0.5 ** (age_in_months / half_life)


def fit_models(clean_train, clean_trend=None, half_life=None):
    """Fit the three blend members. Returns {spec: (model, seconds)}."""
    weights = None
    if half_life is not None:
        weights = make_recency_weights(clean_train, half_life)
    fitted = {}
    for spec in SPECS:
        start = time.time()
        try:
            model = fit_spec(spec, clean_train, sample_weight=weights, trend_frame=clean_trend)
        except Exception as error:
            print("   FAILED", spec, type(error).__name__, str(error)[:80], flush=True)
            continue
        fitted[spec] = (model, round(time.time() - start, 2))
    return fitted


def score_models(fitted, info, test_frame, test_month, horizon):
    """Predict one test month with every fitted model and the blend. Returns log rows."""
    actual = test_frame["posted_rate"].to_numpy()
    rows = []
    all_predictions = []
    for spec, (model, seconds) in fitted.items():
        predicted = predict_spec(model, test_frame)
        all_predictions.append(predicted)
        rows.append(make_log_row(
            info["family"], info["setting"], spec, info["months"], info["complete"],
            info["n_rows"], test_month, horizon, len(actual),
            score_predictions(actual, predicted), seconds))
    if len(all_predictions) == len(SPECS):
        blended = np.mean(all_predictions, axis=0)
        total_seconds = round(sum(seconds for _, seconds in fitted.values()), 2)
        rows.append(make_log_row(
            info["family"], info["setting"], "blend3", info["months"], info["complete"],
            info["n_rows"], test_month, horizon, len(actual),
            score_predictions(actual, blended), total_seconds))
    return rows


def month_list(frame):
    """Sorted list of the month numbers present in a frame."""
    return sorted(frame["month_number"].unique().tolist())


# ---------------------------------------------------------------------------
# The experiments
# ---------------------------------------------------------------------------

def run_holdout_experiment(labelled, rows):
    """exp1: train on months 1..L once, then test on every later month."""
    for last_month in HOLDOUT_LENGTHS:
        train_frame = select_window(labelled, last_month, "expanding")
        clean_train = clean_training_rows(train_frame)
        fitted = fit_models(clean_train)
        info = {"family": "exp1_holdout", "setting": "holdout_train_1-" + str(last_month),
                "months": month_list(train_frame), "complete": True, "n_rows": len(clean_train)}
        for test_month in range(last_month + 1, 11):
            test_frame = labelled[labelled["month_number"] == test_month]
            rows.extend(score_models(fitted, info, test_frame, test_month, test_month - last_month))
        print("  exp1 done: train months 1-" + str(last_month), flush=True)


def run_sliding_experiment(labelled, rows):
    """exp3: walk-forward with windows of different length, and expanding."""
    windows = SLIDING_LENGTHS + ["expanding"]
    for window in windows:
        for horizon in [1, 2]:
            for test_month in range(3, 11):
                last_month = test_month - horizon
                if window == "expanding":
                    if last_month < 2:
                        continue
                    complete = True
                else:
                    if last_month - window + 1 < 1:
                        continue          # the window would start before January
                    complete = True
                train_frame = select_window(labelled, last_month, window)
                clean_train = clean_training_rows(train_frame)
                fitted = fit_models(clean_train)
                setting = "expanding" if window == "expanding" else "slide_W" + str(window)
                info = {"family": "exp3_sliding", "setting": setting, "months": month_list(train_frame),
                        "complete": complete, "n_rows": len(clean_train)}
                test_frame = labelled[labelled["month_number"] == test_month]
                rows.extend(score_models(fitted, info, test_frame, test_month, horizon))
        print("  exp3 done: window", window, flush=True)


def run_recency_and_split_experiments(labelled, rows):
    """exp4 (split windows) and exp5 (recency weights) on the walk-forward test months."""
    for test_month in WALK_TEST_MONTHS:
        test_frame = labelled[labelled["month_number"] == test_month]
        for horizon in [1, 2]:
            last_month = test_month - horizon
            history = select_window(labelled, last_month, "expanding")
            clean_history = clean_training_rows(history)

            for half_life in HALF_LIVES:
                fitted = fit_models(clean_history, None, half_life)
                info = {"family": "exp5_recency", "setting": "expanding_halflife_" + str(half_life),
                        "months": month_list(history), "complete": True, "n_rows": len(clean_history)}
                rows.extend(score_models(fitted, info, test_frame, test_month, horizon))

            for window in SPLIT_LENGTHS:
                clean_window = select_window(clean_history, last_month, window)
                fitted = fit_models(clean_window, clean_history)
                info = {"family": "exp4_split", "setting": "split_trendAll_loadW" + str(window),
                        "months": month_list(clean_window), "complete": (last_month - window + 1) >= 1,
                        "n_rows": len(clean_window)}
                rows.extend(score_models(fitted, info, test_frame, test_month, horizon))
        print("  exp4/exp5 done: test month", test_month, flush=True)


# ---------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------

def keep_folds(frame, folds):
    """Keep only rows whose (test_month, horizon) is in the list of folds."""
    wanted = set(folds)
    mask = []
    for test_month, horizon in zip(frame["test_month"], frame["horizon"]):
        mask.append((test_month, horizon) in wanted)
    return frame[np.array(mask)]


def mean_by_setting(frame, folds, order):
    """Table: one row per setting, one column per model, mean MdAPE over the given folds.

    Only settings that have ALL the folds are kept, so the numbers compare fairly.
    """
    frame = keep_folds(frame, folds)
    counts = frame.groupby(["setting", "spec"])["mdape"].count().unstack()
    means = frame.groupby(["setting", "spec"])["mdape"].mean().unstack()
    complete_settings = []
    for setting in order:
        if setting in counts.index and counts.loc[setting].min() == len(folds):
            complete_settings.append(setting)
    table = means.loc[complete_settings]
    column_order = [name for name in ["blend3"] + SPECS if name in table.columns]
    return table[column_order]


def format_table(table, decimals=2):
    """Turn a DataFrame into a markdown table (numbers rounded)."""
    short_columns = [SHORT_NAMES.get(name, name) for name in table.columns]
    lines = ["| setting | " + " | ".join(short_columns) + " |",
             "|---|" + "---|" * len(short_columns)]
    for setting, row in table.iterrows():
        cells = []
        for value in row:
            cells.append("" if pd.isna(value) else format(value, "." + str(decimals) + "f"))
        lines.append("| " + str(setting) + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def holdout_tables(log):
    """exp1: mean MdAPE over all test months, and split by horizon."""
    frame = log[log["family"] == "exp1_holdout"].copy()
    order = ["holdout_train_1-" + str(length) for length in HOLDOUT_LENGTHS]
    all_months = frame.groupby(["setting", "spec"])["mdape"].mean().unstack().loc[order]
    column_order = [name for name in ["blend3"] + SPECS if name in all_months.columns]
    all_months = all_months[column_order]

    blend = frame[frame["spec"] == "blend3"].copy()
    horizon_text = []
    for horizon in blend["horizon"]:
        horizon_text.append("h1" if horizon == 1 else ("h2" if horizon == 2 else "h3+"))
    blend["horizon_group"] = horizon_text
    by_horizon = blend.groupby(["setting", "horizon_group"])["mdape"].mean().unstack().loc[order]
    by_horizon = by_horizon[[name for name in ["h1", "h2", "h3+"] if name in by_horizon.columns]]
    return all_months, by_horizon


def recency_split_table(log):
    """exp4/exp5 against the baselines, on the same folds, split into selection / report months."""
    wanted_settings = (["expanding"] + ["expanding_halflife_" + str(h) for h in HALF_LIVES]
                       + ["split_trendAll_loadW" + str(w) for w in SPLIT_LENGTHS]
                       + ["slide_W" + str(w) for w in [3, 4, 6]])
    frame = log[(log["spec"] == "blend3") & (log["setting"].isin(wanted_settings))]
    frame = frame[frame["family"].isin(["exp3_sliding", "exp4_split", "exp5_recency"])]
    selection_folds = [fold for fold in ALL_WALK_FOLDS if fold[0] <= 8]
    report_folds = [fold for fold in ALL_WALK_FOLDS if fold[0] >= 9]
    rows = {}
    for setting in wanted_settings:
        one = frame[frame["setting"] == setting]
        selection_part = keep_folds(one, selection_folds)
        report_part = keep_folds(one, report_folds)
        rows[setting] = {
            "folds May-Aug": len(selection_part), "MdAPE May-Aug": selection_part["mdape"].mean(),
            "folds Sep-Oct": len(report_part), "MdAPE Sep-Oct": report_part["mdape"].mean(),
        }
    return pd.DataFrame(rows).T


def save_charts(holdout_all, holdout_by_horizon, window_table_a):
    """Two charts: accuracy vs training length (exp1), and vs window length (exp3)."""
    figure, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    lengths = HOLDOUT_LENGTHS
    for name in holdout_all.columns:
        axes[0].plot(lengths, holdout_all[name].to_numpy(), marker="o", label=SHORT_NAMES[name],
                     linewidth=2.5 if name == "blend3" else 1.2)
    axes[0].set_xlabel("Months of training (Jan ... )")
    axes[0].set_ylabel("Mean median-abs-% error over ALL later months")
    axes[0].set_title("Holdout: train on first L months, test the rest")
    axes[0].legend(fontsize=8)
    for setting in holdout_by_horizon.index:
        axes[1].plot(holdout_by_horizon.columns, holdout_by_horizon.loc[setting].to_numpy(),
                     marker="o", label=setting.replace("holdout_train_", "train "))
    axes[1].set_xlabel("Months between end of training and test month")
    axes[1].set_ylabel("blend3 median-abs-% error")
    axes[1].set_title("Error vs how far ahead we predict")
    axes[1].legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(os.path.join("reports", "exp_holdout_train_length.png"), dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    labels = [name.replace("slide_W", "W=") for name in window_table_a.index]
    for name in window_table_a.columns:
        axis.plot(labels, window_table_a[name].to_numpy(), marker="o", label=SHORT_NAMES[name],
                  linewidth=2.5 if name == "blend3" else 1.2)
    axis.set_xlabel("Training window (months)")
    axis.set_ylabel("Mean median-abs-% error on common folds")
    axis.set_title("Sliding window length (folds: Aug h1, Sep h1/h2, Oct h1/h2)")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(os.path.join("reports", "exp_window_length.png"), dpi=150)
    plt.close(figure)


def write_summary(log, holdout_all, holdout_by_horizon, window_a, window_b, recency_table):
    """Write reports/experiment_summary.md. Every number comes from the log."""
    lines = []
    lines.append("# Training-pattern experiments\n")
    lines.append("All numbers are the median absolute % error (MdAPE, lower is better), averaged over the "
                 "folds named in each section. Every row of every run is in `reports/experiment_log.csv`.\n")
    lines.append("Models: `lgbm+sarimax`, `catboost+ols`, `xgb+ols` and `blend3` (their average).\n")

    lines.append("## Experiment 1: train on the first L months, test on ALL later months\n")
    lines.append("Mean MdAPE over every later month (a longer training set has fewer, later test months).\n")
    lines.append(format_table(holdout_all) + "\n")
    lines.append("blend3 by how far ahead the month is predicted (h1 = the month right after training):\n")
    lines.append(format_table(holdout_by_horizon) + "\n")

    lines.append("## Experiment 3: sliding window length (walk-forward)\n")
    lines.append("Set A folds: Aug h1, Sep h1, Sep h2, Oct h1, Oct h2 (windows up to 7 months).\n")
    lines.append(format_table(window_a) + "\n")
    lines.append("Set B folds: Sep h1, Oct h1, Oct h2 (windows up to 8 months).\n")
    lines.append(format_table(window_b) + "\n")

    lines.append("## Experiments 4 and 5: split windows and recency weights (blend3)\n")
    lines.append("Folds: test months May-Oct, horizon 1 and 2 (12 folds). `slide_W` and `expanding` are the "
                 "reference patterns. W=3/4/6 windows that would start before January are not run in exp3, "
                 "so their fold counts are lower.\n")
    lines.append(format_table(recency_table) + "\n")

    with open(SUMMARY_PATH, "w") as summary_file:
        summary_file.write("\n".join(lines))


def main():
    start_time = time.time()
    raw = load_csv(TRAIN_PATH)
    labelled = prepare_data(raw, get_weight_medians(raw))

    rows = import_previous_results()
    print("Imported", len(rows), "rows from earlier experiments", flush=True)

    print("Experiment 1: holdout by training length", flush=True)
    run_holdout_experiment(labelled, rows)
    save_log(rows)
    print("Experiment 3: sliding window length", flush=True)
    run_sliding_experiment(labelled, rows)
    save_log(rows)
    print("Experiments 4 and 5: split windows and recency weights", flush=True)
    run_recency_and_split_experiments(labelled, rows)
    log = save_log(rows)
    print("Total log rows:", len(log), "  seconds:", round(time.time() - start_time), flush=True)

    # summaries
    holdout_all, holdout_by_horizon = holdout_tables(log)
    sliding = log[log["family"] == "exp3_sliding"]
    window_order_a = ["slide_W" + str(w) for w in range(2, 8)] + ["expanding"]
    window_order_b = ["slide_W" + str(w) for w in range(2, 9)] + ["expanding"]
    window_a = mean_by_setting(sliding, COMMON_FOLDS_A, window_order_a)
    window_b = mean_by_setting(sliding, COMMON_FOLDS_B, window_order_b)
    recency_table = recency_split_table(log)

    save_charts(holdout_all, holdout_by_horizon, window_a)
    write_summary(log, holdout_all, holdout_by_horizon, window_a, window_b, recency_table)

    print()
    print("EXP1 holdout, mean MdAPE over all later months:")
    print(holdout_all.round(2).to_string())
    print("EXP1 blend3 by horizon:")
    print(holdout_by_horizon.round(2).to_string())
    print("EXP3 window length, set A:")
    print(window_a.round(2).to_string())
    print("EXP3 window length, set B:")
    print(window_b.round(2).to_string())
    print("EXP4/5:")
    print(recency_table.round(2).to_string())


if __name__ == "__main__":
    main()
