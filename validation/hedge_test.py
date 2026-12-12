"""Does adding a random forest to the blend protect us when the training history is short?

Run:  python -m validation.hedge_test

Why: the benchmark blend (lgbm+sarimax, catboost+ols, xgb+ols) over-predicts when
the training months stop before the market turns (train Jan-Jun, Jan-May).
A plain random forest has no trend stage and stays good there, but is a bit worse
when 8-9 months are available.

Candidates (all trained on months 1..L, tested on every later month):
    blend3        benchmark: average of the 3 members
    blend4        average of the 3 members + plain:rf          (rf weight 25%)
    mix80_20      80% blend3 + 20% plain:rf
    mix50_50      50% blend3 + 50% plain:rf
    plain:rf      the random forest alone

DECISION RULE (written before running):
    adopt a hedge only if, compared with blend3, it
      (a) lowers the mean error in the short-history scenarios (L = 5, 6) and
      (b) costs at most 0.05 points in the realistic scenarios (L = 8, 9).
    Otherwise keep blend3.

Outputs: reports/hedge_test.md and rows in reports/experiment_log.csv (family exp7_hedge).
"""

import os
import time
import warnings

import numpy as np
import pandas as pd

from validation.evaluate import score_predictions
from src.candidates import fit_spec, predict_spec
from src.data_prep import TRAIN_PATH, get_weight_medians, load_csv, prepare_data
from src.experiment_log import LOG_PATH, make_log_row, save_log
from src.model import clean_training_rows, select_window

warnings.filterwarnings("ignore")

MARKDOWN_PATH = os.path.join("reports", "hedge_test.md")

LAST_MONTHS = [4, 5, 6, 7, 8, 9]
MEMBERS = ["two_stage:lgbm:sarimax", "two_stage:catboost:ols", "two_stage:xgb:ols"]
FOREST = "plain:rf"
CANDIDATES = ["blend3", "blend4", "mix80_20", "mix50_50", "plain:rf"]
SHORT_HISTORY = [5, 6]
REALISTIC = [8, 9]
MAX_COST = 0.05


def combine(blend3_prediction, forest_prediction, member_predictions):
    """All candidate predictions for one test month, as a dict name -> prices."""
    return {
        "blend3": blend3_prediction,
        "blend4": np.mean(member_predictions + [forest_prediction], axis=0),
        "mix80_20": 0.8 * blend3_prediction + 0.2 * forest_prediction,
        "mix50_50": 0.5 * blend3_prediction + 0.5 * forest_prediction,
        "plain:rf": forest_prediction,
    }


def run_scenario(labelled, last_month):
    """Train once on months 1..last_month, score every candidate on every later month."""
    train_frame = select_window(labelled, last_month, "expanding")
    clean_train = clean_training_rows(train_frame)
    months = sorted(train_frame["month_number"].unique().tolist())
    start = time.time()
    fitted_members = [fit_spec(spec, clean_train) for spec in MEMBERS]
    fitted_forest = fit_spec(FOREST, clean_train)
    seconds = round(time.time() - start, 2)

    rows = []
    for test_month in range(last_month + 1, 11):
        test_frame = labelled[labelled["month_number"] == test_month]
        actual = test_frame["posted_rate"].to_numpy()
        member_predictions = [predict_spec(model, test_frame) for model in fitted_members]
        forest_prediction = predict_spec(fitted_forest, test_frame)
        blend3_prediction = np.mean(member_predictions, axis=0)
        candidates = combine(blend3_prediction, forest_prediction, member_predictions)
        for name in CANDIDATES:
            rows.append(make_log_row(
                "exp7_hedge", "holdout_train_1-" + str(last_month), name, months, True, len(clean_train),
                test_month, test_month - last_month, len(actual),
                score_predictions(actual, candidates[name]), seconds))
    print("  scenario done: train months 1-" + str(last_month), flush=True)
    return rows


def main():
    raw = load_csv(TRAIN_PATH)
    labelled = prepare_data(raw, get_weight_medians(raw))

    new_rows = []
    for last_month in LAST_MONTHS:
        new_rows.extend(run_scenario(labelled, last_month))

    old_log = pd.read_csv(LOG_PATH)
    old_log = old_log[old_log["family"] != "exp7_hedge"]
    save_log(old_log.to_dict("records") + new_rows)

    frame = pd.DataFrame(new_rows)
    mean_table = frame.groupby(["setting", "spec"])["mdape"].mean().unstack()
    order = ["holdout_train_1-" + str(last_month) for last_month in LAST_MONTHS]
    mean_table = mean_table.loc[order][CANDIDATES]
    gap_table = mean_table.sub(mean_table["blend3"], axis=0)

    short_gap = gap_table.loc[["holdout_train_1-" + str(m) for m in SHORT_HISTORY]].mean()
    real_gap = gap_table.loc[["holdout_train_1-" + str(m) for m in REALISTIC]].mean()

    verdicts = {}
    for name in ["blend4", "mix80_20", "mix50_50"]:
        helps = short_gap[name] < 0
        cheap = real_gap[name] <= MAX_COST
        verdicts[name] = "ADOPT" if (helps and cheap) else "do not adopt"

    lines = ["# Random-forest hedge test\n",
             "Mean MdAPE over all later test months (lower is better). Scenario = train on months 1..L.\n",
             "| scenario | " + " | ".join(CANDIDATES) + " |", "|---|" + "---|" * len(CANDIDATES)]
    for setting, row in mean_table.iterrows():
        lines.append("| " + setting + " | " + " | ".join(format(value, ".2f") for value in row) + " |")
    lines.append("\nGap to blend3 (points; negative = better than blend3):\n")
    lines.append("| scenario | " + " | ".join(CANDIDATES) + " |")
    lines.append("|---|" + "---|" * len(CANDIDATES))
    for setting, row in gap_table.iterrows():
        lines.append("| " + setting + " | " + " | ".join(format(value, "+.2f") for value in row) + " |")
    lines.append("\nDecision rule: lower the error in L=5,6 on average AND cost at most "
                 + str(MAX_COST) + " points in L=8,9 on average.\n")
    lines.append("| candidate | mean gap L=5,6 | mean gap L=8,9 | verdict |")
    lines.append("|---|---|---|---|")
    for name in ["blend4", "mix80_20", "mix50_50"]:
        lines.append("| " + name + " | " + format(short_gap[name], "+.2f") + " | "
                     + format(real_gap[name], "+.2f") + " | " + verdicts[name] + " |")
    with open(MARKDOWN_PATH, "w") as markdown_file:
        markdown_file.write("\n".join(lines) + "\n")

    print("\nMean MdAPE:")
    print(mean_table.round(2).to_string())
    print("\nGap to blend3:")
    print(gap_table.round(2).to_string())
    print("\nVerdicts:")
    for name in ["blend4", "mix80_20", "mix50_50"]:
        print(f"  {name:10s} short-history gap {short_gap[name]:+.2f}   realistic gap {real_gap[name]:+.2f}   -> {verdicts[name]}")


if __name__ == "__main__":
    main()
