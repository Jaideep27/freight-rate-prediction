"""Should every boosted member use the SARIMAX trend instead of the linear (OLS) trend?

Run:  python -m validation.all_sarimax_check

The blend used SARIMAX for LightGBM only (CatBoost and XGBoost used the linear trend) when this was run; the result led to the switch to all-SARIMAX.
The benchmark table showed SARIMAX variants ahead of OLS variants in 2 of 3 scenarios, so this
tests the blends that follow from that, on the same scenarios as the hedge test
(train on months 1..L, test on every later month, L = 4 ... 9).

Blends (all have the plain random forest as 4th member, equal weights):
    current       lgbm:sarimax, catboost:ols,     xgb:ols,     rf     (the model submitted before this check)
    all_sarimax   lgbm:sarimax, catboost:sarimax, xgb:sarimax, rf
    all_ols       lgbm:ols,     catboost:ols,     xgb:ols,     rf

DECISION RULE (written before running):
    switch to all_sarimax only if, compared with current, it has a lower mean MdAPE
    in at least 5 of the 6 scenarios AND the mean gain over the 6 scenarios is at least 0.05 points.
    Otherwise keep current.

Outputs: reports/all_sarimax_check.md and rows in reports/experiment_log.csv (family exp11_all_sarimax).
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

MARKDOWN_PATH = os.path.join("reports", "all_sarimax_check.md")

LAST_MONTHS = [4, 5, 6, 7, 8, 9]
BOOSTERS = ["lgbm", "catboost", "xgb"]
TRENDS = ["sarimax", "ols"]
FOREST = "plain:rf"

BLENDS = {
    "current": ["two_stage:lgbm:sarimax", "two_stage:catboost:ols", "two_stage:xgb:ols", FOREST],
    "all_sarimax": ["two_stage:lgbm:sarimax", "two_stage:catboost:sarimax", "two_stage:xgb:sarimax", FOREST],
    "all_ols": ["two_stage:lgbm:ols", "two_stage:catboost:ols", "two_stage:xgb:ols", FOREST],
}
MIN_SCENARIOS_BETTER = 5
MIN_MEAN_GAIN = 0.05


def all_specs():
    """Every model that any blend needs, each one listed once."""
    specs = []
    for booster in BOOSTERS:
        for trend in TRENDS:
            specs.append("two_stage:" + booster + ":" + trend)
    specs.append(FOREST)
    return specs


def run_scenario(labelled, last_month):
    """Train every model once on months 1..last_month, score every blend on every later month."""
    train_frame = select_window(labelled, last_month, "expanding")
    clean_train = clean_training_rows(train_frame)
    months = sorted(train_frame["month_number"].unique().tolist())
    start = time.time()
    fitted = {}
    for spec in all_specs():
        fitted[spec] = fit_spec(spec, clean_train)
    seconds = round(time.time() - start, 2)

    rows = []
    for test_month in range(last_month + 1, 11):
        test_frame = labelled[labelled["month_number"] == test_month]
        actual = test_frame["posted_rate"].to_numpy()
        member_predictions = {}
        for spec in all_specs():
            member_predictions[spec] = predict_spec(fitted[spec], test_frame)
        for blend_name, members in BLENDS.items():
            blend_prediction = np.mean([member_predictions[spec] for spec in members], axis=0)
            rows.append(make_log_row(
                "exp11_all_sarimax", "holdout_train_1-" + str(last_month), blend_name, months, True,
                len(clean_train), test_month, test_month - last_month, len(actual),
                score_predictions(actual, blend_prediction), seconds))
    print("  scenario done: train months 1-" + str(last_month), flush=True)
    return rows


def main():
    raw = load_csv(TRAIN_PATH)
    labelled = prepare_data(raw, get_weight_medians(raw))

    new_rows = []
    for last_month in LAST_MONTHS:
        new_rows.extend(run_scenario(labelled, last_month))

    old_log = pd.read_csv(LOG_PATH)
    old_log = old_log[old_log["family"] != "exp11_all_sarimax"]
    save_log(old_log.to_dict("records") + new_rows)

    frame = pd.DataFrame(new_rows)
    blend_names = list(BLENDS.keys())
    mean_table = frame.groupby(["setting", "spec"])["mdape"].mean().unstack()
    order = ["holdout_train_1-" + str(last_month) for last_month in LAST_MONTHS]
    mean_table = mean_table.loc[order][blend_names]
    gap_table = mean_table.sub(mean_table["current"], axis=0)

    scenarios_better = int((gap_table["all_sarimax"] < 0).sum())
    mean_gain = float(-gap_table["all_sarimax"].mean())
    adopt = scenarios_better >= MIN_SCENARIOS_BETTER and mean_gain >= MIN_MEAN_GAIN
    verdict = "SWITCH to all_sarimax" if adopt else "keep current"

    lines = ["# All-SARIMAX blend check\n",
             "Mean MdAPE over all later test months (lower is better). Scenario = train on months 1..L. "
             "Every blend has the plain random forest as 4th member.\n",
             "| scenario | " + " | ".join(blend_names) + " |", "|---|" + "---|" * len(blend_names)]
    for setting, row in mean_table.iterrows():
        lines.append("| " + setting + " | " + " | ".join(format(value, ".2f") for value in row) + " |")
    lines.append("\nGap to current (points; negative = better than current):\n")
    lines.append("| scenario | " + " | ".join(blend_names) + " |")
    lines.append("|---|" + "---|" * len(blend_names))
    for setting, row in gap_table.iterrows():
        lines.append("| " + setting + " | " + " | ".join(format(value, "+.2f") for value in row) + " |")
    lines.append("\nDecision rule: all_sarimax is better in at least " + str(MIN_SCENARIOS_BETTER)
                 + " of 6 scenarios AND mean gain at least " + str(MIN_MEAN_GAIN) + " points.\n")
    lines.append("| scenarios better | mean gain (points) | verdict |")
    lines.append("|---|---|---|")
    lines.append("| " + str(scenarios_better) + " of 6 | " + format(mean_gain, "+.3f") + " | " + verdict + " |")
    with open(MARKDOWN_PATH, "w") as markdown_file:
        markdown_file.write("\n".join(lines) + "\n")

    print("\nMean MdAPE:")
    print(mean_table.round(2).to_string())
    print("\nGap to current:")
    print(gap_table.round(2).to_string())
    print("\nall_sarimax better in " + str(scenarios_better) + " of 6 scenarios, mean gain "
          + format(mean_gain, "+.3f") + " -> " + verdict)


if __name__ == "__main__":
    main()
