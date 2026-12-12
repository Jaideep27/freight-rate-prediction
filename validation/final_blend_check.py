"""Training error vs test error of the FINAL 4-model average, one month ahead.

Run:  python -m validation.final_blend_check

For each test month T (May ... Oct): train the four final models on every month
from January to T-1, then
  - score the blend on the training rows it was fitted to   (training error)
  - score the blend on month T, which it has never seen      (test error)

Metrics:
  mdape            median absolute % error (all rows)
  mape             mean absolute % error (all rows)
  mape_normal      mean absolute % error on rows whose price is within 0.5x-2x of the
                   prediction (about 1.4% of prices are entry errors that nobody can predict)
  rmse_log_normal  root mean squared error of log(price) on those normal rows. This is the
                   same quantity the models minimise, so it is the "loss".
  within_5_percent share of rows predicted within 5%

Outputs: reports/final_blend_train_vs_test.md and rows in reports/experiment_log.csv
(family exp8_final_blend_h1).
"""

import os
import warnings

import numpy as np
import pandas as pd

from validation.evaluate import score_predictions
from src.final_model import FINAL_MEMBERS
from src.candidates import fit_spec, predict_spec
from src.data_prep import TRAIN_PATH, get_weight_medians, load_csv, prepare_data
from src.experiment_log import LOG_PATH, make_log_row, save_log
from src.model import OUTLIER_HIGH, OUTLIER_LOW, clean_training_rows, select_window

warnings.filterwarnings("ignore")

MARKDOWN_PATH = os.path.join("reports", "final_blend_train_vs_test.md")
TEST_MONTHS = [5, 6, 7, 8, 9, 10]
MONTH_NAMES = {5: "May", 6: "Jun", 7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct"}


def detailed_scores(actual, predicted):
    """All the metrics for one set of rows."""
    scores = score_predictions(actual, predicted)
    ratio = actual / predicted
    normal = (ratio >= OUTLIER_LOW) & (ratio <= OUTLIER_HIGH)
    percent_errors = np.abs(predicted - actual) / actual * 100.0
    log_errors = np.log(actual[normal]) - np.log(predicted[normal])
    scores["mape_normal"] = float(np.mean(percent_errors[normal]))
    scores["rmse_log_normal"] = float(np.sqrt(np.mean(log_errors ** 2)))
    scores["share_entry_errors"] = float(1.0 - np.mean(normal)) * 100.0
    return scores


def predict_blend(fitted_models, frame):
    """Equal-weight average of the four members' price predictions."""
    member_predictions = [predict_spec(model, frame) for model in fitted_models]
    return np.mean(member_predictions, axis=0)


def main():
    raw = load_csv(TRAIN_PATH)
    labelled = prepare_data(raw, get_weight_medians(raw))

    results = []
    log_rows = []
    for test_month in TEST_MONTHS:
        last_train_month = test_month - 1
        train_frame = select_window(labelled, last_train_month, "expanding")
        clean_train = clean_training_rows(train_frame)
        fitted_models = [fit_spec(spec, clean_train) for spec, _ in FINAL_MEMBERS]

        train_actual = clean_train["posted_rate"].to_numpy()
        train_scores = detailed_scores(train_actual, predict_blend(fitted_models, clean_train))

        test_frame = labelled[labelled["month_number"] == test_month]
        test_actual = test_frame["posted_rate"].to_numpy()
        test_scores = detailed_scores(test_actual, predict_blend(fitted_models, test_frame))

        results.append({"month": test_month, "train": train_scores, "test": test_scores,
                        "n_train": len(clean_train), "n_test": len(test_actual)})
        months = sorted(train_frame["month_number"].unique().tolist())
        log_rows.append(make_log_row(
            "exp8_final_blend_h1", "expanding_to_" + str(last_train_month), "blend4", months, True,
            len(clean_train), test_month, 1, len(test_actual), test_scores, None))
        print("  done test month", MONTH_NAMES[test_month], flush=True)

    old_log = pd.read_csv(LOG_PATH)
    old_log = old_log[old_log["family"] != "exp8_final_blend_h1"]
    save_log(old_log.to_dict("records") + log_rows)

    # tables
    metric_names = ["rmse_log_normal", "mdape", "mape_normal", "mape", "within_5_percent"]
    lines = ["# Final blend: training error vs test error, one month ahead\n",
             "Blend = average of lgbm+sarimax, catboost+sarimax, xgb+sarimax and a plain random forest. "
             "For test month T the models are trained on every month from January to T-1.\n",
             "rmse_log_normal is the models' own loss (root mean squared error of log price, rows within "
             "0.5x-2x of the prediction). mdape / mape are % errors. mape_normal ignores entry-error rows.\n",
             "| test month | train rows | rmse_log TRAIN | rmse_log TEST | MdAPE TRAIN | MdAPE TEST | "
             "MAPE(normal) TRAIN | MAPE(normal) TEST | MAPE(all) TEST | within 5% TEST | entry-error rows TEST |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for result in results:
        train, test = result["train"], result["test"]
        lines.append("| " + MONTH_NAMES[result["month"]] + " | " + str(result["n_train"]) + " | "
                     + format(train["rmse_log_normal"], ".4f") + " | " + format(test["rmse_log_normal"], ".4f") + " | "
                     + format(train["mdape"], ".2f") + " | " + format(test["mdape"], ".2f") + " | "
                     + format(train["mape_normal"], ".2f") + " | " + format(test["mape_normal"], ".2f") + " | "
                     + format(test["mape"], ".2f") + " | " + format(test["within_5_percent"], ".1f") + "% | "
                     + format(test["share_entry_errors"], ".2f") + "% |")
    averages = {}
    for part in ["train", "test"]:
        averages[part] = {name: float(np.mean([result[part][name] for result in results])) for name in metric_names + ["share_entry_errors"]}
    lines.append("| **mean** | | " + format(averages["train"]["rmse_log_normal"], ".4f") + " | "
                 + format(averages["test"]["rmse_log_normal"], ".4f") + " | "
                 + format(averages["train"]["mdape"], ".2f") + " | " + format(averages["test"]["mdape"], ".2f") + " | "
                 + format(averages["train"]["mape_normal"], ".2f") + " | " + format(averages["test"]["mape_normal"], ".2f") + " | "
                 + format(averages["test"]["mape"], ".2f") + " | " + format(averages["test"]["within_5_percent"], ".1f") + "% | "
                 + format(averages["test"]["share_entry_errors"], ".2f") + "% |")
    with open(MARKDOWN_PATH, "w") as markdown_file:
        markdown_file.write("\n".join(lines) + "\n")

    print()
    print("\n".join(lines))


if __name__ == "__main__":
    main()
