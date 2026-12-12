"""Train the final model on all Jan-Oct data and write both prediction files.

Run (needs the data files in data/):
    python predict.py

The final model (defined in src/final_model.py) is the plain average of four models,
all trained on every month from January to October (same cleaned rows for each):
  - three "two-stage" models: a SARIMAX trend model for the daily market/time part,
    plus a boosted-tree model for the load itself
    (lgbm, catboost, xgb, each with the SARIMAX trend). They were the best
    setups of compare_models.py (reports/model_comparison.json); SARIMAX for all three
    passed the rule in reports/all_sarimax_check.md, and
  - a plain random forest with no trend stage, added as a hedge: it stays good
    when the training history is too short to estimate the trend
    (reports/hedge_test.md; the decision rule was set before the test).

Outputs:
    validation_predictions.csv          12,000 rows: load_id,predicted_rate
    data/december_chart_inputs.csv      the 31 December rows with predicted_rate filled
"""

import os
import warnings

import numpy as np
import pandas as pd

from src.data_prep import (
    DECEMBER_PATH,
    PLAIN_FEATURES,
    TEMPLATE_PATH,
    TRAIN_PATH,
    VALIDATION_PATH,
    build_city_lookup,
    build_december_frame,
    get_weight_medians,
    load_csv,
    prepare_data,
)
from src.final_model import predict_with_blend

warnings.filterwarnings("ignore")

OUTPUT_PATH = "validation_predictions.csv"


def check_data_files_exist():
    """Stop with a clear message if Spotter's data files are not in data/ (they are not in the repo)."""
    missing_files = []
    for path in [TRAIN_PATH, VALIDATION_PATH, TEMPLATE_PATH, DECEMBER_PATH]:
        if not os.path.exists(path):
            missing_files.append(path)
    if missing_files:
        raise SystemExit("Missing data file(s): " + ", ".join(missing_files) +
                         "\nPut Spotter's CSV files in data/ with these names (see the README, 'Run it').")


def main():
    check_data_files_exist()
    # 1. data
    train_raw = load_csv(TRAIN_PATH)
    weight_medians = get_weight_medians(train_raw)
    labelled = prepare_data(train_raw, weight_medians)
    validation_raw = load_csv(VALIDATION_PATH)
    validation = prepare_data(validation_raw, weight_medians)

    city_lookup = build_city_lookup(pd.concat([train_raw, validation_raw]))
    december_raw = pd.read_csv(DECEMBER_PATH)
    december = build_december_frame(december_raw, validation, labelled, city_lookup)

    # 2. one combined table so both sets are predicted by the same fitted models
    needed_columns = PLAIN_FEATURES + ["equipment", "distance"]
    combined = pd.concat([validation[needed_columns], december[needed_columns]], ignore_index=True)
    if combined.isna().any().any():
        raise ValueError("There are missing values in the prediction features")
    print("Training the final blend:")
    predictions = predict_with_blend(labelled, combined)
    if not (predictions > 0).all():
        raise ValueError("Some predictions are not positive")

    validation_count = len(validation)
    validation_predictions = np.round(predictions[:validation_count], 2)
    december_predictions = np.round(predictions[validation_count:], 2)

    # 3. validation_predictions.csv (same load_id order as the template)
    template = pd.read_csv(TEMPLATE_PATH)
    result = pd.DataFrame({
        "load_id": validation["load_id"].to_numpy(),
        "predicted_rate": validation_predictions,
    })
    result = template[["load_id"]].merge(result, on="load_id", how="left")
    if result["predicted_rate"].isna().any():
        raise ValueError("Some template load_ids have no prediction")
    result.to_csv(OUTPUT_PATH, index=False)
    print("Wrote", OUTPUT_PATH, "with", len(result), "rows")

    # 4. December chart inputs: keep the original 7 columns and order
    december_output = december_raw.copy()
    december_output["predicted_rate"] = december_predictions
    december_output.to_csv(DECEMBER_PATH, index=False)
    print("Wrote", DECEMBER_PATH)

    # 5. quick sanity numbers
    print("Validation predictions: min %.2f  median %.2f  max %.2f" % (
        result["predicted_rate"].min(), result["predicted_rate"].median(), result["predicted_rate"].max()))
    print("December predictions:   min %.2f  mean %.2f  max %.2f" % (
        december_predictions.min(), december_predictions.mean(), december_predictions.max()))
    lane_rows = labelled[(labelled["pickup"] == "Lexington") & (labelled["delivery"] == "Fort Wayne")]
    print("Historical median rate of this lane (Jan-Oct): %.2f" % lane_rows["posted_rate"].median())


if __name__ == "__main__":
    main()
