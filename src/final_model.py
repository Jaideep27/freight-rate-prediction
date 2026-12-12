"""The final model: an equal-weight average of four models trained on January to October.

Used by predict.py (the final predictions) and by the validation scripts, so that the
model that is validated is exactly the model that is submitted.

A member is (model spec, training window). A spec is "two_stage:<load model>:<trend model>"
or "plain:<model>" (see src/candidates.py).
"""

import numpy as np

from src.candidates import fit_spec, predict_spec
from src.model import clean_training_rows, select_window

LAST_TRAIN_MONTH = 10   # October: the last month with prices

FINAL_MEMBERS = [
    ("two_stage:lgbm:sarimax", "expanding"),
    ("two_stage:catboost:sarimax", "expanding"),
    ("two_stage:xgb:sarimax", "expanding"),
    ("plain:rf", "expanding"),
]


def predict_with_blend(labelled, target_frame):
    """Train every member on Jan-Oct, predict target_frame, and average the prices (equal weights)."""
    member_predictions = []
    for spec, window in FINAL_MEMBERS:
        train_frame = select_window(labelled, LAST_TRAIN_MONTH, window)
        clean_train = clean_training_rows(train_frame)
        model = fit_spec(spec, clean_train)
        predictions = predict_spec(model, target_frame)
        member_predictions.append(predictions)
        print("  trained", spec, "window", window, "on", len(clean_train), "rows", flush=True)
    return np.mean(member_predictions, axis=0)
