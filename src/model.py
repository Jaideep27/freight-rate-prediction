"""The models: rate-per-mile baseline, plain LightGBM, and the two-stage model.

All models predict the price of a load. The LightGBM parts work on
log(rate), so an error of 1% counts the same for a $500 load and a $5000 load.

Every model is a plain dict, and there are two entry points:
    model = fit_model(name, train_frame, trend_frame)
    rates = predict_model(model, frame)
"""

import numpy as np
import lightgbm as lgb

from src.data_prep import LOAD_FEATURES, PLAIN_FEATURES, EQUIPMENT_CODES


# A training row is an "entry error" if its price is outside 0.5x - 2x of what
# the model predicts for it. Such rows are dropped and the model is refitted.
OUTLIER_LOW = 0.5
OUTLIER_HIGH = 2.0

LGBM_SETTINGS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": 42,
    "n_jobs": 4,
    "verbose": -1,
}

MODEL_NAMES = ["rate_per_mile", "plain_lgbm", "two_stage", "two_stage_split"]


# ---------------------------------------------------------------------------
# Baseline: median rate per mile
# ---------------------------------------------------------------------------

def fit_rate_per_mile(train_frame):
    """Median price per mile for each equipment type."""
    rate_per_mile = {}
    for equipment in EQUIPMENT_CODES:
        rows = train_frame[train_frame["equipment"] == equipment]
        miles_prices = rows["posted_rate"] / rows["distance"]
        rate_per_mile[equipment] = float(miles_prices.median())
    return {"kind": "rate_per_mile", "rate_per_mile": rate_per_mile}


def predict_rate_per_mile(model, frame):
    """Price = distance x median rate per mile of the equipment."""
    predictions = []
    for row in frame.itertuples(index=False):
        price_per_mile = model["rate_per_mile"][row.equipment]
        predictions.append(price_per_mile * row.distance)
    return np.array(predictions)


# ---------------------------------------------------------------------------
# Plain LightGBM
# ---------------------------------------------------------------------------

def fit_lgbm_once(feature_frame, target_log_rate):
    """Fit one LightGBM regressor."""
    regressor = lgb.LGBMRegressor(**LGBM_SETTINGS)
    regressor.fit(feature_frame, target_log_rate)
    return regressor


def fit_plain_lgbm_once(train_frame):
    """Plain LightGBM: load features + market index + time, target = log(rate)."""
    target = np.log(train_frame["posted_rate"])
    regressor = fit_lgbm_once(train_frame[PLAIN_FEATURES], target)
    return {"kind": "plain_lgbm", "regressor": regressor}


def predict_plain_lgbm(model, frame):
    """Predict the price with the plain LightGBM."""
    log_rate = model["regressor"].predict(frame[PLAIN_FEATURES])
    return np.exp(log_rate)


# ---------------------------------------------------------------------------
# Two-stage model
#   stage 1 (linear): log(rate) moves with the market index and with time
#   stage 2 (LightGBM): everything about the load itself
# ---------------------------------------------------------------------------

def build_daily_residuals(trend_frame):
    """One row per day: the median log-price residual, market index and time.

    Steps:
      1. For each equipment, fit a straight line log(rate) ~ log(distance).
         The leftover (residual) is the part that is NOT explained by distance.
      2. Take the median residual of every day. One number per day.
    Rows far from the line (entry errors) are skipped when fitting the line.
    Every trend model (linear, Prophet, SARIMAX, ...) is fitted on this table.
    """
    log_rate = np.log(trend_frame["posted_rate"].to_numpy())
    log_distance = trend_frame["log_distance"].to_numpy()
    equipment = trend_frame["equipment"].to_numpy()

    residuals = np.zeros(len(trend_frame))
    for equipment_name in EQUIPMENT_CODES:
        is_this_equipment = equipment == equipment_name
        x_values = log_distance[is_this_equipment]
        y_values = log_rate[is_this_equipment]
        # two passes: fit, drop the entry errors, fit again
        use_row = np.ones(len(x_values), dtype=bool)
        for _ in range(2):
            design = np.column_stack([np.ones(use_row.sum()), x_values[use_row]])
            coefficients, _, _, _ = np.linalg.lstsq(design, y_values[use_row], rcond=None)
            fitted = coefficients[0] + coefficients[1] * x_values
            these_residuals = y_values - fitted
            use_row = np.abs(these_residuals) < np.log(OUTLIER_HIGH)
        residuals[is_this_equipment] = these_residuals

    work = trend_frame[["date", "market_index_day", "months_since_start"]].copy()
    work["residual"] = residuals
    daily = work.groupby("date").agg(
        residual=("residual", "median"),
        market_index_day=("market_index_day", "first"),
        months_since_start=("months_since_start", "first"),
    )
    return daily


def fit_trend(trend_frame):
    """Fit the linear stage: a * market_index + b * months_since_start.

    Fits  daily_residual = c + a * market_index + b * months  by least
    squares on the daily table. Only a and b are kept (c is learned by the
    LightGBM).
    """
    daily = build_daily_residuals(trend_frame)

    design = np.column_stack([
        np.ones(len(daily)),
        daily["market_index_day"].to_numpy(),
        daily["months_since_start"].to_numpy(),
    ])
    coefficients, _, _, _ = np.linalg.lstsq(design, daily["residual"].to_numpy(), rcond=None)
    market_effect = float(coefficients[1])
    monthly_trend = float(coefficients[2])
    return market_effect, monthly_trend


def trend_part(frame, market_effect, monthly_trend):
    """The stage-1 contribution to log(rate) for every row."""
    market_part = market_effect * frame["market_index_day"].to_numpy()
    time_part = monthly_trend * frame["months_since_start"].to_numpy()
    return market_part + time_part


def fit_two_stage_once(train_frame, trend_frame):
    """Fit stage 1 on trend_frame, then stage 2 on train_frame.

    trend_frame is usually the same rows as train_frame. The "split" variant
    gives stage 1 ALL the history and stage 2 only a recent window.
    """
    market_effect, monthly_trend = fit_trend(trend_frame)
    log_rate = np.log(train_frame["posted_rate"].to_numpy())
    remaining = log_rate - trend_part(train_frame, market_effect, monthly_trend)
    regressor = fit_lgbm_once(train_frame[LOAD_FEATURES], remaining)
    return {
        "kind": "two_stage",
        "regressor": regressor,
        "market_effect": market_effect,
        "monthly_trend": monthly_trend,
    }


def predict_two_stage(model, frame):
    """Predict the price: LightGBM load part + linear market/time part."""
    load_part = model["regressor"].predict(frame[LOAD_FEATURES])
    linear_part = trend_part(frame, model["market_effect"], model["monthly_trend"])
    return np.exp(load_part + linear_part)


# ---------------------------------------------------------------------------
# One entry point for all models
# ---------------------------------------------------------------------------

def predict_model(model, frame):
    """Predict prices with any model made by fit_model."""
    if model["kind"] == "rate_per_mile":
        return predict_rate_per_mile(model, frame)
    if model["kind"] == "plain_lgbm":
        return predict_plain_lgbm(model, frame)
    if model["kind"] == "two_stage":
        return predict_two_stage(model, frame)
    raise ValueError("Unknown model kind: " + model["kind"])


def keep_normal_rows(frame, model):
    """Boolean mask: True for rows whose price is within 0.5x - 2x of the prediction."""
    predicted = predict_model(model, frame)
    ratio = frame["posted_rate"].to_numpy() / predicted
    return (ratio >= OUTLIER_LOW) & (ratio <= OUTLIER_HIGH)


def clean_training_rows(train_frame):
    """Drop training rows whose price is 0.5x-2x off, judged by the two-stage model.

    Used by the bake-off candidates and the final blend, so every model is
    trained on the same cleaned rows.
    """
    reference_model = fit_two_stage_once(train_frame, train_frame)
    keep = keep_normal_rows(train_frame, reference_model)
    return train_frame[keep]


def fit_model(name, train_frame, trend_frame=None):
    """Fit one model by name, with the outlier clean-up step.

    name is one of MODEL_NAMES.
    trend_frame is only used by "two_stage_split" (the history for stage 1).
    The steps for the LightGBM models are:
        1. fit on all rows
        2. drop training rows whose price is 0.5x-2x off the prediction
        3. fit again on the remaining rows
    """
    if name == "rate_per_mile":
        return fit_rate_per_mile(train_frame)

    if name == "plain_lgbm":
        first_model = fit_plain_lgbm_once(train_frame)
        keep = keep_normal_rows(train_frame, first_model)
        return fit_plain_lgbm_once(train_frame[keep])

    if name == "two_stage":
        first_model = fit_two_stage_once(train_frame, train_frame)
        keep = keep_normal_rows(train_frame, first_model)
        clean_frame = train_frame[keep]
        return fit_two_stage_once(clean_frame, clean_frame)

    if name == "two_stage_split":
        if trend_frame is None:
            raise ValueError("two_stage_split needs a trend_frame")
        first_model = fit_two_stage_once(train_frame, trend_frame)
        keep_train = keep_normal_rows(train_frame, first_model)
        keep_trend = keep_normal_rows(trend_frame, first_model)
        return fit_two_stage_once(train_frame[keep_train], trend_frame[keep_trend])

    raise ValueError("Unknown model name: " + name)


# ---------------------------------------------------------------------------
# Training windows (months are numbered 1 = January ... 10 = October)
# ---------------------------------------------------------------------------

def select_window(labelled_frame, last_train_month, window):
    """Rows of the training window ending at last_train_month.

    window is a number of months (3, 4, 6) or the word "expanding", which
    means always start from January. A window that would start before
    January is cut at January.
    """
    if window == "expanding":
        first_month = 1
    else:
        first_month = max(1, last_train_month - window + 1)
    in_window = (labelled_frame["month_number"] >= first_month) & (
        labelled_frame["month_number"] <= last_train_month
    )
    return labelled_frame[in_window]


def fit_and_predict(name, window, labelled_frame, last_train_month, target_frame):
    """Train on one window of history, then predict target_frame.

    Returns the predicted prices as a numpy array.
    """
    train_frame = select_window(labelled_frame, last_train_month, window)
    history_frame = select_window(labelled_frame, last_train_month, "expanding")
    model = fit_model(name, train_frame, trend_frame=history_frame)
    return predict_model(model, target_frame)
