"""Candidate models for the bake-off (compare_models.py).

A candidate is described by a short text "spec":
    "plain:<regressor>"                 one regressor on all columns, target = log(rate)
    "two_stage:<regressor>:<trend>"     a trend model for the daily market/time part,
                                        then a regressor for the load part

Regressors (predict log price from load details):
    ridge, sgd, tree, rf, extra, hgb, xgb, lgbm, catboost, mlp
Trend models (predict the daily market/time part of log price):
    ols (the current linear model), prophet, sarimax, ets

Everything here expects data that went through src/data_prep.prepare_data().
"""

import logging
import os

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge, SGDRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor

from src.data_prep import LOAD_FEATURES, PLAIN_FEATURES
from src.model import LGBM_SETTINGS, build_daily_residuals

N_JOBS = min(8, os.cpu_count() or 4)

REGRESSOR_NAMES = ["ridge", "sgd", "tree", "rf", "extra", "hgb", "xgb", "lgbm", "catboost", "mlp"]
TREND_NAMES = ["ols", "prophet", "sarimax", "ets"]

# Models that need numbers on one scale and one-hot columns (not trees).
NEEDS_EXPANSION = ["ridge", "sgd", "mlp"]


# ---------------------------------------------------------------------------
# Regressors
# ---------------------------------------------------------------------------

def make_estimator(name):
    """Create one untrained scikit-learn style regressor."""
    if name == "ridge":
        return Ridge(alpha=1.0)
    if name == "sgd":
        # linear regression trained by stochastic gradient descent
        return SGDRegressor(loss="squared_error", penalty="l2", alpha=0.0001,
                            max_iter=2000, tol=1e-6, random_state=42)
    if name == "tree":
        return DecisionTreeRegressor(max_depth=14, min_samples_leaf=15, random_state=42)
    if name == "rf":
        return RandomForestRegressor(n_estimators=150, min_samples_leaf=5, max_features=0.7,
                                     n_jobs=N_JOBS, random_state=42)
    if name == "extra":
        return ExtraTreesRegressor(n_estimators=200, min_samples_leaf=3, max_features=1.0,
                                   n_jobs=N_JOBS, random_state=42)
    if name == "hgb":
        return HistGradientBoostingRegressor(max_iter=400, learning_rate=0.05, random_state=42)
    if name == "xgb":
        return xgb.XGBRegressor(n_estimators=400, learning_rate=0.05, max_depth=6, subsample=0.8,
                                colsample_bytree=0.8, n_jobs=N_JOBS, random_state=42)
    if name == "lgbm":
        return lgb.LGBMRegressor(**LGBM_SETTINGS)
    if name == "catboost":
        return CatBoostRegressor(iterations=500, depth=6, learning_rate=0.06, random_seed=42,
                                 verbose=0, thread_count=N_JOBS, allow_writing_files=False)
    if name == "mlp":
        return MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=200,
                            random_state=42)
    raise ValueError("Unknown regressor: " + name)


def expand_for_linear(frame, feature_names):
    """Build the number table that linear models and the neural net can use.

    - numeric columns are kept as they are
    - log_distance squared is added (price is curved in distance)
    - equipment becomes three 0/1 columns, plus each one times log_distance
      (each equipment type gets its own price-per-mile slope)
    - day of week becomes seven 0/1 columns
    """
    columns = []
    for feature_name in feature_names:
        if feature_name != "equipment_code" and feature_name != "day_of_week":
            columns.append(frame[feature_name].to_numpy(dtype=float))

    log_distance = frame["log_distance"].to_numpy(dtype=float)
    columns.append(log_distance ** 2)

    equipment_codes = frame["equipment_code"].to_numpy()
    for code in range(3):
        is_this_equipment = (equipment_codes == code).astype(float)
        columns.append(is_this_equipment)
        columns.append(is_this_equipment * log_distance)

    days = frame["day_of_week"].to_numpy()
    for day in range(7):
        columns.append((days == day).astype(float))

    return np.column_stack(columns)


class FrameRegressor:
    """A regressor that takes a DataFrame and hides the preparation steps."""

    def __init__(self, name, feature_names):
        self.name = name
        self.feature_names = feature_names
        self.estimator = make_estimator(name)
        self.needs_expansion = name in NEEDS_EXPANSION
        self.scaler = None
        self.target_mean = 0.0

    def make_matrix(self, frame, fit_scaler):
        """Turn the DataFrame into the table this estimator wants."""
        if not self.needs_expansion:
            return frame[self.feature_names]
        matrix = expand_for_linear(frame, self.feature_names)
        if fit_scaler:
            self.scaler = StandardScaler().fit(matrix)
        return self.scaler.transform(matrix)

    def fit(self, frame, target, sample_weight=None):
        """Train on the rows of frame. target is log(price) or a remainder of it.

        sample_weight (optional) says how much each row counts, e.g. recent
        rows can count more than old rows.
        """
        target = np.asarray(target, dtype=float)
        matrix = self.make_matrix(frame, fit_scaler=True)
        if self.needs_expansion:
            # centre the target so gradient descent / the network start near the answer
            self.target_mean = float(np.mean(target))
        if sample_weight is None:
            self.estimator.fit(matrix, target - self.target_mean)
        else:
            self.estimator.fit(matrix, target - self.target_mean, sample_weight=sample_weight)
        return self

    def predict(self, frame):
        """Predict the target for every row of frame."""
        matrix = self.make_matrix(frame, fit_scaler=False)
        return self.estimator.predict(matrix) + self.target_mean


# ---------------------------------------------------------------------------
# Trend models. Each one is fitted on the daily table from
# build_daily_residuals() and gives back a log-price contribution per row.
# ---------------------------------------------------------------------------

def last_value_lookup(values_by_date):
    """Small helper: turn a pandas Series (index = dates) into a plain dict."""
    lookup = {}
    for date, value in values_by_date.items():
        lookup[pd.Timestamp(date)] = float(value)
    return lookup


class OlsTrend:
    """The current model: a * market_index + b * months, fitted by least squares."""

    def fit(self, daily):
        design = np.column_stack([
            np.ones(len(daily)),
            daily["market_index_day"].to_numpy(),
            daily["months_since_start"].to_numpy(),
        ])
        coefficients, _, _, _ = np.linalg.lstsq(design, daily["residual"].to_numpy(), rcond=None)
        self.market_effect = float(coefficients[1])
        self.monthly_trend = float(coefficients[2])
        return self

    def contribution(self, frame):
        market_part = self.market_effect * frame["market_index_day"].to_numpy()
        time_part = self.monthly_trend * frame["months_since_start"].to_numpy()
        return market_part + time_part


class ProphetTrend:
    """Facebook Prophet on the daily residual: trend + weekly cycle + market index."""

    def fit(self, daily):
        from prophet import Prophet
        logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
        logging.getLogger("prophet").setLevel(logging.ERROR)

        table = pd.DataFrame({
            "ds": daily.index,
            "y": daily["residual"].to_numpy(),
            "market_index_day": daily["market_index_day"].to_numpy(),
        })
        self.model = Prophet(weekly_seasonality=True, yearly_seasonality=False,
                             daily_seasonality=False, changepoint_prior_scale=0.05)
        self.model.add_regressor("market_index_day")
        self.model.fit(table)
        return self

    def contribution(self, frame):
        days = frame[["date", "market_index_day"]].drop_duplicates("date").sort_values("date")
        future = pd.DataFrame({"ds": days["date"].to_numpy(),
                               "market_index_day": days["market_index_day"].to_numpy()})
        forecast = self.model.predict(future)
        by_date = last_value_lookup(pd.Series(forecast["yhat"].to_numpy(), index=future["ds"]))
        values = []
        for date in frame["date"]:
            values.append(by_date[pd.Timestamp(date)])
        return np.array(values)


class SarimaxTrend:
    """Regression with ARMA errors (ARIMAX): residual ~ market index + months.

    The ARMA part of the errors dies out within a few days, so for new months
    only the regression part (constant + market index + months) is used.
    A few small orders are tried and the one with the lowest AIC is kept.
    """

    ORDERS = [(1, 0, 0), (2, 0, 0), (1, 0, 1)]

    def fit(self, daily):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        daily = daily.asfreq("D")
        endog = daily["residual"]
        exog = daily[["market_index_day", "months_since_start"]].interpolate(limit_direction="both")

        best_result = None
        for order in self.ORDERS:
            try:
                model = SARIMAX(endog, exog=exog, order=order, trend="c")
                result = model.fit(disp=False)
            except Exception:
                continue
            if best_result is None or result.aic < best_result.aic:
                best_result = result
        if best_result is None:
            raise RuntimeError("No SARIMAX order could be fitted")
        self.intercept = float(best_result.params["intercept"])
        self.market_effect = float(best_result.params["market_index_day"])
        self.monthly_trend = float(best_result.params["months_since_start"])
        return self

    def contribution(self, frame):
        market_part = self.market_effect * frame["market_index_day"].to_numpy()
        time_part = self.monthly_trend * frame["months_since_start"].to_numpy()
        return self.intercept + market_part + time_part


class EtsTrend:
    """Exponential smoothing (Holt-Winters): damped trend + weekly cycle.

    Exponential smoothing cannot take outside inputs, so the market index
    effect is removed first with a straight line, and the smoother handles
    what is left (the slow drift and the weekly pattern).
    """

    def fit(self, daily):
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        design = np.column_stack([np.ones(len(daily)), daily["market_index_day"].to_numpy()])
        coefficients, _, _, _ = np.linalg.lstsq(design, daily["residual"].to_numpy(), rcond=None)
        self.constant = float(coefficients[0])
        self.market_effect = float(coefficients[1])

        left_over = daily["residual"] - self.constant - self.market_effect * daily["market_index_day"]
        left_over = left_over.asfreq("D").interpolate(limit_direction="both")
        model = ExponentialSmoothing(left_over, trend="add", damped_trend=True, seasonal="add",
                                     seasonal_periods=7, initialization_method="estimated")
        self.result = model.fit()
        self.last_date = left_over.index[-1]
        self.fitted_by_date = last_value_lookup(self.result.fittedvalues)
        return self

    def contribution(self, frame):
        latest_date = frame["date"].max()
        steps_needed = max(1, int((latest_date - self.last_date).days))
        forecast = self.result.forecast(steps_needed)
        forecast_by_date = last_value_lookup(forecast)

        values = []
        for date, market_index in zip(frame["date"], frame["market_index_day"]):
            date = pd.Timestamp(date)
            if date in self.fitted_by_date:
                smooth_part = self.fitted_by_date[date]
            else:
                smooth_part = forecast_by_date[date]
            values.append(self.constant + self.market_effect * market_index + smooth_part)
        return np.array(values)


def make_trend(name):
    """Create one untrained trend model."""
    if name == "ols":
        return OlsTrend()
    if name == "prophet":
        return ProphetTrend()
    if name == "sarimax":
        return SarimaxTrend()
    if name == "ets":
        return EtsTrend()
    raise ValueError("Unknown trend model: " + name)


# ---------------------------------------------------------------------------
# Fit / predict by spec
# ---------------------------------------------------------------------------

def fit_spec(spec, clean_train, sample_weight=None, trend_frame=None):
    """Fit the candidate described by spec on already-cleaned training rows.

    sample_weight: optional weight per training row for the load model.
    trend_frame:   optional rows for the trend model. By default the trend
                   model uses the same rows as the load model; a longer
                   history can be given instead (the "split windows" idea).
    """
    parts = spec.split(":")
    log_rate = np.log(clean_train["posted_rate"].to_numpy())

    if parts[0] == "plain":
        regressor = FrameRegressor(parts[1], PLAIN_FEATURES)
        regressor.fit(clean_train, log_rate, sample_weight)
        return {"kind": "plain", "regressor": regressor}

    if parts[0] == "two_stage":
        if trend_frame is None:
            trend_frame = clean_train
        trend = make_trend(parts[2])
        trend.fit(build_daily_residuals(trend_frame))
        remaining = log_rate - trend.contribution(clean_train)
        regressor = FrameRegressor(parts[1], LOAD_FEATURES)
        regressor.fit(clean_train, remaining, sample_weight)
        return {"kind": "two_stage", "regressor": regressor, "trend": trend}

    raise ValueError("Unknown spec: " + spec)


def predict_spec(model, frame):
    """Predict prices with a model made by fit_spec."""
    log_prediction = model["regressor"].predict(frame)
    if model["kind"] == "two_stage":
        log_prediction = log_prediction + model["trend"].contribution(frame)
    return np.exp(log_prediction)
