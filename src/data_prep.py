"""Cleaning and feature building, shared by train, validation and December rows.

Every dataset goes through prepare_data() so the model always sees the same
columns, whichever file the loads came from.
"""

import numpy as np
import pandas as pd


# Spotter's data files (see the README for where to put them).
TRAIN_PATH = "data/train_test.csv"
VALIDATION_PATH = "data/validation.csv"
TEMPLATE_PATH = "data/validation_predictions_template.csv"
DECEMBER_PATH = "data/december_chart_inputs.csv"

# Day 0 of the timeline. All "months since start" numbers count from here.
START_DATE = pd.Timestamp("2025-01-01")
DAYS_PER_MONTH = 30.44

EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}

# Features that describe the load itself (used by every LightGBM model).
LOAD_FEATURES = [
    "log_distance",
    "equipment_code",
    "weight",
    "quote_signal",
    "day_of_week",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
]

# The plain LightGBM also gets the market and time columns directly.
PLAIN_FEATURES = LOAD_FEATURES + ["market_index_day", "months_since_start"]


def load_csv(path):
    """Read a CSV file and turn the date column into real dates."""
    frame = pd.read_csv(path)
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def get_weight_medians(labelled_frame):
    """Median weight per equipment type, after fixing the sign errors.

    Used to fill the missing weights. It is a constant that changes only in
    the third digit from month to month, so one value per equipment is fine.
    """
    medians = {}
    equipment_types = list(EQUIPMENT_CODES.keys())
    for equipment in equipment_types:
        rows = labelled_frame[labelled_frame["equipment"] == equipment]
        medians[equipment] = float(rows["weight"].abs().median())
    return medians


def fix_weights(frame, weight_medians):
    """Fix negative weights (sign errors) and fill missing weights.

    Negative weight -> take the absolute value.
    Missing weight  -> median weight of that equipment type.
    Weights stuck at the 47,500 cap are real loads and are kept as they are.
    """
    frame = frame.copy()
    frame["weight"] = frame["weight"].abs()
    for equipment, median_weight in weight_medians.items():
        is_this_equipment = frame["equipment"] == equipment
        is_missing = frame["weight"].isna()
        frame.loc[is_this_equipment & is_missing, "weight"] = median_weight
    return frame


def fill_market_index(frame):
    """Add market_index_day: ONE market number per date.

    market_index is a market-wide number per day. The differences between
    loads on the same day are noise (checked: they do not explain price), so
    every load gets that day's median. This also fills the missing values.
    A date with no value at all is filled by interpolating between its
    neighbouring dates.
    """
    frame = frame.copy()
    daily_median = frame.groupby("date")["market_index"].median()
    every_date = pd.date_range(frame["date"].min(), frame["date"].max(), freq="D")
    daily_median = daily_median.reindex(every_date)
    daily_median = daily_median.interpolate(limit_direction="both")
    frame["market_index_day"] = frame["date"].map(daily_median)
    return frame


def add_features(frame):
    """Add the model columns: log distance, equipment code, calendar columns."""
    frame = frame.copy()
    frame["log_distance"] = np.log(frame["distance"])
    frame["equipment_code"] = frame["equipment"].map(EQUIPMENT_CODES)
    frame["day_of_week"] = frame["date"].dt.dayofweek
    frame["month_number"] = frame["date"].dt.month
    days_since_start = (frame["date"] - START_DATE).dt.days
    frame["months_since_start"] = days_since_start / DAYS_PER_MONTH
    return frame


def prepare_data(frame, weight_medians):
    """Run the whole cleaning + feature pipeline on one dataset."""
    frame = fix_weights(frame, weight_medians)
    frame = fill_market_index(frame)
    frame = add_features(frame)
    return frame


def build_city_lookup(frame):
    """Map city name -> (latitude, longitude), using pickup and delivery columns.

    The coordinates are consistent per city, but they are not real geography,
    so they are only used as location codes. Raises an error if one city has
    two different coordinates.
    """
    lookup = {}
    place_columns = [("pickup", "pickup_lat", "pickup_lon"), ("delivery", "delivery_lat", "delivery_lon")]
    for city_column, lat_column, lon_column in place_columns:
        for row in frame[[city_column, lat_column, lon_column]].drop_duplicates().itertuples(index=False):
            city = row[0]
            position = (float(row[1]), float(row[2]))
            if city in lookup and lookup[city] != position:
                raise ValueError("City " + city + " has two different coordinates")
            lookup[city] = position
    return lookup


def build_december_frame(december_raw, validation_prepared, labelled_prepared, city_lookup):
    """Turn the 31 December chart rows into model-ready rows.

    The chart file has no market_index, quote_signal or coordinates, so:
      market_index_day -> that date's median market index from validation.csv
      quote_signal     -> the median quote_signal of the labelled data
      coordinates      -> looked up from the city names
    """
    frame = december_raw.copy()
    frame["date"] = pd.to_datetime(frame["date"])

    market_by_date = validation_prepared.groupby("date")["market_index_day"].first()
    frame["market_index_day"] = frame["date"].map(market_by_date)
    if frame["market_index_day"].isna().any():
        raise ValueError("Some December dates have no market_index in validation.csv")

    frame["quote_signal"] = float(labelled_prepared["quote_signal"].median())

    pickup_lats = []
    pickup_lons = []
    delivery_lats = []
    delivery_lons = []
    for row in frame.itertuples(index=False):
        pickup_position = city_lookup[row.pickup]
        delivery_position = city_lookup[row.delivery]
        pickup_lats.append(pickup_position[0])
        pickup_lons.append(pickup_position[1])
        delivery_lats.append(delivery_position[0])
        delivery_lons.append(delivery_position[1])
    frame["pickup_lat"] = pickup_lats
    frame["pickup_lon"] = pickup_lons
    frame["delivery_lat"] = delivery_lats
    frame["delivery_lon"] = delivery_lons

    frame = add_features(frame)
    return frame
