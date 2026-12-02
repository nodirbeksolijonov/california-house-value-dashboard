"""Shared by the notebook (Part 9) and app.py, so training and serving compute features the same way."""
import math

import numpy as np

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]

# Big job and coastal centres: the expensive blocks on the Part 1 map cluster around them
CITIES = {"SF": (37.77, -122.42), "LA": (34.05, -118.24), "SD": (32.72, -117.16), "SJ": (37.34, -121.89)}

# n_estimators * max_depth = 1300 * 6 = 7800 <= 8000
CHALLENGE_PARAMS = dict(n_estimators=1300, learning_rate=0.05, max_depth=6, min_child_weight=3,
                        subsample=0.8, colsample_bytree=0.8, random_state=42)


def _distance(df, lat, lon):
    """Approximate distance in degrees. Longitude is scaled by cos(latitude) so both axes use the same unit."""
    return np.sqrt((df["Latitude"] - lat) ** 2 + ((df["Longitude"] - lon) * math.cos(math.radians(lat))) ** 2)


def add_features(df):
    """Five new columns, each computed from the same row only, so it works on a single app request."""
    out = df.copy()
    out["RoomsPerPerson"] = df["AveRooms"] / df["AveOccup"]
    out["DistSF"] = _distance(df, *CITIES["SF"])
    out["DistLA"] = _distance(df, *CITIES["LA"])
    out["DistNearestCity"] = np.minimum.reduce([_distance(df, lat, lon) for lat, lon in CITIES.values()])
    out["LatPlusLon"] = df["Latitude"] + df["Longitude"]  # a 45-degree rotated axis: roughly coast vs inland
    return out


def validate_input(record):
    """Return a list of (feature, code) problems; an empty list means the record is fine."""
    problems, valid = {}, {}
    for name in FEATURES:
        if name not in record or record[name] is None:
            continue
        value = record[name]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, float, np.integer, np.floating)):
            problems[name] = "type"
            continue
        value = float(value)
        if math.isnan(value):
            continue
        if (math.isinf(value)
                or (name != "Longitude" and value < 0)
                or (name == "Latitude" and not 32 <= value <= 42)
                or (name == "Longitude" and not -125 <= value <= -114)):
            problems[name] = "range"
            continue
        valid[name] = value
    if "AveBedrms" in valid and "AveRooms" in valid and valid["AveBedrms"] > valid["AveRooms"]:
        problems["AveBedrms"] = "inconsistent"

    known = [(name, problems[name]) for name in FEATURES if name in problems]
    unknown = [(key, "unknown") for key in sorted((k for k in record if k not in FEATURES), key=str)]
    return known + unknown
