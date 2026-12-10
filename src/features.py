"""Cleaning and feature engineering shared by validation, training and prediction."""
from __future__ import annotations

import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]
START_DATE = pd.Timestamp("2025-01-01")
DISTANCE_BANDS = [0, 250, 500, 1000, 2000, np.inf]

# Labels whose rate-per-mile is this many times above/below the typical rate for
# the same equipment and distance band are treated as corrupted (see report).
OUTLIER_HIGH = 1.8
OUTLIER_LOW = 0.55


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def daily_market_index(*frames: pd.DataFrame) -> pd.Series:
    """Mean market_index per calendar date across every load we have features for.

    market_index is a load-level input, not a label, so pooling it across the
    development and validation files is allowed. The daily mean is a much less
    noisy view of market conditions than any single load's value.
    """
    pooled = pd.concat([f[["date", "market_index"]] for f in frames], ignore_index=True)
    pooled["date"] = pd.to_datetime(pooled["date"])
    daily = pooled.groupby("date")["market_index"].mean().asfreq("D")
    return daily.interpolate(limit_direction="both")


def city_coordinates(*frames: pd.DataFrame) -> pd.DataFrame:
    """City -> (lat, lon) lookup built from the pickup and delivery columns."""
    parts = []
    for f in frames:
        for side in ("pickup", "delivery"):
            if f"{side}_lat" in f:
                parts.append(f[[side, f"{side}_lat", f"{side}_lon"]].set_axis(["city", "lat", "lon"], axis=1))
    return pd.concat(parts).groupby("city")[["lat", "lon"]].median()


def clean(frame: pd.DataFrame, coords: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fix data-quality issues that affect inputs (applied to train and predict data)."""
    df = frame.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Negative weights mirror the positive distribution exactly: a sign error.
    df["weight"] = df["weight"].abs()
    df["weight_missing"] = df["weight"].isna().astype(int)
    # The December chart file has no coordinates; look them up by city name.
    if coords is not None:
        for side in ("pickup", "delivery"):
            if f"{side}_lat" not in df:
                df[f"{side}_lat"] = df[side].map(coords["lat"])
                df[f"{side}_lon"] = df[side].map(coords["lon"])
    if "market_index" not in df:
        df["market_index"] = np.nan
    return df


def build_features(df: pd.DataFrame, daily_mi: pd.Series) -> pd.DataFrame:
    """Model inputs. City names are deliberately not used: 8 validation cities never
    appear in the development data, so location is described by coordinates instead."""
    X = pd.DataFrame(index=df.index)
    X["log_distance"] = np.log(df["distance"])
    X["straight_line"] = haversine_miles(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    X["circuity"] = df["distance"] / X["straight_line"].clip(lower=1)
    X["pickup_lat"], X["pickup_lon"] = df["pickup_lat"], df["pickup_lon"]
    X["delivery_lat"], X["delivery_lon"] = df["delivery_lat"], df["delivery_lon"]
    X["delta_lat"] = df["delivery_lat"] - df["pickup_lat"]
    X["delta_lon"] = df["delivery_lon"] - df["pickup_lon"]
    X["equipment"] = pd.Categorical(df["equipment"], categories=EQUIPMENT).codes
    X["weight"] = df["weight"]
    X["weight_missing"] = df["weight_missing"]
    day_mi = df["date"].map(daily_mi)
    X["market_index_day"] = day_mi
    X["market_index_7d"] = df["date"].map(daily_mi.rolling(7, min_periods=1).mean())
    # Fill a load's missing market_index with that day's market mean.
    X["market_index"] = df["market_index"].fillna(day_mi)
    X["day_of_week"] = df["date"].dt.dayofweek
    # Calendar position. Rates climb through each quarter and drop on the 1st of
    # the next one, so "days left in the quarter" carries over to Q4 even though
    # the development data has no November or December.
    quarter_end = df["date"].dt.to_period("Q").dt.end_time.dt.normalize()
    X["days_to_quarter_end"] = (quarter_end - df["date"]).dt.days
    # Elapsed time captures the slow upward drift in rates. Trees cannot
    # extrapolate it, so dates after the training window reuse the latest level.
    X["days_since_start"] = (df["date"] - START_DATE).dt.days
    return X


def outlier_mask(df: pd.DataFrame) -> pd.Series:
    """True for labels that look corrupted relative to similar loads."""
    rpm = df["posted_rate"] / df["distance"]
    band = pd.cut(df["distance"], DISTANCE_BANDS)
    typical = rpm.groupby([df["equipment"], band], observed=True).transform("median")
    ratio = rpm / typical
    return (ratio > OUTLIER_HIGH) | (ratio < OUTLIER_LOW)
