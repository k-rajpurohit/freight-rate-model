"""Quick exploratory pass over the development, validation and December files."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def haversine_miles(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def section(title):
    print("\n" + "=" * 8, title, "=" * 8)


dev = pd.read_csv(DATA / "train_test.csv")
val = pd.read_csv(DATA / "validation.csv")
dec = pd.read_csv(DATA / "december_chart_inputs.csv")

section("shapes and columns")
for name, df in [("dev", dev), ("val", val), ("dec", dec)]:
    print(name, df.shape, list(df.columns))

section("dtypes (dev)")
print(dev.dtypes)

section("missing values")
print("dev:\n", dev.isna().sum()[lambda s: s > 0])
print("val:\n", val.isna().sum()[lambda s: s > 0])

section("duplicates")
print("dev duplicate load_id:", dev["load_id"].duplicated().sum())
feat_cols = [c for c in dev.columns if c not in ("load_id", "posted_rate")]
print("dev duplicate feature rows:", dev.duplicated(subset=feat_cols).sum())
print("dev fully duplicate rows (excl id):", dev.drop(columns="load_id").duplicated().sum())
print("val duplicate load_id:", val["load_id"].duplicated().sum())

section("dates")
for name, df in [("dev", dev), ("val", val)]:
    d = pd.to_datetime(df["date"], errors="coerce")
    print(name, "unparseable:", d.isna().sum(), "| min", d.min(), "| max", d.max())
    print(d.dt.to_period("M").value_counts().sort_index().to_string())

section("categoricals")
for col in ["equipment", "pickup", "delivery"]:
    print(col, "dev unique:", dev[col].nunique(), "| val unique:", val[col].nunique())
    print(dev[col].value_counts().head(25).to_string())
    print("  in val not dev:", sorted(set(val[col].dropna()) - set(dev[col].dropna()))[:20])

section("numeric summary (dev)")
print(dev.describe(percentiles=[0.001, 0.01, 0.05, 0.5, 0.95, 0.99, 0.999]).T)

section("numeric summary (val)")
print(val.describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]).T)

section("target checks")
r = dev["posted_rate"]
print("<=0:", (r <= 0).sum(), "| NaN:", r.isna().sum())
dev["rpm"] = dev["posted_rate"] / dev["distance"]
print("rate per mile:\n", dev["rpm"].describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]))
print("corr(quote_signal, rpm):", dev[["quote_signal", "rpm"]].corr().iloc[0, 1])
print("corr(quote_signal*distance, posted_rate):", np.corrcoef(dev["quote_signal"] * dev["distance"], dev["posted_rate"])[0, 1])
print("corr(market_index, rpm):", dev[["market_index", "rpm"]].corr().iloc[0, 1])

section("distance vs straight-line distance")
hv = haversine_miles(dev.pickup_lat, dev.pickup_lon, dev.delivery_lat, dev.delivery_lon)
ratio = dev["distance"] / hv
print(ratio.describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]))
print("distance <= 0:", (dev["distance"] <= 0).sum())

section("coordinate consistency per city")
for side in ["pickup", "delivery"]:
    g = dev.groupby(side)[[f"{side}_lat", f"{side}_lon"]].agg(["nunique", "std"])
    print(side, "cities with >1 coordinate pair (lat nunique>1):", (g[(f"{side}_lat", "nunique")] > 1).sum(), "of", len(g))
    print(g.sort_values((f"{side}_lat", "std"), ascending=False).head(5))

section("weight")
print(dev["weight"].describe(percentiles=[0.001, 0.01, 0.5, 0.99, 0.999]))
print("weight <= 0:", (dev["weight"] <= 0).sum(), "| > 50k:", (dev["weight"] > 50000).sum())

section("market_index / quote_signal over time")
dev["date_dt"] = pd.to_datetime(dev["date"], errors="coerce")
m = dev.groupby(dev["date_dt"].dt.to_period("M")).agg(
    n=("posted_rate", "size"), rate=("posted_rate", "mean"), rpm=("rpm", "median"),
    mi=("market_index", "mean"), qs=("quote_signal", "mean"))
print(m)

section("market_index per date (is it one value per day?)")
print(dev.groupby("date")["market_index"].nunique().describe())

section("lane Lexington -> Fort Wayne")
lane = dev[(dev.pickup == "Lexington") & (dev.delivery == "Fort Wayne")]
print(len(lane))
print(lane.sort_values("date").tail(10))

section("December inputs")
print(dec)
