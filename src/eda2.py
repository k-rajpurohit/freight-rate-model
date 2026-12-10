"""Second exploratory pass: outliers, unseen cities, signals over time."""
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parent.parent / "data"
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def hav(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 3958.8 * 2 * np.arcsin(np.sqrt(a))


def section(t):
    print("\n" + "=" * 8, t, "=" * 8)


dev = pd.read_csv(DATA / "train_test.csv")
val = pd.read_csv(DATA / "validation.csv")
for df in (dev, val):
    df["date"] = pd.to_datetime(df["date"])
    df["hv"] = hav(df.pickup_lat, df.pickup_lon, df.delivery_lat, df.delivery_lon)
    df["circ"] = df["distance"] / df["hv"]
dev["rpm"] = dev["posted_rate"] / dev["distance"]

cols = ["load_id", "pickup", "delivery", "distance", "hv", "circ", "equipment", "weight", "date", "market_index", "quote_signal", "posted_rate", "rpm"]

section("high rate-per-mile rows (rpm > 4)")
hi = dev[dev.rpm > 4]
print(len(hi))
print(hi[cols].head(12))
print("rpm/median ratio:", (hi.rpm / dev.rpm.median()).describe())

section("low rate-per-mile rows (rpm < 1.2)")
lo = dev[dev.rpm < 1.2]
print(len(lo))
print(lo[cols].head(12))

section("distance vs straight line: circuity > 1.6")
bad = dev[dev.circ > 1.6]
print(len(bad))
print(bad[cols].head(12))
print("val circuity > 1.6:", (val.circ > 1.6).sum())
print("lane-level median distance check for a bad row:")
if len(bad):
    r = bad.iloc[0]
    same = dev[(dev.pickup == r.pickup) & (dev.delivery == r.delivery)]
    print(same["distance"].describe())

section("rpm of circuity>1.6 rows vs normal")
print(dev.groupby(dev.circ > 1.6)["rpm"].describe())
print("posted_rate / hv for bad rows:", (bad.posted_rate / bad.hv / 1.18).describe())

section("unseen cities in validation")
seen = set(dev.pickup) | set(dev.delivery)
for side in ["pickup", "delivery"]:
    u = val[~val[side].isin(seen)]
    print(side, len(u))
    print(u.groupby(side)[[f"{side}_lat", f"{side}_lon"]].first())

section("rows with lat < 28 in validation")
print(val[(val.pickup_lat < 28) | (val.delivery_lat < 28)][["load_id", "pickup", "pickup_lat", "pickup_lon", "delivery", "delivery_lat", "delivery_lon", "distance", "hv"]].head())

section("negative weights")
neg = dev[dev.weight < 0]
print(neg[["weight", "equipment"]].describe())
print("abs(neg) summary vs positive:", neg.weight.abs().describe()[["mean", "50%"]].to_dict(), dev[dev.weight > 0].weight.describe()[["mean", "50%"]].to_dict())
print("weight == 47500 count:", (dev.weight == 47500).sum(), "| val:", (val.weight == 47500).sum())

section("rpm by equipment, distance band")
dev["band"] = pd.cut(dev.distance, [0, 250, 500, 1000, 2000, 4000])
clean = dev[(dev.rpm < 4) & (dev.rpm > 1.2)]
print(clean.pivot_table(index="band", columns="equipment", values="rpm", aggfunc="median", observed=True))

section("weight effect (clean, Dry Van, 500-1000mi)")
s = clean[(clean.equipment == "Dry Van") & (clean.band.astype(str) == "(500, 1000]")]
print(s.groupby(pd.cut(s.weight, [-1, 15000, 25000, 35000, 45000, 50000]), observed=True)["rpm"].agg(["median", "size"]))

section("day of week effect (clean)")
print(clean.groupby(clean.date.dt.dayofweek)["rpm"].agg(["median", "mean", "size"]))

section("daily: mean rpm vs mean market_index / quote_signal")
d = clean.groupby("date").agg(rpm=("rpm", "mean"), mi=("market_index", "mean"), qs=("quote_signal", "mean"), n=("rpm", "size"))
print("corr day-level rpm~mi:", d.rpm.corr(d.mi), "| rpm~qs:", d.rpm.corr(d.qs))
for lag in [1, 3, 7, 14, 30]:
    print(f"corr rpm(t) ~ mi(t-{lag}):", round(d.rpm.corr(d.mi.shift(lag)), 3), f"| mi(t+{lag}):", round(d.rpm.corr(d.mi.shift(-lag)), 3))

section("load-level: residual rpm vs market_index / quote_signal")
# remove equipment x band median then correlate
med = clean.groupby(["equipment", "band"], observed=True)["rpm"].transform("median")
res = clean.rpm / med
print("corr(res, mi):", res.corr(clean.market_index), "| corr(res, qs):", res.corr(clean.quote_signal))
print("corr(res, weight):", res.corr(clean.weight))

section("quote_signal vs things")
print("corr(qs, distance):", dev.quote_signal.corr(dev.distance), "| qs by equipment:\n", dev.groupby("equipment").quote_signal.mean())

section("weekly rpm trend (clean)")
w = clean.set_index("date").resample("W")["rpm"].median()
print(w.round(3).to_string())

section("validation market_index by week")
print(val.set_index("date").resample("W")["market_index"].mean().round(3).to_string())
print("dev market_index by week tail:")
print(dev.set_index("date").resample("W")["market_index"].mean().round(3).tail(8).to_string())

section("market_index missing pattern")
print(dev.groupby(dev.market_index.isna())["rpm"].median())
