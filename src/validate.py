"""Time-based validation of candidate models on the development data.

The loads to predict (validation.csv) are all from Nov-Dec 2025, after every
development load (Jan-Oct 2025). A random split would let the model see the
future, so every check here trains on earlier months and scores later ones.
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import DISTANCE_BANDS, build_features, city_coordinates, clean, daily_market_index, outlier_mask  # noqa: E402

DATA = Path(__file__).resolve().parent.parent / "data"
SEED = 7

LGB_PARAMS = dict(
    n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=SEED, verbose=-1,
)


def metrics(y_true, y_pred):
    err = np.abs(y_true - y_pred)
    return dict(MAE=err.mean(), MAPE=100 * (err / y_true).mean(), MedAPE=100 * np.median(err / y_true))


def fit_predict(train, test, features, objective="l2", drop_outliers=True, extra=None):
    tr = train[~outlier_mask(train)] if drop_outliers else train
    Xtr, Xte = features.loc[tr.index], features.loc[test.index]
    if extra:
        Xtr = Xtr.join(tr[extra]); Xte = Xte.join(test[extra])
    y = np.log(tr["posted_rate"] / tr["distance"])
    model = lgb.LGBMRegressor(objective=objective, **LGB_PARAMS)
    model.fit(Xtr, y, categorical_feature=["equipment"])
    return np.exp(model.predict(Xte)) * test["distance"].to_numpy(), model


def baseline(train, test):
    tr = train[~outlier_mask(train)]
    key = lambda d: [d["equipment"], pd.cut(d["distance"], DISTANCE_BANDS)]
    med = (tr["posted_rate"] / tr["distance"]).groupby(key(tr), observed=True).median()
    idx = pd.MultiIndex.from_arrays(key(test))
    return med.reindex(idx).to_numpy() * test["distance"].to_numpy()


def main():
    raw = pd.read_csv(DATA / "train_test.csv")
    val_raw = pd.read_csv(DATA / "validation.csv")
    coords = city_coordinates(raw, val_raw)
    dev = clean(raw, coords)
    daily = daily_market_index(raw, val_raw)
    X = build_features(dev, daily)
    dev["month"] = dev["date"].dt.month
    dev["is_outlier"] = outlier_mask(dev)
    print(f"Labels flagged as corrupted: {dev.is_outlier.sum()} of {len(dev)} ({100 * dev.is_outlier.mean():.2f}%)")

    lane = ["log_distance", "straight_line", "circuity", "pickup_lat", "pickup_lon", "delivery_lat",
            "delivery_lon", "delta_lat", "delta_lon", "equipment", "weight", "weight_missing", "day_of_week"]
    time = ["days_since_start", "days_to_quarter_end"]
    mi_load = ["market_index"]
    mi_daily = ["market_index_day", "market_index_7d"]
    configs = {
        "baseline: median $/mile by equipment x distance band": None,
        "A lane only": dict(features=X[lane]),
        "B lane + market_index (load + daily)": dict(features=X[lane + mi_load + mi_daily]),
        "C lane + time": dict(features=X[lane + time]),
        "D lane + time + market_index  [chosen]": dict(features=X[lane + time + mi_load]),
        "E lane + time + market_index (load + daily)": dict(features=X[lane + time + mi_load + mi_daily]),
        "F = D + quote_signal": dict(features=X[lane + time + mi_load], extra=["quote_signal"]),
        "G = D, L1 (absolute) loss": dict(features=X[lane + time + mi_load], objective="l1"),
        "H = D, corrupted labels kept": dict(features=X[lane + time + mi_load], drop_outliers=False),
    }

    rows = []
    for month in [6, 7, 8, 9, 10]:  # expanding window: train on months before, test on this month
        train, test = dev[dev.month < month], dev[dev.month == month]
        test_clean = test[~test.is_outlier]
        for name, cfg in configs.items():
            pred = baseline(train, test) if cfg is None else fit_predict(train, test, **cfg)[0]
            m_all = metrics(test["posted_rate"].to_numpy(), pred)
            m_clean = metrics(test_clean["posted_rate"].to_numpy(), pred[~test.is_outlier.to_numpy()])
            rows.append(dict(month=month, model=name, MAE_all=m_all["MAE"], MAE_clean=m_clean["MAE"],
                             MAPE_clean=m_clean["MAPE"], MedAPE_clean=m_clean["MedAPE"]))
    res = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 20)
    print("\nMAPE % on clean labels, per test month (train on all earlier months):")
    print(res.pivot_table(index="model", columns="month", values="MAPE_clean").round(2).to_string())
    print("\nAverage over the 5 forward folds:")
    summary = res.groupby("model")[["MAE_all", "MAE_clean", "MAPE_clean", "MedAPE_clean"]].mean().round(2).sort_values("MAPE_clean")
    print(summary.to_string())
    out_dir = Path(__file__).resolve().parent.parent / "reports"
    out_dir.mkdir(exist_ok=True)
    summary.to_csv(out_dir / "validation_summary.csv")
    res.pivot_table(index="model", columns="month", values="MAPE_clean").round(2).to_csv(out_dir / "validation_by_month.csv")
    X = X[lane + time + mi_load]  # chosen feature set, used for the checks below

    # Unseen-city check: hold out 8 cities entirely (as validation.csv has 8 new cities).
    rng = np.random.default_rng(SEED)
    cities = np.array(sorted(set(dev.pickup) | set(dev.delivery)))
    out = []
    for rep in range(3):
        held = set(rng.choice(cities, 8, replace=False))
        touches = dev.pickup.isin(held) | dev.delivery.isin(held)
        train = dev[~touches & (dev.month <= 8)]
        test = dev[touches & (dev.month >= 9) & ~dev.is_outlier]
        pred, _ = fit_predict(train, test, X)
        out.append(metrics(test["posted_rate"].to_numpy(), pred)["MAPE"])
    seen_test = dev[~(dev.month <= 8) & ~dev.is_outlier]
    pred, model = fit_predict(dev[dev.month <= 8], seen_test, X)
    print(f"\nSep-Oct MAPE, all lanes: {metrics(seen_test.posted_rate.to_numpy(), pred)['MAPE']:.2f}%")
    print(f"Sep-Oct MAPE on loads touching 8 cities never seen in training (3 draws): {np.round(out, 2)}")

    imp = pd.Series(model.booster_.feature_importance("gain"), index=model.booster_.feature_name())
    print("\nFeature importance (gain share):")
    print((imp / imp.sum()).sort_values(ascending=False).round(3).to_string())


if __name__ == "__main__":
    main()
