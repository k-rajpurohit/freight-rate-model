"""Train the final model on all development data and write both prediction files.

Outputs:
  validation_predictions.csv          load_id,predicted_rate for the 12,000 loads
  data/december_chart_inputs.csv      the 31 fixed December rows, predicted_rate filled
  models/model.txt                    the trained LightGBM booster
"""
from __future__ import annotations

import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import build_features, city_coordinates, clean, daily_market_index, outlier_mask  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
SEED = 7

FEATURES = [
    "log_distance", "straight_line", "circuity", "pickup_lat", "pickup_lon", "delivery_lat",
    "delivery_lon", "delta_lat", "delta_lon", "equipment", "weight", "weight_missing",
    "day_of_week", "days_since_start", "days_to_quarter_end", "market_index",
]
PARAMS = dict(
    objective="l2", n_estimators=1500, learning_rate=0.03, num_leaves=31, min_child_samples=40,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, random_state=SEED, verbose=-1,
)


def main() -> None:
    dev_raw = pd.read_csv(DATA / "train_test.csv")
    val_raw = pd.read_csv(DATA / "validation.csv")
    dec_raw = pd.read_csv(DATA / "december_chart_inputs.csv")

    coords = city_coordinates(dev_raw, val_raw)
    daily = daily_market_index(dev_raw, val_raw)  # market_index is an input, known for Nov-Dec loads

    dev = clean(dev_raw, coords)
    keep = ~outlier_mask(dev)
    print(f"Training on {keep.sum():,} loads ({(~keep).sum()} corrupted labels removed)")
    train = dev[keep]
    X = build_features(train, daily)[FEATURES]
    y = np.log(train["posted_rate"] / train["distance"])  # log rate-per-mile

    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(X, y, categorical_feature=["equipment"])
    (ROOT / "models").mkdir(exist_ok=True)
    model.booster_.save_model(str(ROOT / "models" / "model.txt"))

    def predict(frame: pd.DataFrame) -> np.ndarray:
        cleaned = clean(frame, coords)
        feats = build_features(cleaned, daily)[FEATURES]
        if feats[[c for c in FEATURES if c != "weight"]].isna().any().any():
            raise ValueError("unexpected missing feature values")
        return np.round(np.exp(model.predict(feats)) * cleaned["distance"].to_numpy(), 2)

    template = pd.read_csv(DATA / "validation_predictions_template.csv")
    preds = pd.Series(predict(val_raw), index=val_raw["load_id"])
    template["predicted_rate"] = template["load_id"].map(preds)
    if template["predicted_rate"].isna().any():
        raise ValueError("template contains load_ids missing from validation.csv")
    template[["load_id", "predicted_rate"]].to_csv(ROOT / "validation_predictions.csv", index=False)
    print(f"Wrote validation_predictions.csv ({len(template):,} rows, "
          f"median ${template.predicted_rate.median():,.0f})")

    december = dec_raw.copy()
    december["predicted_rate"] = predict(dec_raw)
    december.to_csv(DATA / "december_chart_inputs.csv", index=False)
    print("Wrote data/december_chart_inputs.csv:")
    print(december[["date", "predicted_rate"]].to_string(index=False))


if __name__ == "__main__":
    main()
