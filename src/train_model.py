import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error


def add_features(df: pd.DataFrame, stations_meta: dict) -> pd.DataFrame:
    out = df.copy()
    out["elev_m"] = out["station_id"].map(lambda s: stations_meta[s]["elevation_m"])
    out["lat"] = out["station_id"].map(lambda s: stations_meta[s]["lat"])
    out["lon"] = out["station_id"].map(lambda s: stations_meta[s]["lon"])

    rad = np.deg2rad(out["nwp_dir_10m"].fillna(0))
    out["dir_sin"] = np.sin(rad)
    out["dir_cos"] = np.cos(rad)
    out["hour_of_day"] = out["hour_utc"].dt.hour
    out["month"] = out["hour_utc"].dt.month

    if "nwp_speed_80m" in out.columns and "nwp_speed_10m" in out.columns:
        out["wind_shear_80_10"] = out["nwp_speed_80m"] - out["nwp_speed_10m"]
    if "nwp_gust_10m" in out.columns and "nwp_speed_10m" in out.columns:
        out["gust_factor_nwp"] = out["nwp_gust_10m"] / (out["nwp_speed_10m"] + 1.0)

    return out


FEATURE_COLS = [
    "nwp_speed_10m",
    "nwp_gust_10m",
    "dir_sin",
    "dir_cos",
    "nwp_temp_2m",
    "nwp_mslp",
    "elev_m",
    "lat",
    "lon",
    "hour_of_day",
    "month",
]


def train_and_evaluate(merged_df: pd.DataFrame, stations: list[dict], model_dir: str = "models"):
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    meta = {s["id"]: s for s in stations}

    df = add_features(merged_df, meta).dropna(subset=["target_gust_mph", "nwp_gust_10m"]).sort_values("hour_utc")
    cols = [c for c in FEATURE_COLS if c in df.columns] + [
        c for c in ["wind_shear_80_10", "gust_factor_nwp"] if c in df.columns
    ]

    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    model = LGBMRegressor(
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=23,
        subsample_for_bin=20000,
        random_state=42,
        verbose=-1,
    )
    model.fit(train_df[cols], train_df["target_gust_mph"])

    preds = np.clip(model.predict(test_df[cols]), 0.0, None)
    raw_nwp = test_df["nwp_gust_10m"].to_numpy()
    actual = test_df["target_gust_mph"].to_numpy()

    metrics = {
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "raw_nwp_mae_mph": round(float(mean_absolute_error(actual, raw_nwp)), 2),
        "mos_mae_mph": round(float(mean_absolute_error(actual, preds)), 2),
        "raw_nwp_rmse_mph": round(float(root_mean_squared_error(actual, raw_nwp)), 2),
        "mos_rmse_mph": round(float(root_mean_squared_error(actual, preds)), 2),
        "features": cols,
    }

    joblib.dump(model, Path(model_dir) / "gust_mos_lgbm.joblib")
    (Path(model_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Evaluation metrics:", json.dumps(metrics, indent=2))
    return model, metrics
