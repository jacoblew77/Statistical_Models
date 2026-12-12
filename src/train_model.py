import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


def add_features(df: pd.DataFrame, stations_meta: dict) -> pd.DataFrame:
    out = df.sort_values(["station_id", "hour_utc"]).copy()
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

    # Short temporal ramp/persistence predictors from NWP gusts (no target leakage)
    grp = out.groupby("station_id")["nwp_gust_10m"]
    out["nwp_gust_prev_1h"] = grp.shift(1).fillna(out["nwp_gust_10m"])
    out["nwp_gust_next_1h"] = grp.shift(-1).fillna(out["nwp_gust_10m"])
    out["nwp_gust_ramp_1h"] = out["nwp_gust_10m"] - out["nwp_gust_prev_1h"]

    return out


FEATURE_COLS = [
    "nwp_speed_10m",
    "nwp_gust_10m",
    "nwp_gust_prev_1h",
    "nwp_gust_next_1h",
    "nwp_gust_ramp_1h",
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


def _make_regressor() -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=250,
        learning_rate=0.04,
        num_leaves=23,
        min_child_samples=30,
        subsample_for_bin=20000,
        random_state=42,
        verbose=-1,
    )


def train_and_evaluate(merged_df: pd.DataFrame, stations: list[dict], model_dir: str = "models"):
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    meta = {s["id"]: s for s in stations}

    df = (
        add_features(merged_df, meta)
        .dropna(subset=["target_gust_mph", "nwp_gust_10m"])
        .sort_values("hour_utc")
        .reset_index(drop=True)
    )
    # Remove corrupted/impossible readings while preserving strong mountain gusts
    df = df[(df["target_gust_mph"] >= 0.0) & (df["target_gust_mph"] <= 160.0)].reset_index(drop=True)

    cols = [c for c in FEATURE_COLS if c in df.columns] + [
        c for c in ["wind_shear_80_10", "gust_factor_nwp"] if c in df.columns
    ]

    # Rolling time-series cross-validation across chronological folds
    cv_maes, cv_raw_maes = [], []
    if len(df) >= 120:
        n_splits = min(4, max(2, len(df) // 60))
        tscv = TimeSeriesSplit(n_splits=n_splits)
        for tr_idx, va_idx in tscv.split(df):
            cv_model = _make_regressor()
            cv_model.fit(df.iloc[tr_idx][cols], df.iloc[tr_idx]["target_gust_mph"])
            va_pred = np.clip(cv_model.predict(df.iloc[va_idx][cols]), 0.0, None)
            va_actual = df.iloc[va_idx]["target_gust_mph"].to_numpy()
            va_raw = df.iloc[va_idx]["nwp_gust_10m"].to_numpy()
            cv_maes.append(float(mean_absolute_error(va_actual, va_pred)))
            cv_raw_maes.append(float(mean_absolute_error(va_actual, va_raw)))

    # Final chronological 80/20 split for holdout reporting
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]

    model = _make_regressor()
    model.fit(train_df[cols], train_df["target_gust_mph"])

    preds = np.clip(model.predict(test_df[cols]), 0.0, None)
    raw_nwp = test_df["nwp_gust_10m"].to_numpy()
    actual = test_df["target_gust_mph"].to_numpy()

    metrics = {
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "raw_nwp_mae_mph": round(float(mean_absolute_error(actual, raw_nwp)), 2),
        "mos_mae_mph": round(float(mean_absolute_error(actual, preds)), 2),
        "raw_nwp_rmse_mph": round(float(root_mean_squared_error(actual, raw_nwp)), 2),
        "mos_rmse_mph": round(float(root_mean_squared_error(actual, preds)), 2),
        "cv_mos_mae_mph": round(float(np.mean(cv_maes)), 2) if cv_maes else None,
        "cv_raw_mae_mph": round(float(np.mean(cv_raw_maes)), 2) if cv_raw_maes else None,
        "cv_folds": len(cv_maes),
        "features": cols,
    }

    joblib.dump(model, Path(model_dir) / "gust_mos_lgbm.joblib")
    (Path(model_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print("Evaluation metrics:", json.dumps(metrics, indent=2))
    return model, metrics
