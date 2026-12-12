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

    dir_deg = out["nwp_dir_10m"].fillna(0.0)
    rad = np.deg2rad(dir_deg)
    out["dir_sin"] = np.sin(rad)
    out["dir_cos"] = np.cos(rad)

    # Northeast flow component (wind blowing FROM ~45 deg NE, placing ASBTP downwind/leeward of peaks)
    ne_rad = np.deg2rad(dir_deg - 45.0)
    out["ne_flow_component"] = np.cos(ne_rad)
    out["ne_gust_exposure"] = np.maximum(0.0, out["ne_flow_component"]) * out["nwp_gust_10m"].fillna(0.0)

    out["hour_of_day"] = out["hour_utc"].dt.hour
    out["month"] = out["hour_utc"].dt.month

    # Surface/boundary-layer stability & pressure-gradient proxies from available NWP variables
    if "nwp_temp_2m" in out.columns:
        prev_t = out.groupby("station_id")["nwp_temp_2m"].shift(1).fillna(out["nwp_temp_2m"])
        out["temp_tendency_1h"] = out["nwp_temp_2m"] - prev_t
        out["elev_temp_stability_proxy"] = out["nwp_temp_2m"] * (out["elev_m"].fillna(0.0) / 1000.0)
    if "nwp_mslp" in out.columns:
        prev_p = out.groupby("station_id")["nwp_mslp"].shift(1).fillna(out["nwp_mslp"])
        out["mslp_tendency_1h"] = out["nwp_mslp"] - prev_p
        out["mslp_tendency_3h"] = out["nwp_mslp"] - out.groupby("station_id")["nwp_mslp"].shift(3).fillna(out["nwp_mslp"])

    if "nwp_speed_80m" in out.columns and "nwp_speed_10m" in out.columns:
        out["wind_shear_80_10"] = out["nwp_speed_80m"] - out["nwp_speed_10m"]
    if "nwp_gust_10m" in out.columns and "nwp_speed_10m" in out.columns:
        out["gust_factor_nwp"] = out["nwp_gust_10m"] / (out["nwp_speed_10m"] + 1.0)

    grp = out.groupby("station_id")["nwp_gust_10m"]
    out["nwp_gust_prev_1h"] = grp.shift(1).fillna(out["nwp_gust_10m"])
    out["nwp_gust_next_1h"] = grp.shift(-1).fillna(out["nwp_gust_10m"])
    out["nwp_gust_ramp_1h"] = out["nwp_gust_10m"] - out["nwp_gust_prev_1h"]

    return out


BASE_FEATURE_COLS = [
    "nwp_speed_10m",
    "nwp_gust_10m",
    "nwp_gust_prev_1h",
    "nwp_gust_next_1h",
    "nwp_gust_ramp_1h",
    "dir_sin",
    "dir_cos",
    "ne_flow_component",
    "ne_gust_exposure",
    "nwp_temp_2m",
    "temp_tendency_1h",
    "elev_temp_stability_proxy",
    "nwp_mslp",
    "mslp_tendency_1h",
    "mslp_tendency_3h",
    "elev_m",
    "lat",
    "lon",
    "hour_of_day",
    "month",
]

OPTIONAL_FEATURE_COLS = [
    "wind_shear_80_10",
    "gust_factor_nwp",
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


def _station_error_summary(sub_df: pd.DataFrame) -> dict:
    if sub_df.empty:
        return {
            "n_test": 0,
            "raw_nwp_mae_mph": None,
            "mos_mae_mph": None,
            "raw_nwp_rmse_mph": None,
            "mos_rmse_mph": None,
        }
    actual = sub_df["target_gust_mph"].to_numpy()
    raw = sub_df["nwp_gust_10m"].to_numpy()
    pred = sub_df["pred_gust_mph"].to_numpy()
    return {
        "n_test": int(len(sub_df)),
        "raw_nwp_mae_mph": round(float(mean_absolute_error(actual, raw)), 2),
        "mos_mae_mph": round(float(mean_absolute_error(actual, pred)), 2),
        "raw_nwp_rmse_mph": round(float(root_mean_squared_error(actual, raw)), 2),
        "mos_rmse_mph": round(float(root_mean_squared_error(actual, pred)), 2),
    }


def _print_pasteable_summary(metrics: dict) -> None:
    lines = [
        "=== GUST MOS EVALUATION SUMMARY ===",
        f"Rows: total={metrics['n_total']} train={metrics['n_train']} test={metrics['n_test']} features={len(metrics['features'])}",
        f"Holdout MAE : MOS={metrics['mos_mae_mph']} mph vs Raw={metrics['raw_nwp_mae_mph']} mph",
        f"Holdout RMSE: MOS={metrics['mos_rmse_mph']} mph vs Raw={metrics['raw_nwp_rmse_mph']} mph",
    ]
    if metrics.get("cv_mos_mae_mph") is not None:
        lines.append(
            f"Rolling CV  : MOS={metrics['cv_mos_mae_mph']} mph vs Raw={metrics['cv_raw_mae_mph']} mph ({metrics['cv_folds']} folds)"
        )
    for sid, sm in (metrics.get("by_station") or {}).items():
        lines.append(
            f"Station {sid:6s}: n_test={sm['n_test']} | MOS MAE={sm['mos_mae_mph']} mph vs Raw MAE={sm['raw_nwp_mae_mph']} mph"
        )
    lines.append("=== END SUMMARY ===")
    print("\n" + "\n".join(lines) + "\n")


def train_and_evaluate(merged_df: pd.DataFrame, stations: list[dict], model_dir: str = "models"):
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    meta = {s["id"]: s for s in stations}

    df = (
        add_features(merged_df, meta)
        .dropna(subset=["target_gust_mph", "nwp_gust_10m"])
        .sort_values("hour_utc")
        .reset_index(drop=True)
    )
    df = df[(df["target_gust_mph"] >= 0.0) & (df["target_gust_mph"] <= 160.0)].reset_index(drop=True)

    cols = [c for c in BASE_FEATURE_COLS if c in df.columns] + [
        c for c in OPTIONAL_FEATURE_COLS if c in df.columns
    ]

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

    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    model = _make_regressor()
    model.fit(train_df[cols], train_df["target_gust_mph"])

    test_df["pred_gust_mph"] = np.clip(model.predict(test_df[cols]), 0.0, None)
    preds = test_df["pred_gust_mph"].to_numpy()
    raw_nwp = test_df["nwp_gust_10m"].to_numpy()
    actual = test_df["target_gust_mph"].to_numpy()

    by_station = {
        st["id"]: _station_error_summary(test_df[test_df["station_id"] == st["id"]])
        for st in stations
    }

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
        "by_station": by_station,
        "features": cols,
    }

    joblib.dump(model, Path(model_dir) / "gust_mos_lgbm.joblib")
    (Path(model_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _print_pasteable_summary(metrics)
    return model, metrics
