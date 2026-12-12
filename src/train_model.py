import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


def _circular_diff_deg(a_deg: np.ndarray, b_deg: float) -> np.ndarray:
    """Smallest signed angular difference in degrees in [-180, 180]."""
    return ((a_deg - b_deg + 180.0) % 360.0) - 180.0


def add_features(df: pd.DataFrame, stations_meta: dict) -> pd.DataFrame:
    out = df.sort_values(["station_id", "hour_utc"]).copy()
    out["elev_m"] = out["station_id"].map(lambda s: float(stations_meta[s]["elevation_m"]))
    out["lat"] = out["station_id"].map(lambda s: float(stations_meta[s]["lat"]))
    out["lon"] = out["station_id"].map(lambda s: float(stations_meta[s]["lon"]))

    # Station code for per-station modeling (categorical int)
    station_ids_sorted = sorted(stations_meta.keys())
    sid_to_code = {sid: idx for idx, sid in enumerate(station_ids_sorted)}
    out["station_code"] = out["station_id"].map(sid_to_code).fillna(-1).astype(int)

    # High-elevation ridge/peak flag (e.g., Snowbowl / San Francisco Peaks ~3,522 m)
    out["is_high_ridge"] = (out["elev_m"] >= 2800.0).astype(float)
    out["elev_diff_from_flg_m"] = out["elev_m"] - 2137.0

    # --- Wind direction & directional terrain features ---
    dir_deg = out["nwp_dir_10m"].fillna(0.0).to_numpy(dtype=float)
    rad = np.deg2rad(dir_deg)
    out["dir_sin"] = np.sin(rad)
    out["dir_cos"] = np.cos(rad)

    # Wind coming FROM northeast (~45 deg) puts ASBTP downwind/leeward of the highest San Francisco Peaks ridges
    ne_diff_rad = np.deg2rad(_circular_diff_deg(dir_deg, 45.0))
    out["ne_flow_alignment"] = np.cos(ne_diff_rad)  # +1 = straight NE flow, -1 = straight SW flow
    out["ne_lee_mask"] = np.clip(out["ne_flow_alignment"], 0.0, 1.0)
    out["ne_lee_gust_potential"] = out["ne_lee_mask"] * out["nwp_gust_10m"].fillna(0.0)
    out["ne_lee_ridge_interaction"] = out["ne_lee_mask"] * out["is_high_ridge"] * out["nwp_speed_10m"].fillna(0.0)

    # Cross-ridge / canyon channeling components (NE-SW axis = 45 deg; NW-SE canyon/valley axis = 315 deg)
    out["cross_ne_sw_abs"] = np.abs(np.sin(ne_diff_rad))
    canyon_rad = np.deg2rad(_circular_diff_deg(dir_deg, 315.0))
    out["canyon_channel_cos"] = np.cos(canyon_rad)
    out["canyon_channel_gust"] = out["canyon_channel_cos"] * out["nwp_gust_10m"].fillna(0.0) * (1.0 - out["is_high_ridge"])

    # --- Inversion height & inversion strength proxies ---
    # Uses 2m temperature diurnal/hourly cooling vs warming, pressure/elevation lapse proxies,
    # and optional aloft/80m fields if present in the dataset.
    t2m = out["nwp_temp_2m"].fillna(0.0)
    out["hour_of_day"] = out["hour_utc"].dt.hour
    out["month"] = out["hour_utc"].dt.month

    # Nocturnal / stable boundary-layer indicator (stronger overnight cooling & shallow inversion tendency)
    is_nocturnal = ((out["hour_of_day"] >= 2) & (out["hour_of_day"] <= 13)).astype(float)
    out["nocturnal_flag"] = is_nocturnal

    t_lag1 = out.groupby("station_id")["nwp_temp_2m"].shift(1).fillna(t2m)
    t_lag3 = out.groupby("station_id")["nwp_temp_2m"].shift(3).fillna(t2m)
    out["temp_tendency_1h"] = t2m - t_lag1
    out["temp_tendency_3h"] = t2m - t_lag3

    # Rolling 12h temperature amplitude / cooling deficit as a proxy for surface inversion strength
    roll_max_12h = (
        out.groupby("station_id")["nwp_temp_2m"]
        .transform(lambda s: s.rolling(12, min_periods=1).max())
        .fillna(t2m)
    )
    cooling_from_peak_f = np.maximum(0.0, roll_max_12h - t2m)
    # Inversion strength proxy (deg F): combines cooling below recent peak + nocturnal/ridge stratification
    out["inversion_strength_proxy_f"] = (
        cooling_from_peak_f * (0.5 + 0.5 * is_nocturnal)
        + np.maximum(0.0, -out["temp_tendency_3h"]) * 0.4
    )

    # Inversion height proxy (meters AGL above station):
    # Shallow inversions (< ~250-400 m AGL) occur during strong surface cooling/calm-to-moderate low-level flow;
    # deeper/mixed boundary layers push effective mixing/inversion height higher toward summit/ridge levels.
    spd10 = out["nwp_speed_10m"].fillna(0.0)
    base_inv_m = 250.0 + 35.0 * spd10 + 45.0 * np.maximum(0.0, out["temp_tendency_3h"])
    if "nwp_speed_80m" in out.columns:
        spd80 = out["nwp_speed_80m"].fillna(spd10)
        out["wind_shear_80_10"] = spd80 - spd10
        base_inv_m = base_inv_m + 4.0 * np.maximum(0.0, out["wind_shear_80_10"])
    if "temp_700mb_f" in out.columns and "nwp_temp_2m" in out.columns:
        # Approximate lapse rate between station elevation and ~700 mb (~3000 m) when provided
        dz_km = np.maximum(0.25, (3000.0 - out["elev_m"]) / 1000.0)
        lapse_c_per_km = ((t2m - out["temp_700mb_f"].fillna(t2m)) * 5.0 / 9.0) / dz_km
        out["lapse_rate_c_km"] = lapse_c_per_km
        # Weaker/inverted lapse (< 4 C/km) lowers effective inversion/mixing height
        base_inv_m = base_inv_m + np.clip((lapse_c_per_km - 5.5) * 180.0, -600.0, 900.0)

    out["inversion_height_agl_m"] = np.clip(base_inv_m, 50.0, 2500.0)
    # Proximity of inversion top to a ~3,522 m high-peak summit / station elevation
    summit_ref_m = np.maximum(out["elev_m"], 3522.0)
    out["inv_to_summit_gap_m"] = (out["elev_m"] + out["inversion_height_agl_m"]) - summit_ref_m
    out["inv_near_peak_flag"] = (np.abs(out["inv_to_summit_gap_m"]) <= 350.0).astype(float)
    out["inv_strength_x_ne_lee"] = out["inversion_strength_proxy_f"] * out["ne_lee_mask"]
    out["inv_near_peak_x_ne_lee"] = out["inv_near_peak_flag"] * out["ne_lee_mask"] * out["is_high_ridge"]

    out["elev_temp_stability_proxy"] = t2m * (out["elev_m"] / 1000.0)

    if "nwp_mslp" in out.columns:
        mslp = out["nwp_mslp"].fillna(0.0)
        out["mslp_tendency_1h"] = mslp - out.groupby("station_id")["nwp_mslp"].shift(1).fillna(mslp)
        out["mslp_tendency_3h"] = mslp - out.groupby("station_id")["nwp_mslp"].shift(3).fillna(mslp)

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
    "ne_flow_alignment",
    "ne_lee_mask",
    "ne_lee_gust_potential",
    "ne_lee_ridge_interaction",
    "cross_ne_sw_abs",
    "canyon_channel_cos",
    "canyon_channel_gust",
    "nwp_temp_2m",
    "temp_tendency_1h",
    "temp_tendency_3h",
    "inversion_strength_proxy_f",
    "inversion_height_agl_m",
    "inv_to_summit_gap_m",
    "inv_near_peak_flag",
    "inv_strength_x_ne_lee",
    "inv_near_peak_x_ne_lee",
    "elev_temp_stability_proxy",
    "is_high_ridge",
    "elev_diff_from_flg_m",
    "nocturnal_flag",
    "nwp_mslp",
    "mslp_tendency_1h",
    "mslp_tendency_3h",
    "elev_m",
    "lat",
    "lon",
    "hour_of_day",
    "month",
    "station_code",
]

OPTIONAL_FEATURE_COLS = [
    "wind_shear_80_10",
    "gust_factor_nwp",
    "lapse_rate_c_km",
]


def _make_regressor(n_estimators: int = 250, num_leaves: int = 23, min_child_samples: int = 30) -> LGBMRegressor:
    return LGBMRegressor(
        objective="regression_l1",
        n_estimators=n_estimators,
        learning_rate=0.04,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        subsample_for_bin=20000,
        random_state=42,
        verbose=-1,
    )


def _compute_station_weights(df: pd.DataFrame) -> np.ndarray:
    """Give higher sample weight to high-relief/ridge stations and moderate weight to lower/valley stations."""
    elev_m = df["elev_m"].to_numpy(dtype=float)
    # Smoothly boosts weights above ~2,300 m (e.g., ASBTP at 3,522 m gets ~1.6x weight, KFLG at 2,137 m gets ~1.0x)
    ridge_boost = 1.0 + 0.6 * np.clip((elev_m - 2100.0) / 1400.0, 0.0, 1.0)
    return ridge_boost


def _predict_with_bundle(bundle: dict, df_part: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Predicts using station-aware routing (per-station blend when available, else weighted model)."""
    weighted_model = bundle["weighted_model"]
    pooled_model = bundle["pooled_model"]
    per_station_models = bundle.get("per_station_models", {})
    station_strategy = bundle.get("station_strategy", {})

    base_weighted = np.clip(weighted_model.predict(df_part[cols]), 0.0, None)
    base_pooled = np.clip(pooled_model.predict(df_part[cols]), 0.0, None)

    out_preds = np.empty(len(df_part), dtype=float)
    sids = df_part["station_id"].to_numpy()

    for idx, sid in enumerate(sids):
        strat = station_strategy.get(sid, "weighted")
        st_model = per_station_models.get(sid)
        if strat == "per_station_blend" and st_model is not None:
            st_pred = float(np.clip(st_model.predict(df_part.iloc[[idx]][cols])[0], 0.0, None))
            out_preds[idx] = 0.65 * st_pred + 0.35 * float(base_weighted[idx])
        elif strat == "pooled":
            out_preds[idx] = float(base_pooled[idx])
        else:
            out_preds[idx] = float(base_weighted[idx])

    return out_preds


def _station_error_summary(sub_df: pd.DataFrame) -> dict:
    if sub_df.empty:
        return {
            "n_test": 0,
            "raw_nwp_mae_mph": None,
            "mos_mae_mph": None,
            "weighted_mae_mph": None,
            "raw_nwp_rmse_mph": None,
            "mos_rmse_mph": None,
        }
    actual = sub_df["target_gust_mph"].to_numpy()
    raw = sub_df["nwp_gust_10m"].to_numpy()
    pred = sub_df["pred_gust_mph"].to_numpy()
    w_pred = sub_df["weighted_pred_mph"].to_numpy()
    return {
        "n_test": int(len(sub_df)),
        "raw_nwp_mae_mph": round(float(mean_absolute_error(actual, raw)), 2),
        "mos_mae_mph": round(float(mean_absolute_error(actual, pred)), 2),
        "weighted_mae_mph": round(float(mean_absolute_error(actual, w_pred)), 2),
        "raw_nwp_rmse_mph": round(float(root_mean_squared_error(actual, raw)), 2),
        "mos_rmse_mph": round(float(root_mean_squared_error(actual, pred)), 2),
    }


def _print_pasteable_summary(metrics: dict) -> None:
    lines = [
        "=== GUST MOS EVALUATION SUMMARY ===",
        f"Rows: total={metrics['n_total']} train={metrics['n_train']} test={metrics['n_test']} features={len(metrics['features'])}",
        f"Holdout MAE : MOS={metrics['mos_mae_mph']} mph (Weighted={metrics['weighted_holdout_mae_mph']} mph, Pooled={metrics['pooled_holdout_mae_mph']} mph) vs Raw={metrics['raw_nwp_mae_mph']} mph",
        f"Holdout RMSE: MOS={metrics['mos_rmse_mph']} mph vs Raw={metrics['raw_nwp_rmse_mph']} mph",
    ]
    if metrics.get("cv_mos_mae_mph") is not None:
        lines.append(
            f"Rolling CV  : MOS={metrics['cv_mos_mae_mph']} mph (Weighted={metrics['cv_weighted_mae_mph']} mph, Pooled={metrics['cv_pooled_mae_mph']} mph) vs Raw={metrics['cv_raw_mae_mph']} mph ({metrics['cv_folds']} folds)"
        )
    for sid, sm in (metrics.get("by_station") or {}).items():
        strat = metrics.get("station_strategy", {}).get(sid, "weighted")
        lines.append(
            f"Station {sid:6s}: n_test={sm['n_test']} strat={strat:18s} | MOS MAE={sm['mos_mae_mph']} mph (Weighted={sm['weighted_mae_mph']} mph) vs Raw MAE={sm['raw_nwp_mae_mph']} mph"
        )
    lines.append("=== END SUMMARY ===")
    print("\n" + "\n".join(lines) + "\n")


def _fit_bundle_on_split(train_df: pd.DataFrame, cols: list[str], stations: list[dict]) -> dict:
    pooled_model = _make_regressor(n_estimators=250, num_leaves=23, min_child_samples=30)
    pooled_model.fit(train_df[cols], train_df["target_gust_mph"])

    weights = _compute_station_weights(train_df)
    weighted_model = _make_regressor(n_estimators=250, num_leaves=23, min_child_samples=30)
    weighted_model.fit(train_df[cols], train_df["target_gust_mph"], sample_weight=weights)

    per_station_models = {}
    station_strategy = {}

    for st in stations:
        sid = st["id"]
        st_tr = train_df[train_df["station_id"] == sid]
        if len(st_tr) < 250:
            station_strategy[sid] = "weighted"
            continue

        st_m = _make_regressor(n_estimators=180, num_leaves=15, min_child_samples=25)
        st_m.fit(st_tr[cols], st_tr["target_gust_mph"])
        per_station_models[sid] = st_m

        # Compare weighted vs per-station blend on recent 25% of this station's training slice
        val_start = max(1, int(len(st_tr) * 0.75))
        st_val = st_tr.iloc[val_start:]
        if len(st_val) >= 30:
            y_v = st_val["target_gust_mph"].to_numpy()
            w_v = np.clip(weighted_model.predict(st_val[cols]), 0.0, None)
            p_v = np.clip(pooled_model.predict(st_val[cols]), 0.0, None)
            s_v = np.clip(st_m.predict(st_val[cols]), 0.0, None)
            b_v = 0.65 * s_v + 0.35 * w_v

            mae_w = float(mean_absolute_error(y_v, w_v))
            mae_p = float(mean_absolute_error(y_v, p_v))
            mae_b = float(mean_absolute_error(y_v, b_v))

            if mae_b + 0.10 < mae_w:
                station_strategy[sid] = "per_station_blend"
            elif mae_p + 0.10 < mae_w:
                station_strategy[sid] = "pooled"
            else:
                station_strategy[sid] = "weighted"
        else:
            station_strategy[sid] = "weighted"

    return {
        "cols": cols,
        "pooled_model": pooled_model,
        "weighted_model": weighted_model,
        "per_station_models": per_station_models,
        "station_strategy": station_strategy,
    }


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

    cv_maes, cv_weighted_maes, cv_pooled_maes, cv_raw_maes = [], [], [], []
    if len(df) >= 120:
        n_splits = min(4, max(2, len(df) // 60))
        tscv = TimeSeriesSplit(n_splits=n_splits)
        for tr_idx, va_idx in tscv.split(df):
            tr_part = df.iloc[tr_idx]
            va_part = df.iloc[va_idx]
            fold_bundle = _fit_bundle_on_split(tr_part, cols, stations)
            va_pred = _predict_with_bundle(fold_bundle, va_part, cols)
            va_w = np.clip(fold_bundle["weighted_model"].predict(va_part[cols]), 0.0, None)
            va_p = np.clip(fold_bundle["pooled_model"].predict(va_part[cols]), 0.0, None)
            va_actual = va_part["target_gust_mph"].to_numpy()
            va_raw = va_part["nwp_gust_10m"].to_numpy()

            cv_maes.append(float(mean_absolute_error(va_actual, va_pred)))
            cv_weighted_maes.append(float(mean_absolute_error(va_actual, va_w)))
            cv_pooled_maes.append(float(mean_absolute_error(va_actual, va_p)))
            cv_raw_maes.append(float(mean_absolute_error(va_actual, va_raw)))

    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    bundle = _fit_bundle_on_split(train_df, cols, stations)

    test_df["pred_gust_mph"] = _predict_with_bundle(bundle, test_df, cols)
    test_df["weighted_pred_mph"] = np.clip(bundle["weighted_model"].predict(test_df[cols]), 0.0, None)
    test_df["pooled_pred_mph"] = np.clip(bundle["pooled_model"].predict(test_df[cols]), 0.0, None)

    preds = test_df["pred_gust_mph"].to_numpy()
    w_preds = test_df["weighted_pred_mph"].to_numpy()
    p_preds = test_df["pooled_pred_mph"].to_numpy()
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
        "weighted_holdout_mae_mph": round(float(mean_absolute_error(actual, w_preds)), 2),
        "pooled_holdout_mae_mph": round(float(mean_absolute_error(actual, p_preds)), 2),
        "raw_nwp_rmse_mph": round(float(root_mean_squared_error(actual, raw_nwp)), 2),
        "mos_rmse_mph": round(float(root_mean_squared_error(actual, preds)), 2),
        "cv_mos_mae_mph": round(float(np.mean(cv_maes)), 2) if cv_maes else None,
        "cv_weighted_mae_mph": round(float(np.mean(cv_weighted_maes)), 2) if cv_weighted_maes else None,
        "cv_pooled_mae_mph": round(float(np.mean(cv_pooled_maes)), 2) if cv_pooled_maes else None,
        "cv_raw_mae_mph": round(float(np.mean(cv_raw_maes)), 2) if cv_raw_maes else None,
        "cv_folds": len(cv_maes),
        "station_strategy": bundle["station_strategy"],
        "by_station": by_station,
        "features": cols,
    }

    # Save bundle (with backward-compatible primary estimator attribute if needed)
    bundle["predict"] = lambda frame: _predict_with_bundle(bundle, frame, cols)
    joblib.dump(bundle, Path(model_dir) / "gust_mos_lgbm.joblib")
    (Path(model_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _print_pasteable_summary(metrics)
    return bundle, metrics
