import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit


def _log(msg: str) -> None:
    print(msg, flush=True)


def _progress_bar(current: int, total: int, width: int = 20) -> str:
    safe_total = max(1, int(total))
    safe_cur = max(0, min(int(current), safe_total))
    filled = int(round((safe_cur / safe_total) * width))
    return f"[{'#' * filled}{'-' * (width - filled)}] {safe_cur}/{safe_total}"


def _resolve_n_jobs() -> int:
    raw = (os.environ.get("LGBM_N_JOBS") or "-1").strip()
    try:
        val = int(raw)
        return val if val != 0 else -1
    except ValueError:
        return -1


NETWORK_GROUPS = (
    "ASOS_AWOS",
    "RAWS",
    "RWIS",
    "CWOP",
    "MOUNTAIN_MESONET",
    "OTHER",
)

NETWORK_MAST_PRIOR = {
    "ASOS_AWOS": 1.00,
    "RAWS": 0.82,
    "RWIS": 0.90,
    "CWOP": 0.88,
    "MOUNTAIN_MESONET": 1.18,
    "OTHER": 1.00,
}

NETWORK_GUST_BIAS_PRIOR = {
    "ASOS_AWOS": 0.0,
    "RAWS": -2.0,
    "RWIS": -1.0,
    "CWOP": -1.2,
    "MOUNTAIN_MESONET": 3.5,
    "OTHER": 0.0,
}


def classify_network_group(raw_net: str | None) -> str:
    s = str(raw_net or "").strip().upper()
    if not s:
        return "OTHER"
    if "ASOS" in s or "AWOS" in s or s in {"1", "2"}:
        return "ASOS_AWOS"
    if "RAWS" in s or "NFDRS" in s or s in {"3"}:
        return "RAWS"
    if "RWIS" in s or "ADOT" in s or "DOT" in s or "ROAD" in s:
        return "RWIS"
    if "CWOP" in s or "APRS" in s or "MADIS" in s:
        return "CWOP"
    if any(k in s for k in ("AVALANCHE", "SNOWBOWL", "PEAK", "RIDGE", "ALPINE", "MESONET", "MOUNTAIN")):
        return "MOUNTAIN_MESONET"
    return "OTHER"


def _circular_diff_deg(a_deg: np.ndarray, b_deg: float | np.ndarray) -> np.ndarray:
    """Smallest signed angular difference in degrees in [-180, 180]."""
    return ((a_deg - b_deg + 180.0) % 360.0) - 180.0


def _resolve_active_station_mask(out: pd.DataFrame, stations_meta: dict) -> pd.Series:
    """Return boolean Series indicating whether each row belongs to a currently active station."""
    def _meta_active(sid: str):
        meta_obj = stations_meta.get(sid) or {}
        if "is_active" in meta_obj:
            return bool(meta_obj["is_active"])
        if "active" in meta_obj:
            return bool(meta_obj["active"])
        return None

    meta_flags = out["station_id"].map(_meta_active)
    if meta_flags.notna().all():
        return meta_flags.astype(bool)

    ts = pd.to_datetime(out["hour_utc"], utc=True, errors="coerce")
    max_ts = ts.max()
    if pd.isna(max_ts):
        inferred_active = pd.Series(True, index=out.index)
    else:
        cutoff = max_ts - pd.Timedelta(hours=48)
        if "target_gust_mph" in out.columns:
            has_obs = pd.to_numeric(out["target_gust_mph"], errors="coerce").notna() & (ts >= cutoff)
        else:
            has_obs = ts >= cutoff
        active_sids = set(out.loc[has_obs, "station_id"].unique())
        inferred_active = out["station_id"].isin(active_sids)

    return meta_flags.where(meta_flags.notna(), inferred_active).astype(bool)


def add_features(
    df: pd.DataFrame,
    stations_meta: dict,
    enable_exp_features: bool = True,
) -> pd.DataFrame:
    out = df.sort_values(["station_id", "hour_utc"]).copy()
    out["hour_utc"] = pd.to_datetime(out["hour_utc"], utc=True, errors="coerce")
    out["elev_m"] = out["station_id"].map(lambda s: float(stations_meta.get(s, {}).get("elevation_m", 1500.0)))
    out["lat"] = out["station_id"].map(lambda s: float(stations_meta.get(s, {}).get("lat", 35.19)))
    out["lon"] = out["station_id"].map(lambda s: float(stations_meta.get(s, {}).get("lon", -111.65)))

    if "forecast_lead_hours" in out.columns:
        lead_h = pd.to_numeric(out["forecast_lead_hours"], errors="coerce").fillna(24.0).clip(1.0, 120.0)
    else:
        lead_h = pd.Series(24.0, index=out.index, dtype=float)
    out["forecast_lead_hours"] = lead_h
    if "forecast_day" in out.columns:
        out["forecast_day"] = pd.to_numeric(out["forecast_day"], errors="coerce").fillna(1.0).clip(1.0, 5.0).astype(int)
    else:
        out["forecast_day"] = np.clip(np.ceil(out["forecast_lead_hours"] / 24.0), 1.0, 5.0).astype(int)

    if "network" in out.columns:
        raw_net_series = out["network"].fillna("")
    else:
        raw_net_series = out["station_id"].map(lambda s: stations_meta.get(s, {}).get("network", "OTHER"))

    meta_net_series = out["station_id"].map(lambda s: stations_meta.get(s, {}).get("network", ""))
    effective_net = np.where(
        raw_net_series.astype(str).str.strip().str.upper().isin({"", "OTHER", "SYNOPTIC", "NAN"}),
        meta_net_series.astype(str),
        raw_net_series.astype(str),
    )
    net_groups = [classify_network_group(n) for n in effective_net]
    out["network_group"] = net_groups
    group_to_code = {g: idx for idx, g in enumerate(NETWORK_GROUPS)}
    out["network_group_code"] = out["network_group"].map(group_to_code).fillna(len(NETWORK_GROUPS) - 1).astype(int)
    out["sensor_mast_factor_prior"] = out["network_group"].map(NETWORK_MAST_PRIOR).fillna(1.0).astype(float)
    out["sensor_gust_bias_prior"] = out["network_group"].map(NETWORK_GUST_BIAS_PRIOR).fillna(0.0).astype(float)

    nwp_gust = pd.to_numeric(out["nwp_gust_10m"], errors="coerce").fillna(0.0)
    spd10 = pd.to_numeric(out["nwp_speed_10m"], errors="coerce").fillna(0.0)
    out["sensor_scaled_gust_prior"] = nwp_gust * out["sensor_mast_factor_prior"] + out["sensor_gust_bias_prior"]
    out["network_x_nwp_gust"] = out["network_group_code"].astype(float) * nwp_gust
    out["lead_x_nwp_gust"] = out["forecast_lead_hours"] * nwp_gust

    if "obs_sample_count" in out.columns:
        out["obs_sample_count"] = pd.to_numeric(out["obs_sample_count"], errors="coerce").fillna(1.0)
    else:
        out["obs_sample_count"] = 1.0
    if "obs_has_gust_flag" in out.columns:
        out["obs_has_gust_flag"] = pd.to_numeric(out["obs_has_gust_flag"], errors="coerce").fillna(1.0)
    else:
        out["obs_has_gust_flag"] = 1.0

    if "obs_zero_gust_high_nwp_flag" in out.columns:
        out["obs_zero_gust_high_nwp_flag"] = pd.to_numeric(out["obs_zero_gust_high_nwp_flag"], errors="coerce").fillna(0.0)
    else:
        out["obs_zero_gust_high_nwp_flag"] = 0.0

    station_ids_sorted = sorted(stations_meta.keys())
    sid_to_code = {sid: idx for idx, sid in enumerate(station_ids_sorted)}
    out["station_code"] = out["station_id"].map(sid_to_code).fillna(-1).astype(int)

    out["is_high_ridge"] = (out["elev_m"] >= 2800.0).astype(float)
    out["elev_diff_from_flg_m"] = out["elev_m"] - 2137.0

    dir_deg = pd.to_numeric(out["nwp_dir_10m"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    rad = np.deg2rad(dir_deg)
    out["dir_sin"] = np.sin(rad)
    out["dir_cos"] = np.cos(rad)

    ne_diff_rad = np.deg2rad(_circular_diff_deg(dir_deg, 45.0))
    out["ne_flow_alignment"] = np.cos(ne_diff_rad)
    out["ne_lee_mask"] = np.clip(out["ne_flow_alignment"], 0.0, 1.0)
    out["ne_lee_gust_potential"] = out["ne_lee_mask"] * nwp_gust
    out["ne_lee_ridge_interaction"] = out["ne_lee_mask"] * out["is_high_ridge"] * spd10
    out["network_x_ne_lee"] = out["network_group_code"].astype(float) * out["ne_lee_mask"]

    out["cross_ne_sw_abs"] = np.abs(np.sin(ne_diff_rad))
    canyon_rad = np.deg2rad(_circular_diff_deg(dir_deg, 315.0))
    out["canyon_channel_cos"] = np.cos(canyon_rad)
    out["canyon_channel_gust"] = out["canyon_channel_cos"] * nwp_gust * (1.0 - out["is_high_ridge"])

    t2m = pd.to_numeric(out["nwp_temp_2m"], errors="coerce").fillna(0.0)
    out["hour_of_day"] = out["hour_utc"].dt.hour
    out["month"] = out["hour_utc"].dt.month

    is_nocturnal = ((out["hour_of_day"] >= 2) & (out["hour_of_day"] <= 13)).astype(float)
    out["nocturnal_flag"] = is_nocturnal

    t_lag1 = out.groupby("station_id")["nwp_temp_2m"].shift(1).fillna(t2m)
    t_lag3 = out.groupby("station_id")["nwp_temp_2m"].shift(3).fillna(t2m)
    out["temp_tendency_1h"] = t2m - t_lag1
    out["temp_tendency_3h"] = t2m - t_lag3

    roll_max_12h = (
        out.groupby("station_id")["nwp_temp_2m"]
        .transform(lambda s: s.rolling(12, min_periods=1).max())
        .fillna(t2m)
    )
    cooling_from_peak_f = np.maximum(0.0, roll_max_12h - t2m)
    out["inversion_strength_proxy_f"] = (
        cooling_from_peak_f * (0.5 + 0.5 * is_nocturnal)
        + np.maximum(0.0, -out["temp_tendency_3h"]) * 0.4
    )

    base_inv_m = 250.0 + 35.0 * spd10 + 45.0 * np.maximum(0.0, out["temp_tendency_3h"])
    if "nwp_speed_80m" in out.columns:
        spd80 = pd.to_numeric(out["nwp_speed_80m"], errors="coerce").fillna(spd10)
        out["wind_shear_80_10"] = spd80 - spd10
        base_inv_m = base_inv_m + 4.0 * np.maximum(0.0, out["wind_shear_80_10"])
    if "temp_700mb_f" in out.columns and "nwp_temp_2m" in out.columns:
        dz_km = np.maximum(0.25, (3000.0 - out["elev_m"]) / 1000.0)
        lapse_c_per_km = ((t2m - pd.to_numeric(out["temp_700mb_f"], errors="coerce").fillna(t2m)) * 5.0 / 9.0) / dz_km
        out["lapse_rate_c_km"] = lapse_c_per_km
        base_inv_m = base_inv_m + np.clip((lapse_c_per_km - 5.5) * 180.0, -600.0, 900.0)

    out["inversion_height_agl_m"] = np.clip(base_inv_m, 50.0, 2500.0)
    summit_ref_m = np.maximum(out["elev_m"], 3522.0)
    out["inv_to_summit_gap_m"] = (out["elev_m"] + out["inversion_height_agl_m"]) - summit_ref_m
    out["inv_near_peak_flag"] = (np.abs(out["inv_to_summit_gap_m"]) <= 350.0).astype(float)
    out["inv_strength_x_ne_lee"] = out["inversion_strength_proxy_f"] * out["ne_lee_mask"]
    out["inv_near_peak_x_ne_lee"] = out["inv_near_peak_flag"] * out["ne_lee_mask"] * out["is_high_ridge"]

    out["elev_temp_stability_proxy"] = t2m * (out["elev_m"] / 1000.0)

    if "nwp_mslp" in out.columns:
        mslp = pd.to_numeric(out["nwp_mslp"], errors="coerce").fillna(0.0)
        out["mslp_tendency_1h"] = mslp - out.groupby("station_id")["nwp_mslp"].shift(1).fillna(mslp)
        out["mslp_tendency_3h"] = mslp - out.groupby("station_id")["nwp_mslp"].shift(3).fillna(mslp)

    if "nwp_gust_10m" in out.columns and "nwp_speed_10m" in out.columns:
        out["gust_factor_nwp"] = nwp_gust / (spd10 + 1.0)

    grp = out.groupby("station_id")["nwp_gust_10m"]
    out["nwp_gust_prev_1h"] = grp.shift(1).fillna(nwp_gust)
    out["nwp_gust_next_1h"] = grp.shift(-1).fillna(nwp_gust)
    out["nwp_gust_ramp_1h"] = nwp_gust - out["nwp_gust_prev_1h"]

    active_mask = _resolve_active_station_mask(out, stations_meta)
    if "target_gust_mph" in out.columns:
        raw_err = pd.to_numeric(out["target_gust_mph"], errors="coerce") - nwp_gust
        prior_3h_err = (
            raw_err.groupby(out["station_id"])
            .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
            .fillna(0.0)
            .clip(-12.0, 12.0)
        )
    else:
        prior_3h_err = pd.Series(0.0, index=out.index, dtype=float)

    decay_12h = np.exp(-out["forecast_lead_hours"] / 12.0)
    out["decayed_obs_residual_mph"] = np.where(active_mask, prior_3h_err * decay_12h, 0.0)

    if enable_exp_features:
        out["exp_gust_excess_mph"] = nwp_gust - spd10
        out["exp_gust_excess_ratio"] = nwp_gust / np.maximum(spd10, 0.5)

        prev_dir = out.groupby("station_id")["nwp_dir_10m"].shift(1).fillna(out["nwp_dir_10m"]).to_numpy(dtype=float)
        out["exp_dir_shift_1h_abs"] = np.abs(_circular_diff_deg(dir_deg, prev_dir))
        out["exp_dir_shift_x_gust"] = out["exp_dir_shift_1h_abs"] * nwp_gust

        if "nwp_speed_80m" in out.columns:
            spd80 = pd.to_numeric(out["nwp_speed_80m"], errors="coerce").fillna(spd10)
            out["exp_ratio_80_10"] = spd80 / np.maximum(spd10, 0.5)
            out["exp_ne_lee_shear_80_10"] = out["ne_lee_mask"] * (spd80 - spd10)
            out["exp_ridge_lee_jet_proxy"] = (
                out["ne_lee_mask"]
                * out["is_high_ridge"]
                * np.maximum(0.0, spd80 - spd10)
                * (1.0 + 0.25 * out["inv_near_peak_flag"])
            )
        else:
            out["exp_ratio_80_10"] = 1.0
            out["exp_ne_lee_shear_80_10"] = 0.0
            out["exp_ridge_lee_jet_proxy"] = out["ne_lee_mask"] * out["is_high_ridge"] * out["inv_near_peak_flag"] * spd10

        out["exp_lee_inversion_jet_idx"] = (
            out["ne_lee_mask"]
            * out["inversion_strength_proxy_f"]
            * (0.5 + 0.5 * out["inv_near_peak_flag"])
        )

    return out


BASE_FEATURE_COLS = [
    "nwp_speed_10m",
    "nwp_gust_10m",
    "nwp_gust_prev_1h",
    "nwp_gust_next_1h",
    "nwp_gust_ramp_1h",
    "decayed_obs_residual_mph",
    "forecast_lead_hours",
    "forecast_day",
    "lead_x_nwp_gust",
    "dir_sin",
    "dir_cos",
    "ne_flow_alignment",
    "ne_lee_mask",
    "ne_lee_gust_potential",
    "ne_lee_ridge_interaction",
    "network_x_ne_lee",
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
    "network_group_code",
    "sensor_mast_factor_prior",
    "sensor_gust_bias_prior",
    "sensor_scaled_gust_prior",
    "network_x_nwp_gust",
]

OPTIONAL_FEATURE_COLS = [
    "wind_shear_80_10",
    "gust_factor_nwp",
    "lapse_rate_c_km",
    "obs_sample_count",
    "obs_has_gust_flag",
    "obs_zero_gust_high_nwp_flag",
]

EXP_FEATURE_COLS = [
    "exp_gust_excess_mph",
    "exp_gust_excess_ratio",
    "exp_dir_shift_1h_abs",
    "exp_dir_shift_x_gust",
    "exp_ratio_80_10",
    "exp_ne_lee_shear_80_10",
    "exp_ridge_lee_jet_proxy",
    "exp_lee_inversion_jet_idx",
]


def _make_regressor(
    objective: str = "regression_l1",
    alpha: float | None = None,
    n_estimators: int = 220,
    num_leaves: int = 23,
    min_child_samples: int = 35,
) -> LGBMRegressor:
    kwargs = dict(
        objective=objective,
        n_estimators=n_estimators,
        learning_rate=0.045,
        num_leaves=num_leaves,
        min_child_samples=min_child_samples,
        colsample_bytree=0.8,
        subsample=0.85,
        subsample_freq=1,
        max_bin=127,
        subsample_for_bin=20000,
        n_jobs=_resolve_n_jobs(),
        random_state=42,
        verbose=-1,
    )
    if objective == "quantile" and alpha is not None:
        kwargs["alpha"] = alpha
    return LGBMRegressor(**kwargs)


def _compute_station_weights(df: pd.DataFrame) -> np.ndarray:
    elev_m = df["elev_m"].to_numpy(dtype=float)
    ridge_boost = 1.0 + 0.6 * np.clip((elev_m - 2100.0) / 1400.0, 0.0, 1.0)
    if "network_group" in df.columns:
        net_factor = np.where(df["network_group"].to_numpy() == "CWOP", 0.85, 1.0)
    else:
        net_factor = 1.0

    if "target_gust_mph" in df.columns:
        tgt = pd.to_numeric(df["target_gust_mph"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        gust_tail_boost = 1.0 + 0.65 * np.clip((tgt - 28.0) / 17.0, 0.0, 1.0)
    else:
        gust_tail_boost = 1.0

    return ridge_boost * net_factor * gust_tail_boost


def _predict_with_bundle(bundle: dict, df_part: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """Fast vectorized batch prediction by station_id instead of row-by-row slicing."""
    if df_part.empty:
        return np.empty(0, dtype=float)

    weighted_model = bundle["weighted_model"]
    pooled_model = bundle["pooled_model"]
    per_station_models = bundle.get("per_station_models", {})
    station_strategy = bundle.get("station_strategy", {})

    X_all = df_part[cols]
    out_preds = np.clip(weighted_model.predict(X_all), 0.0, None)

    pooled_sids = [sid for sid, st in station_strategy.items() if st == "pooled"]
    if pooled_sids:
        p_mask = df_part["station_id"].isin(pooled_sids).to_numpy()
        if np.any(p_mask):
            out_preds[p_mask] = np.clip(pooled_model.predict(df_part.loc[p_mask, cols]), 0.0, None)

    for sid, st_model in per_station_models.items():
        if station_strategy.get(sid) == "per_station_blend" and st_model is not None:
            s_mask = (df_part["station_id"] == sid).to_numpy()
            if np.any(s_mask):
                st_pred = np.clip(st_model.predict(df_part.loc[s_mask, cols]), 0.0, None)
                out_preds[s_mask] = 0.65 * st_pred + 0.35 * out_preds[s_mask]

    return out_preds


def _predict_interval_with_bundle(
    bundle: dict,
    df_part: pd.DataFrame,
    cols: list[str],
    median_preds: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    q10_model = bundle.get("q10_model")
    q90_model = bundle.get("q90_model")
    if q10_model is None or q90_model is None:
        spread = np.maximum(2.5, 0.25 * median_preds)
        return np.clip(median_preds - spread, 0.0, None), np.clip(median_preds + spread, median_preds, None)

    X_all = df_part[cols]
    raw_q10 = np.clip(q10_model.predict(X_all), 0.0, None)
    raw_q90 = np.clip(q90_model.predict(X_all), 0.0, None)
    q10 = np.minimum(raw_q10, median_preds)
    q90 = np.maximum(raw_q90, median_preds)

    if "forecast_lead_hours" in df_part.columns:
        lead_h = pd.to_numeric(df_part["forecast_lead_hours"], errors="coerce").fillna(24.0).to_numpy(dtype=float)
    else:
        lead_h = np.full(len(df_part), 24.0, dtype=float)
    gust_scale = 1.0 + 0.12 * np.clip((median_preds - 25.0) / 15.0, 0.0, 1.0)
    lead_scale = 1.0 + 0.05 * np.clip(lead_h / 120.0, 0.0, 1.0)
    scale = gust_scale * lead_scale

    cal_q10 = np.clip(median_preds - (median_preds - q10) * scale, 0.0, None)
    cal_q90 = np.clip(median_preds + (q90 - median_preds) * scale, median_preds, None)
    return cal_q10, cal_q90


def _error_metrics_for_slice(sub_df: pd.DataFrame) -> dict:
    if sub_df.empty:
        return {
            "n": 0,
            "raw_nwp_mae_mph": None,
            "mos_mae_mph": None,
            "mos_bias_mph": None,
            "mos_rmse_mph": None,
            "pi80_coverage": None,
            "pi80_avg_width_mph": None,
        }
    actual = sub_df["target_gust_mph"].to_numpy()
    raw = sub_df["nwp_gust_10m"].to_numpy()
    pred = sub_df["pred_gust_mph"].to_numpy()
    q10 = sub_df["pred_q10_mph"].to_numpy()
    q90 = sub_df["pred_q90_mph"].to_numpy()
    in_band = (actual >= q10) & (actual <= q90)

    return {
        "n": int(len(sub_df)),
        "raw_nwp_mae_mph": round(float(mean_absolute_error(actual, raw)), 2),
        "mos_mae_mph": round(float(mean_absolute_error(actual, pred)), 2),
        "mos_bias_mph": round(float(np.mean(pred - actual)), 2),
        "mos_rmse_mph": round(float(root_mean_squared_error(actual, pred)), 2),
        "pi80_coverage": round(float(np.mean(in_band)), 3),
        "pi80_avg_width_mph": round(float(np.mean(q90 - q10)), 2),
    }


def _station_error_summary(sub_df: pd.DataFrame) -> dict:
    base = _error_metrics_for_slice(sub_df)
    w_pred = sub_df["weighted_pred_mph"].to_numpy() if not sub_df.empty else np.array([])
    return {
        "n_test": base["n"],
        "raw_nwp_mae_mph": base["raw_nwp_mae_mph"],
        "mos_mae_mph": base["mos_mae_mph"],
        "mos_bias_mph": base["mos_bias_mph"],
        "weighted_mae_mph": round(float(mean_absolute_error(sub_df["target_gust_mph"].to_numpy(), w_pred)), 2) if len(w_pred) else None,
        "raw_nwp_rmse_mph": round(float(root_mean_squared_error(sub_df["target_gust_mph"].to_numpy(), sub_df["nwp_gust_10m"].to_numpy())), 2) if len(w_pred) else None,
        "mos_rmse_mph": base["mos_rmse_mph"],
        "pi80_coverage": base["pi80_coverage"],
        "pi80_avg_width_mph": base["pi80_avg_width_mph"],
    }


def _build_self_iteration_report(bundle: dict, test_df: pd.DataFrame, metrics: dict, cols: list[str]) -> dict:
    importances = {}
    for name in ("weighted_model", "pooled_model", "q10_model", "q90_model"):
        m = bundle.get(name)
        if m is not None and hasattr(m, "feature_importances_"):
            pairs = sorted(
                zip(cols, [int(v) for v in m.feature_importances_]),
                key=lambda x: x[1],
                reverse=True,
            )
            importances[name] = [{"feature": k, "split_gain_count": v} for k, v in pairs[:20]]

    err = test_df["pred_gust_mph"].to_numpy() - test_df["target_gust_mph"].to_numpy()
    abs_err = np.abs(err)
    work = test_df[["station_id", "hour_utc", "forecast_day", "target_gust_mph", "nwp_gust_10m", "pred_gust_mph", "pred_q10_mph", "pred_q90_mph"]].copy()
    work["signed_error_mph"] = np.round(err, 2)
    work["abs_error_mph"] = np.round(abs_err, 2)
    work["hour_utc_str"] = pd.to_datetime(work["hour_utc"]).dt.strftime("%Y-%m-%d %H:%M UTC")
    worst_rows = (
        work.sort_values("abs_error_mph", ascending=False)
        .head(25)[
            ["station_id", "hour_utc_str", "forecast_day", "target_gust_mph", "nwp_gust_10m", "pred_gust_mph", "pred_q10_mph", "pred_q90_mph", "signed_error_mph", "abs_error_mph"]
        ]
        .to_dict(orient="records")
    )

    by_station_gust_ge_25 = {}
    for sid, grp in test_df.groupby("station_id", sort=False):
        hi = grp[grp["target_gust_mph"] >= 25.0]
        by_station_gust_ge_25[sid] = _error_metrics_for_slice(hi)

    zero_target_high_nwp = test_df[(test_df["target_gust_mph"] == 0.0) & (test_df["nwp_gust_10m"] >= 25.0)]
    zero_target_summary = {
        "n_test_zero_target_nwp_ge_25": int(len(zero_target_high_nwp)),
        "avg_nwp_gust_mph": round(float(zero_target_high_nwp["nwp_gust_10m"].mean()), 2) if not zero_target_high_nwp.empty else None,
        "avg_pred_gust_mph": round(float(zero_target_high_nwp["pred_gust_mph"].mean()), 2) if not zero_target_high_nwp.empty else None,
    }

    return {
        "summary_metrics": metrics,
        "zero_target_high_nwp_check": zero_target_summary,
        "top_feature_importances": importances,
        "station_high_gust_ge_25": by_station_gust_ge_25,
        "worst_25_test_errors": worst_rows,
    }


def _write_combined_report(model_dir: str, model_key: str, model_report: dict) -> str:
    combined_path = Path(model_dir) / "eval_report_combined.json"
    if combined_path.exists():
        try:
            existing = json.loads(combined_path.read_text(encoding="utf-8"))
            if not isinstance(existing, dict):
                existing = {}
        except Exception:
            existing = {}
    else:
        existing = {}

    models_map = existing.get("models")
    if not isinstance(models_map, dict):
        models_map = {}
    models_map[model_key.lower()] = model_report

    combined = {
        "latest_model_key": model_key.lower(),
        "models": models_map,
    }
    combined_path.write_text(json.dumps(combined, indent=2), encoding="utf-8")
    return str(combined_path)


def _print_pasteable_summary(metrics: dict) -> None:
    model_tag = metrics.get("model_key", "gfs").upper()
    mode_tag = "CORE_59" if metrics.get("enable_exp_features") else "BASE_51"
    lines = [
        f"=== GUST MOS EVALUATION SUMMARY ({model_tag} | {mode_tag}) ===",
        f"Rows: total={metrics['n_total']} train={metrics['n_train']} test={metrics['n_test']} features={len(metrics['features'])}",
        f"Holdout MAE : MOS={metrics['mos_mae_mph']} mph (Weighted={metrics['weighted_holdout_mae_mph']} mph, Pooled={metrics['pooled_holdout_mae_mph']} mph) vs Raw={metrics['raw_nwp_mae_mph']} mph",
        f"Holdout RMSE: MOS={metrics['mos_rmse_mph']} mph vs Raw={metrics['raw_nwp_rmse_mph']} mph",
        f"PI80 Band   : coverage={metrics.get('pi80_coverage')} avg_width={metrics.get('pi80_avg_width_mph')} mph",
    ]
    if metrics.get("cv_mos_mae_mph") is not None:
        lines.append(
            f"Rolling CV  : MOS={metrics['cv_mos_mae_mph']} mph (Weighted={metrics['cv_weighted_mae_mph']} mph, Pooled={metrics['cv_pooled_mae_mph']} mph) vs Raw={metrics['cv_raw_mae_mph']} mph ({metrics['cv_folds']} folds)"
        )
    for slice_name, sm in (metrics.get("error_slices") or {}).items():
        if sm.get("mos_mae_mph") is not None:
            lines.append(
                f"Slice {slice_name:14s}: n={sm['n']:4d} | MOS MAE={sm['mos_mae_mph']} mph (bias={sm['mos_bias_mph']} mph) vs Raw MAE={sm['raw_nwp_mae_mph']} mph"
            )
    for d_key, dm in (metrics.get("by_forecast_day") or {}).items():
        if dm.get("mos_mae_mph") is not None:
            lines.append(
                f"Lead {d_key:6s} : n={dm['n']:4d} | MOS MAE={dm['mos_mae_mph']} mph vs Raw MAE={dm['raw_nwp_mae_mph']} mph | PI80={dm['pi80_coverage']}"
            )
    if metrics.get("diagnostic_report_path"):
        lines.append(f"Diagnostic  : {metrics['diagnostic_report_path']}")
    lines.append("=== END SUMMARY ===")
    _log("\n" + "\n".join(lines) + "\n")


def _fit_bundle_on_split(
    train_df: pd.DataFrame,
    cols: list[str],
    stations: list[dict],
    tag: str = "",
) -> dict:
    prefix_lbl = f"[{tag}] " if tag else ""
    _log(f"{prefix_lbl}{_progress_bar(1, 4)} Fitting pooled L1 model...")
    pooled_model = _make_regressor("regression_l1", n_estimators=220, num_leaves=23, min_child_samples=35)
    pooled_model.fit(train_df[cols], train_df["target_gust_mph"])

    weights = _compute_station_weights(train_df)
    _log(f"{prefix_lbl}{_progress_bar(2, 4)} Fitting station-weighted L1 model...")
    weighted_model = _make_regressor("regression_l1", n_estimators=220, num_leaves=23, min_child_samples=35)
    weighted_model.fit(train_df[cols], train_df["target_gust_mph"], sample_weight=weights)

    _log(f"{prefix_lbl}{_progress_bar(3, 4)} Fitting Q10 & Q90 interval models...")
    q10_model = _make_regressor("quantile", alpha=0.10, n_estimators=180, num_leaves=19, min_child_samples=40)
    q10_model.fit(train_df[cols], train_df["target_gust_mph"], sample_weight=weights)

    q90_model = _make_regressor("quantile", alpha=0.90, n_estimators=180, num_leaves=19, min_child_samples=40)
    q90_model.fit(train_df[cols], train_df["target_gust_mph"], sample_weight=weights)

    per_station_models = {}
    station_strategy = {}

    _log(f"{prefix_lbl}{_progress_bar(4, 4)} Evaluating per-station routing across {len(stations)} stations...")
    grouped_tr = {sid: grp for sid, grp in train_df.groupby("station_id", sort=False)}
    for st in stations:
        sid = st["id"]
        st_tr = grouped_tr.get(sid)
        if st_tr is None or len(st_tr) < 250:
            station_strategy[sid] = "weighted"
            continue

        st_m = _make_regressor("regression_l1", n_estimators=150, num_leaves=15, min_child_samples=25)
        st_m.fit(st_tr[cols], st_tr["target_gust_mph"])
        per_station_models[sid] = st_m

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

    _log(f"{prefix_lbl}  Completed per-station routing for {len(stations)} stations.")
    return {
        "cols": cols,
        "pooled_model": pooled_model,
        "weighted_model": weighted_model,
        "q10_model": q10_model,
        "q90_model": q90_model,
        "per_station_models": per_station_models,
        "station_strategy": station_strategy,
    }


def train_and_evaluate(
    merged_df: pd.DataFrame,
    stations: list[dict],
    model_dir: str = "models",
    model_key: str = "gfs",
    artifact_prefix: str | None = None,
    enable_exp_features: bool = True,
    save_canonical: bool = True,
    drop_zero_gust_on_high_nwp: bool = True,
    run_cv: bool = False,
):
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    meta = {s["id"]: s for s in stations}
    prefix = (artifact_prefix or model_key).strip().lower()

    _log(
        f"[{model_key.upper()}] Preparing features "
        f"(enable_exp_features={enable_exp_features}, drop_zero_gust_on_high_nwp={drop_zero_gust_on_high_nwp}, run_cv={run_cv})..."
    )
    work_df = merged_df.dropna(subset=["target_gust_mph", "nwp_gust_10m"]).copy()
    work_df = work_df[(work_df["target_gust_mph"] >= 0.0) & (work_df["target_gust_mph"] <= 160.0)].copy()

    zero_high_mask = (work_df["target_gust_mph"] == 0.0) & (work_df["nwp_gust_10m"] >= 25.0)
    zero_high_count = int(zero_high_mask.sum())
    work_df["obs_zero_gust_high_nwp_flag"] = zero_high_mask.astype(float)

    df = (
        add_features(work_df, meta, enable_exp_features=enable_exp_features)
        .sort_values("hour_utc")
        .reset_index(drop=True)
    )

    if drop_zero_gust_on_high_nwp and zero_high_count > 0:
        df = df[df["obs_zero_gust_high_nwp_flag"] < 0.5].reset_index(drop=True)
        _log(f"[{model_key.upper()}] Filtered {zero_high_count} zero-target high-NWP rows; {len(df)} rows remaining.")
    else:
        _log(f"[{model_key.upper()}] Found {zero_high_count} zero-target high-NWP rows (kept={not drop_zero_gust_on_high_nwp}).")

    cols = [c for c in BASE_FEATURE_COLS if c in df.columns] + [
        c for c in OPTIONAL_FEATURE_COLS if c in df.columns
    ]
    if enable_exp_features:
        cols += [c for c in EXP_FEATURE_COLS if c in df.columns]
    _log(f"[{model_key.upper()}] Active feature count: {len(cols)} across {len(df)} valid rows.")

    cv_maes, cv_weighted_maes, cv_pooled_maes, cv_raw_maes = [], [], [], []
    if run_cv and len(df) >= 120:
        n_splits = min(4, max(2, len(df) // 60))
        tscv = TimeSeriesSplit(n_splits=n_splits)
        for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(df), start=1):
            _log(f"[{model_key.upper()}] Rolling CV {_progress_bar(fold_idx, n_splits)} (train={len(tr_idx)}, val={len(va_idx)})...")
            tr_part = df.iloc[tr_idx]
            va_part = df.iloc[va_idx]
            fold_bundle = _fit_bundle_on_split(tr_part, cols, stations, tag=f"{model_key.upper()}|CV{fold_idx}")
            va_pred = _predict_with_bundle(fold_bundle, va_part, cols)
            va_w = np.clip(fold_bundle["weighted_model"].predict(va_part[cols]), 0.0, None)
            va_p = np.clip(fold_bundle["pooled_model"].predict(va_part[cols]), 0.0, None)
            va_actual = va_part["target_gust_mph"].to_numpy()
            va_raw = va_part["nwp_gust_10m"].to_numpy()

            fold_mae = float(mean_absolute_error(va_actual, va_pred))
            cv_maes.append(fold_mae)
            cv_weighted_maes.append(float(mean_absolute_error(va_actual, va_w)))
            cv_pooled_maes.append(float(mean_absolute_error(va_actual, va_p)))
            cv_raw_maes.append(float(mean_absolute_error(va_actual, va_raw)))
            _log(f"[{model_key.upper()}] CV fold {fold_idx}/{n_splits} complete -> MOS MAE={fold_mae:.2f} mph")

    _log(f"[{model_key.upper()}] Fitting full chronological train split + quantile bounds...")
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()

    bundle = _fit_bundle_on_split(train_df, cols, stations, tag=f"{model_key.upper()}|FULL")
    bundle["model_key"] = model_key
    bundle["enable_exp_features"] = enable_exp_features
    bundle["drop_zero_gust_on_high_nwp"] = drop_zero_gust_on_high_nwp

    _log(f"[{model_key.upper()}] Scoring {len(test_df)} holdout rows & computing error slices...")
    test_df["pred_gust_mph"] = _predict_with_bundle(bundle, test_df, cols)
    q10_test, q90_test = _predict_interval_with_bundle(bundle, test_df, cols, test_df["pred_gust_mph"].to_numpy())
    test_df["pred_q10_mph"] = q10_test
    test_df["pred_q90_mph"] = q90_test
    test_df["weighted_pred_mph"] = np.clip(bundle["weighted_model"].predict(test_df[cols]), 0.0, None)
    test_df["pooled_pred_mph"] = np.clip(bundle["pooled_model"].predict(test_df[cols]), 0.0, None)

    preds = test_df["pred_gust_mph"].to_numpy()
    w_preds = test_df["weighted_pred_mph"].to_numpy()
    p_preds = test_df["pooled_pred_mph"].to_numpy()
    raw_nwp = test_df["nwp_gust_10m"].to_numpy()
    actual = test_df["target_gust_mph"].to_numpy()
    in_band = (actual >= q10_test) & (actual <= q90_test)

    by_station = {
        st["id"]: _station_error_summary(test_df[test_df["station_id"] == st["id"]])
        for st in stations
    }
    by_forecast_day = {
        f"day_{d}": _error_metrics_for_slice(test_df[test_df["forecast_day"] == d])
        for d in range(1, 6)
    }
    error_slices = {
        "gust_ge_25": _error_metrics_for_slice(test_df[test_df["target_gust_mph"] >= 25.0]),
        "gust_ge_35": _error_metrics_for_slice(test_df[test_df["target_gust_mph"] >= 35.0]),
        "ne_flow": _error_metrics_for_slice(test_df[test_df["ne_lee_mask"] >= 0.5]),
        "asbtp_ne_flow": _error_metrics_for_slice(
            test_df[(test_df["station_id"] == "ASBTP") & (test_df["ne_lee_mask"] >= 0.5)]
        ),
    }

    combined_diag_path = str(Path(model_dir) / "eval_report_combined.json")
    metrics = {
        "model_key": model_key,
        "enable_exp_features": enable_exp_features,
        "drop_zero_gust_on_high_nwp": drop_zero_gust_on_high_nwp,
        "n_total": int(len(df)),
        "n_train": int(len(train_df)),
        "n_test": int(len(test_df)),
        "raw_nwp_mae_mph": round(float(mean_absolute_error(actual, raw_nwp)), 2),
        "mos_mae_mph": round(float(mean_absolute_error(actual, preds)), 2),
        "weighted_holdout_mae_mph": round(float(mean_absolute_error(actual, w_preds)), 2),
        "pooled_holdout_mae_mph": round(float(mean_absolute_error(actual, p_preds)), 2),
        "raw_nwp_rmse_mph": round(float(root_mean_squared_error(actual, raw_nwp)), 2),
        "mos_rmse_mph": round(float(root_mean_squared_error(actual, preds)), 2),
        "pi80_coverage": round(float(np.mean(in_band)), 3),
        "pi80_avg_width_mph": round(float(np.mean(q90_test - q10_test)), 2),
        "cv_mos_mae_mph": round(float(np.mean(cv_maes)), 2) if cv_maes else None,
        "cv_weighted_mae_mph": round(float(np.mean(cv_weighted_maes)), 2) if cv_weighted_maes else None,
        "cv_pooled_mae_mph": round(float(np.mean(cv_pooled_maes)), 2) if cv_pooled_maes else None,
        "cv_raw_mae_mph": round(float(np.mean(cv_raw_maes)), 2) if cv_raw_maes else None,
        "cv_folds": len(cv_maes),
        "station_strategy": bundle["station_strategy"],
        "by_station": by_station,
        "by_forecast_day": by_forecast_day,
        "error_slices": error_slices,
        "diagnostic_report_path": combined_diag_path,
        "features": cols,
    }

    joblib.dump(bundle, Path(model_dir) / f"gust_mos_{prefix}.joblib")
    (Path(model_dir) / f"metrics_{prefix}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    diag_payload = _build_self_iteration_report(bundle, test_df, metrics, cols)
    _write_combined_report(model_dir, model_key, diag_payload)

    if save_canonical:
        joblib.dump(bundle, Path(model_dir) / "gust_mos_lgbm.joblib")
        (Path(model_dir) / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    _print_pasteable_summary(metrics)
    return bundle, metrics
