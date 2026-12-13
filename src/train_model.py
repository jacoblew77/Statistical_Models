import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from features import FEATURE_COLS, build_nwp_features

V5_1YR_BASELINES = {
    "gfs": {"gust_ge_35_mae": 9.01, "gust_ge_35_bias": -7.87, "gust_ge_35_pi80": 0.563},
    "hrrr": {"gust_ge_35_mae": 7.81, "gust_ge_35_bias": -6.62, "gust_ge_35_pi80": 0.594},
}

HW_TRAIN_SIGNAL_THRESH = 18.0
HW_GATE_CENTER_MPH = 22.0
HW_GATE_SCALE_MPH = 4.0
CQR_HIGH_WIND_THRESH = 20.0
CQR_STORM_WIND_THRESH = 28.0
CQR_MIN_SPREAD_MPH = 2.5


def _make_q_model(alpha: float, specialist: bool = False) -> LGBMRegressor:
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=320,
        learning_rate=0.045,
        num_leaves=63 if specialist else 47,
        min_child_samples=15 if specialist else 25,
        reg_lambda=2.0 if specialist else 1.0,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        max_bin=127,
        subsample_for_bin=30000,
        n_jobs=int(os.environ.get("LGBM_N_JOBS", "-1")),
        random_state=42,
        verbose=-1,
    )


def _compute_weights(df: pd.DataFrame, specialist: bool = False) -> np.ndarray:
    inv_cadence = 1.0 / np.maximum(1.0, df["hour_obs_count"].to_numpy(dtype=float))
    elev = df["elev_m"].to_numpy(dtype=float)
    ridge_boost = 1.0 + 0.50 * np.clip((elev - 2100.0) / 1400.0, 0.0, 1.0)
    gust = df["obs_gust_mph"].to_numpy(dtype=float)

    tail_norm = np.clip((gust - 20.0) / 20.0, 0.0, 1.75)
    tail_scale = 4.0 if specialist else 2.75
    tail_boost = 1.0 + tail_scale * np.power(tail_norm, 1.5)
    return inv_cadence * ridge_boost * tail_boost


def _sigmoid_gate(wind_signal: np.ndarray) -> np.ndarray:
    z = np.clip((wind_signal - HW_GATE_CENTER_MPH) / HW_GATE_SCALE_MPH, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _predict_raw_quantiles(bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = bundle["cols"]
    X = feat_df[cols]
    anchor = feat_df["wind_anchor_mph"].to_numpy(dtype=float)

    q50_gen = np.clip(anchor + bundle["q50_model"].predict(X), 0.0, None)
    q10_gen = np.clip(anchor + bundle["q10_model"].predict(X), 0.0, None)
    q90_gen = np.clip(anchor + bundle["q90_model"].predict(X), 0.0, None)

    if bundle.get("hw_q50_model") is not None:
        gate = _sigmoid_gate(feat_df["wind_gate_signal_mph"].to_numpy(dtype=float))
        q50_hw = np.clip(anchor + bundle["hw_q50_model"].predict(X), 0.0, None)
        q10_hw = np.clip(anchor + bundle["hw_q10_model"].predict(X), 0.0, None)
        q90_hw = np.clip(anchor + bundle["hw_q90_model"].predict(X), 0.0, None)

        q50 = (1.0 - gate) * q50_gen + gate * q50_hw
        q10 = (1.0 - gate) * q10_gen + gate * q10_hw
        q90 = (1.0 - gate) * q90_gen + gate * q90_hw
    else:
        q50, q10, q90 = q50_gen, q10_gen, q90_gen

    q10 = np.minimum(q10, q50)
    q90 = np.maximum(q90, q50)
    return q50, q10, q90


def _fit_regime_scaled_cqr(
    cal_df: pd.DataFrame,
    q50_cal: np.ndarray,
    q10_cal: np.ndarray,
    q90_cal: np.ndarray,
    alpha: float = 0.20,
) -> dict:
    """3-tier (low < 20, high 20-28, storm >= 28 mph) spread-scaled asymmetric CQR with non-negative high/storm upper bounds."""
    y = cal_df["obs_gust_mph"].to_numpy(dtype=float)
    sids = cal_df["station_id"].to_numpy()
    spread = np.maximum(q90_cal - q10_cal, CQR_MIN_SPREAD_MPH)

    score_lo = (q10_cal - y) / spread
    score_hi = (y - q90_cal) / spread
    q_level = 1.0 - (alpha / 2.0)

    masks = {
        "low": q50_cal < CQR_HIGH_WIND_THRESH,
        "high": (q50_cal >= CQR_HIGH_WIND_THRESH) & (q50_cal < CQR_STORM_WIND_THRESH),
        "storm": q50_cal >= CQR_STORM_WIND_THRESH,
    }
    out = {
        name: {"global_lo": 0.0, "global_hi": 0.0, "by_station_lo": {}, "by_station_hi": {}}
        for name in ("low", "high", "storm")
    }

    for regime_name in ("low", "high", "storm"):
        r_mask = masks[regime_name]
        clamp_hi = regime_name in {"high", "storm"}
        n_reg = int(np.sum(r_mask))

        if n_reg >= 20:
            adj_g = min(0.995, q_level * (1.0 + 1.0 / n_reg))
            g_lo = float(np.quantile(score_lo[r_mask], adj_g))
            g_hi = float(np.quantile(score_hi[r_mask], adj_g))
        elif regime_name == "storm":
            g_lo = float(out["high"]["global_lo"])
            g_hi = float(out["high"]["global_hi"])
        else:
            g_lo = float(np.quantile(score_lo, q_level))
            g_hi = float(np.quantile(score_hi, q_level))

        if clamp_hi:
            g_hi = max(0.0, g_hi)

        out[regime_name]["global_lo"] = round(g_lo, 4)
        out[regime_name]["global_hi"] = round(g_hi, 4)

        for sid in np.unique(sids):
            m = r_mask & (sids == sid)
            n = int(np.sum(m))
            if n >= 40:
                adj_q = min(0.995, q_level * (1.0 + 1.0 / n))
                st_lo = float(np.quantile(score_lo[m], adj_q))
                st_hi = float(np.quantile(score_hi[m], adj_q))
                if clamp_hi:
                    st_hi = max(0.0, st_hi)
                out[regime_name]["by_station_lo"][str(sid)] = round(st_lo, 4)
                out[regime_name]["by_station_hi"][str(sid)] = round(st_hi, 4)
            else:
                out[regime_name]["by_station_lo"][str(sid)] = round(g_lo, 4)
                out[regime_name]["by_station_hi"][str(sid)] = round(g_hi, 4)

    return out


def apply_bundle_predict(bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if "cqr_scaled_regimes" not in bundle:
        cols = bundle["cols"]
        X = feat_df[cols]
        q50 = np.clip(bundle["q50_model"].predict(X), 0.0, None)
        q10_raw = np.minimum(np.clip(bundle["q10_model"].predict(X), 0.0, None), q50)
        q90_raw = np.maximum(np.clip(bundle["q90_model"].predict(X), 0.0, None), q50)
        lo_off = feat_df["station_id"].map(bundle.get("cqr_lo_by_station", {})).fillna(float(bundle.get("cqr_global_lo", 0.0))).to_numpy(dtype=float)
        hi_off = feat_df["station_id"].map(bundle.get("cqr_hi_by_station", {})).fillna(float(bundle.get("cqr_global_hi", 0.0))).to_numpy(dtype=float)
        return np.round(q50, 2), np.round(np.clip(q10_raw - lo_off, 0.0, q50), 2), np.round(np.maximum(q50, q90_raw + hi_off), 2)

    q50, q10_raw, q90_raw = _predict_raw_quantiles(bundle, feat_df)
    spread = np.maximum(q90_raw - q10_raw, CQR_MIN_SPREAD_MPH)
    regimes = bundle["cqr_scaled_regimes"]
    storm_reg = regimes.get("storm", regimes["high"])

    is_storm = q50 >= CQR_STORM_WIND_THRESH
    is_high = (q50 >= CQR_HIGH_WIND_THRESH) & (~is_storm)
    sids = feat_df["station_id"]

    low_lo = sids.map(regimes["low"]["by_station_lo"]).fillna(regimes["low"]["global_lo"]).to_numpy(dtype=float)
    low_hi = sids.map(regimes["low"]["by_station_hi"]).fillna(regimes["low"]["global_hi"]).to_numpy(dtype=float)
    high_lo = sids.map(regimes["high"]["by_station_lo"]).fillna(regimes["high"]["global_lo"]).to_numpy(dtype=float)
    high_hi = sids.map(regimes["high"]["by_station_hi"]).fillna(regimes["high"]["global_hi"]).to_numpy(dtype=float)
    storm_lo = sids.map(storm_reg["by_station_lo"]).fillna(storm_reg["global_lo"]).to_numpy(dtype=float)
    storm_hi = sids.map(storm_reg["by_station_hi"]).fillna(storm_reg["global_hi"]).to_numpy(dtype=float)

    k_lo = np.where(is_storm, storm_lo, np.where(is_high, high_lo, low_lo))
    k_hi = np.where(is_storm, storm_hi, np.where(is_high, high_hi, low_hi))

    q10 = np.clip(q10_raw - k_lo * spread, 0.0, q50)
    q90 = np.maximum(q50, q90_raw + k_hi * spread)
    return np.round(q50, 2), np.round(q10, 2), np.round(q90, 2)


def _slice_metrics(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {"n": 0, "raw_mae": None, "mos_mae": None, "mos_bias": None, "mos_rmse": None, "pi80_cov": None, "pi80_width": None}
    y = sub["obs_gust_mph"].to_numpy(dtype=float)
    raw = sub["nwp_gust_10m"].to_numpy(dtype=float)
    p50 = sub["pred_q50"].to_numpy(dtype=float)
    p10 = sub["pred_q10"].to_numpy(dtype=float)
    p90 = sub["pred_q90"].to_numpy(dtype=float)
    in_band = (y >= p10) & (y <= p90)
    return {
        "n": int(len(sub)),
        "raw_mae": round(float(mean_absolute_error(y, raw)), 2),
        "mos_mae": round(float(mean_absolute_error(y, p50)), 2),
        "mos_bias": round(float(np.mean(p50 - y)), 2),
        "mos_rmse": round(float(root_mean_squared_error(y, p50)), 2),
        "pi80_cov": round(float(np.mean(in_band)), 3),
        "pi80_width": round(float(np.mean(p90 - p10)), 2),
    }


def _update_combined_report(model_dir: str, model_key: str, metrics: dict) -> None:
    path = Path(model_dir) / "eval_report_combined.json"
    existing = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    models_map = existing.get("models") if isinstance(existing.get("models"), dict) else {}
    models_map[model_key.lower()] = metrics
    path.write_text(json.dumps({"latest_model_key": model_key.lower(), "models": models_map}, indent=2), encoding="utf-8")


def train_subhourly_mos(
    obs_subhourly_df: pd.DataFrame,
    nwp_hist_df: pd.DataFrame,
    stations: list[dict],
    model_key: str,
    model_dir: str = "models",
) -> tuple[dict, dict]:
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    key = model_key.strip().lower()

    print(f"[{key.upper()}] Building high-wind physics + upper-air features & joining sub-hourly obs...", flush=True)
    nwp_feat = build_nwp_features(nwp_hist_df, stations, obs_subhourly_df=obs_subhourly_df, is_live=False)

    sub = obs_subhourly_df.copy()
    sub["hour_obs_count"] = sub.groupby(["station_id", "hour_utc"])["obs_gust_mph"].transform("count")

    df = pd.merge(
        sub[["station_id", "obs_time_utc", "hour_utc", "obs_gust_mph", "hour_obs_count"]],
        nwp_feat,
        on=["station_id", "hour_utc"],
        how="inner",
    )

    frozen_low = (df["obs_gust_mph"] <= 1.0) & (df["nwp_gust_10m"] >= 25.0)
    unphys_high = (df["obs_gust_mph"] >= 95.0) & (df["nwp_gust_10m"] < 35.0) & (df["nwp_wspd_700"] < 50.0)
    n_low, n_high = int(frozen_low.sum()), int(unphys_high.sum())
    df = df[~(frozen_low | unphys_high)].sort_values("obs_time_utc").reset_index(drop=True)
    print(f"[{key.upper()}] NWP-assisted QC dropped {n_low} frozen-low & {n_high} unphysical-high rows.", flush=True)

    n_total = len(df)
    i_tr = int(n_total * 0.70)
    i_cal = int(n_total * 0.85)
    train_df = df.iloc[:i_tr].copy()
    cal_df = df.iloc[i_tr:i_cal].copy()
    test_df = df.iloc[i_cal:].copy()

    X_tr = train_df[FEATURE_COLS]
    y_res_tr = train_df["obs_gust_mph"].to_numpy(dtype=float) - train_df["wind_anchor_mph"].to_numpy(dtype=float)
    w_tr = _compute_weights(train_df, specialist=False)

    print(
        f"[{key.upper()}] Split: train={len(train_df)}, cal={len(cal_df)}, test={len(test_df)} "
        f"({len(FEATURE_COLS)} features) | Fitting General Residual Quantile bundle...",
        flush=True,
    )
    q50_m = _make_q_model(0.50, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)
    q10_m = _make_q_model(0.10, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)
    q90_m = _make_q_model(0.90, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)

    hw_mask = train_df["wind_gate_signal_mph"].to_numpy(dtype=float) >= HW_TRAIN_SIGNAL_THRESH
    hw_train = train_df.loc[hw_mask]
    hw_q50_m = hw_q10_m = hw_q90_m = None
    if len(hw_train) >= 1000:
        print(
            f"[{key.upper()}] Fitting High-Wind Specialist bundle on {len(hw_train)} windy-regime rows "
            f"(wind_gate_signal >= {HW_TRAIN_SIGNAL_THRESH} mph, alpha_mid=0.55)...",
            flush=True,
        )
        X_hw = hw_train[FEATURE_COLS]
        y_res_hw = hw_train["obs_gust_mph"].to_numpy(dtype=float) - hw_train["wind_anchor_mph"].to_numpy(dtype=float)
        w_hw = _compute_weights(hw_train, specialist=True)
        hw_q50_m = _make_q_model(0.55, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw)
        hw_q10_m = _make_q_model(0.10, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw)
        hw_q90_m = _make_q_model(0.90, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw)

    bundle = {
        "model_key": key,
        "version": "v6_1_highwind",
        "cols": FEATURE_COLS,
        "q50_model": q50_m,
        "q10_model": q10_m,
        "q90_model": q90_m,
        "hw_q50_model": hw_q50_m,
        "hw_q10_model": hw_q10_m,
        "hw_q90_model": hw_q90_m,
    }

    q50_cal, q10_cal, q90_cal = _predict_raw_quantiles(bundle, cal_df)
    bundle["cqr_scaled_regimes"] = _fit_regime_scaled_cqr(cal_df, q50_cal, q10_cal, q90_cal, alpha=0.20)

    p50, p10, p90 = apply_bundle_predict(bundle, test_df)
    test_df["pred_q50"] = p50
    test_df["pred_q10"] = p10
    test_df["pred_q90"] = p90

    top_gen = sorted(zip(FEATURE_COLS, [int(v) for v in q50_m.feature_importances_]), key=lambda x: x[1], reverse=True)[:20]
    top_hw = (
        sorted(zip(FEATURE_COLS, [int(v) for v in hw_q50_m.feature_importances_]), key=lambda x: x[1], reverse=True)[:20]
        if hw_q50_m is not None
        else []
    )

    overall = _slice_metrics(test_df)
    g25 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 25.0])
    g35 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 35.0])
    g45 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 45.0])

    base = V5_1YR_BASELINES.get(key, {})
    v5_delta = None
    if base and g35["mos_mae"] is not None:
        v5_delta = {
            "v5_gust_ge_35_mae": base["gust_ge_35_mae"],
            "v6_gust_ge_35_mae": g35["mos_mae"],
            "mae_delta_mph": round(g35["mos_mae"] - base["gust_ge_35_mae"], 2),
            "v5_gust_ge_35_bias": base["gust_ge_35_bias"],
            "v6_gust_ge_35_bias": g35["mos_bias"],
            "v5_gust_ge_35_pi80": base["gust_ge_35_pi80"],
            "v6_gust_ge_35_pi80": g35["pi80_cov"],
            "pi80_delta": round(g35["pi80_cov"] - base["gust_ge_35_pi80"], 3),
        }

    metrics = {
        "model_key": key,
        "version": "v6_1_highwind",
        "n_features": len(FEATURE_COLS),
        "n_total_subhourly": n_total,
        "n_train": len(train_df),
        "n_train_hw_specialist": len(hw_train),
        "n_cal": len(cal_df),
        "n_test": len(test_df),
        "qc_dropped": {"frozen_low": n_low, "unphysical_high": n_high},
        "overall": overall,
        "gust_ge_25": g25,
        "gust_ge_35": g35,
        "gust_ge_45": g45,
        "v5_1yr_baseline_comparison": v5_delta,
        "cqr_scaled_regimes": bundle["cqr_scaled_regimes"],
        "by_station": {s["id"]: _slice_metrics(test_df[test_df["station_id"] == s["id"]]) for s in stations},
        "top_20_features_general_q50": [{"feature": f, "splits": c} for f, c in top_gen],
        "top_20_features_specialist_q55": [{"feature": f, "splits": c} for f, c in top_hw],
    }

    joblib.dump(bundle, Path(model_dir) / f"gust_mos_{key}.joblib")
    (Path(model_dir) / f"metrics_{key}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _update_combined_report(model_dir, key, metrics)

    print(
        f"[{key.upper()}] OVERALL MAE={overall['mos_mae']} (raw={overall['raw_mae']}) | "
        f"PI80={overall['pi80_cov']} (w={overall['pi80_width']} mph)",
        flush=True,
    )
    print(
        f"[{key.upper()}] GUST>=25 MAE={g25['mos_mae']} (bias={g25['mos_bias']}) PI80={g25['pi80_cov']} | "
        f"GUST>=35 MAE={g35['mos_mae']} (bias={g35['mos_bias']}) PI80={g35['pi80_cov']} | "
        f"GUST>=45 MAE={g45['mos_mae']} (n={g45['n']}, bias={g45['mos_bias']}) PI80={g45['pi80_cov']}",
        flush=True,
    )
    if v5_delta:
        print(
            f"[{key.upper()}] vs 1yr v5 Baseline (gust>=35): "
            f"MAE {v5_delta['v5_gust_ge_35_mae']} -> {v5_delta['v6_gust_ge_35_mae']} ({v5_delta['mae_delta_mph']:+.2f} mph) | "
            f"Bias {v5_delta['v5_gust_ge_35_bias']} -> {v5_delta['v6_gust_ge_35_bias']} | "
            f"PI80 {v5_delta['v5_gust_ge_35_pi80']:.3f} -> {v5_delta['v6_gust_ge_35_pi80']:.3f} ({v5_delta['pi80_delta']:+.3f})",
            flush=True,
        )
    return bundle, metrics
