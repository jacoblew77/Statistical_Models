import json
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from features import FEATURE_COLS, build_nwp_features


def _make_q_model(alpha: float) -> LGBMRegressor:
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=300,
        learning_rate=0.045,
        num_leaves=31,
        min_child_samples=40,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        max_bin=127,
        subsample_for_bin=30000,
        n_jobs=int(os.environ.get("LGBM_N_JOBS", "-1")),
        random_state=42,
        verbose=-1,
    )


def _compute_weights(df: pd.DataFrame) -> np.ndarray:
    inv_cadence = 1.0 / np.maximum(1.0, df["hour_obs_count"].to_numpy(dtype=float))
    elev = df["elev_m"].to_numpy(dtype=float)
    ridge_boost = 1.0 + 0.50 * np.clip((elev - 2100.0) / 1400.0, 0.0, 1.0)
    gust = df["obs_gust_mph"].to_numpy(dtype=float)
    tail_boost = 1.0 + 0.75 * np.clip((gust - 25.0) / 20.0, 0.0, 1.0)
    return inv_cadence * ridge_boost * tail_boost


def _fit_asymmetric_cqr(
    cal_df: pd.DataFrame,
    q10_cal: np.ndarray,
    q90_cal: np.ndarray,
    alpha: float = 0.20,
) -> tuple[dict[str, float], dict[str, float], float, float]:
    """Per-station asymmetric Conformalized Quantile Regression for sub-hourly PI80 coverage."""
    y = cal_df["obs_gust_mph"].to_numpy(dtype=float)
    err_lo = q10_cal - y
    err_hi = y - q90_cal

    q_level = 1.0 - (alpha / 2.0)
    global_lo = float(np.quantile(err_lo, min(0.995, q_level)))
    global_hi = float(np.quantile(err_hi, min(0.995, q_level)))

    per_st_lo: dict[str, float] = {}
    per_st_hi: dict[str, float] = {}
    sids = cal_df["station_id"].to_numpy()

    for sid in np.unique(sids):
        m = sids == sid
        n = int(np.sum(m))
        if n >= 50:
            adj_q = min(0.995, q_level * (1.0 + 1.0 / n))
            per_st_lo[str(sid)] = round(float(np.quantile(err_lo[m], adj_q)), 3)
            per_st_hi[str(sid)] = round(float(np.quantile(err_hi[m], adj_q)), 3)
        else:
            per_st_lo[str(sid)] = round(global_lo, 3)
            per_st_hi[str(sid)] = round(global_hi, 3)

    return per_st_lo, per_st_hi, round(global_lo, 3), round(global_hi, 3)


def apply_bundle_predict(bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cols = bundle["cols"]
    X = feat_df[cols]
    q50 = np.clip(bundle["q50_model"].predict(X), 0.0, None)
    q10_raw = np.minimum(np.clip(bundle["q10_model"].predict(X), 0.0, None), q50)
    q90_raw = np.maximum(np.clip(bundle["q90_model"].predict(X), 0.0, None), q50)

    cqr_lo_map = bundle.get("cqr_lo_by_station", {})
    cqr_hi_map = bundle.get("cqr_hi_by_station", {})
    g_lo = float(bundle.get("cqr_global_lo", 0.0))
    g_hi = float(bundle.get("cqr_global_hi", 0.0))

    lo_off = feat_df["station_id"].map(cqr_lo_map).fillna(g_lo).to_numpy(dtype=float)
    hi_off = feat_df["station_id"].map(cqr_hi_map).fillna(g_hi).to_numpy(dtype=float)

    q10 = np.clip(q10_raw - lo_off, 0.0, q50)
    q90 = np.maximum(q50, q90_raw + hi_off)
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

    print(f"[{key.upper()}] Building surface + upper-air features & joining sub-hourly obs...", flush=True)
    nwp_feat = build_nwp_features(nwp_hist_df, stations, obs_subhourly_df=obs_subhourly_df, is_live=False)

    sub = obs_subhourly_df.copy()
    sub["hour_obs_count"] = sub.groupby(["station_id", "hour_utc"])["obs_gust_mph"].transform("count")

    df = pd.merge(
        sub[["station_id", "obs_time_utc", "hour_utc", "obs_gust_mph", "hour_obs_count"]],
        nwp_feat,
        on=["station_id", "hour_utc"],
        how="inner",
    )

    # Stage 2 NWP-assisted QC: catch frozen/rimed anemometers (<= 1 mph in 25+ mph NWP)
    # and unphysical multi-hour high telemetry spikes (>= 95 mph in weak NWP/700hPa flow)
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

    print(
        f"[{key.upper()}] Sub-hourly split: train={len(train_df)}, cal={len(cal_df)}, test={len(test_df)} "
        f"({len(FEATURE_COLS)} features)",
        flush=True,
    )

    w_tr = _compute_weights(train_df)
    X_tr, y_tr = train_df[FEATURE_COLS], train_df["obs_gust_mph"].to_numpy(dtype=float)

    print(f"[{key.upper()}] Fitting Q50, Q10, and Q90 sub-hourly quantile models...", flush=True)
    q50_m = _make_q_model(0.50).fit(X_tr, y_tr, sample_weight=w_tr)
    q10_m = _make_q_model(0.10).fit(X_tr, y_tr, sample_weight=w_tr)
    q90_m = _make_q_model(0.90).fit(X_tr, y_tr, sample_weight=w_tr)

    X_cal = cal_df[FEATURE_COLS]
    q50_cal = np.clip(q50_m.predict(X_cal), 0.0, None)
    q10_cal = np.minimum(np.clip(q10_m.predict(X_cal), 0.0, None), q50_cal)
    q90_cal = np.maximum(np.clip(q90_m.predict(X_cal), 0.0, None), q50_cal)
    cqr_lo, cqr_hi, g_lo, g_hi = _fit_asymmetric_cqr(cal_df, q10_cal, q90_cal, alpha=0.20)

    bundle = {
        "model_key": key,
        "cols": FEATURE_COLS,
        "q50_model": q50_m,
        "q10_model": q10_m,
        "q90_model": q90_m,
        "cqr_lo_by_station": cqr_lo,
        "cqr_hi_by_station": cqr_hi,
        "cqr_global_lo": g_lo,
        "cqr_global_hi": g_hi,
    }

    p50, p10, p90 = apply_bundle_predict(bundle, test_df)
    test_df["pred_q50"] = p50
    test_df["pred_q10"] = p10
    test_df["pred_q90"] = p90

    top_imp = sorted(
        zip(FEATURE_COLS, [int(v) for v in q50_m.feature_importances_]),
        key=lambda x: x[1],
        reverse=True,
    )[:20]

    overall = _slice_metrics(test_df)
    metrics = {
        "model_key": key,
        "n_features": len(FEATURE_COLS),
        "n_total_subhourly": n_total,
        "n_train": len(train_df),
        "n_cal": len(cal_df),
        "n_test": len(test_df),
        "qc_dropped": {"frozen_low": n_low, "unphysical_high": n_high},
        "overall": overall,
        "gust_ge_25": _slice_metrics(test_df[test_df["obs_gust_mph"] >= 25.0]),
        "gust_ge_35": _slice_metrics(test_df[test_df["obs_gust_mph"] >= 35.0]),
        "cqr_offsets_mph": {"lower": cqr_lo, "upper": cqr_hi},
        "by_station": {s["id"]: _slice_metrics(test_df[test_df["station_id"] == s["id"]]) for s in stations},
        "top_20_features_q50": [{"feature": f, "splits": c} for f, c in top_imp],
    }

    joblib.dump(bundle, Path(model_dir) / f"gust_mos_{key}.joblib")
    (Path(model_dir) / f"metrics_{key}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _update_combined_report(model_dir, key, metrics)

    print(
        f"[{key.upper()}] Holdout Sub-Hourly MAE={overall['mos_mae']} mph (vs Raw={overall['raw_mae']} mph) | "
        f"PI80 Coverage={overall['pi80_cov']} (width={overall['pi80_width']} mph)",
        flush=True,
    )
    return bundle, metrics
