import json
import os
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from features import build_features, select_active_feature_cols
from progress import log_progress

CQR_HIGH_WIND_THRESH = 20.0
CQR_STORM_WIND_THRESH = 28.0
CQR_MIN_SPREAD_MPH = 2.5

LEAD_BUCKETS = (
    ("1_6h", 1.0, 6.0),
    ("7_24h", 7.0, 24.0),
    ("25_48h", 25.0, 48.0),
    ("49_120h", 49.0, 120.0),
)


def _make_q_model(alpha: float, specialist: bool = False) -> LGBMRegressor:
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=360,
        learning_rate=0.045,
        num_leaves=63 if specialist else 47,
        min_child_samples=20 if specialist else 30,
        reg_lambda=2.5 if specialist else 1.5,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        max_bin=127,
        subsample_for_bin=50000,
        n_jobs=int(os.environ.get("LGBM_N_JOBS", "-1")),
        random_state=42,
        verbose=-1,
    )


def _fit_station_wind_anchors(train_df: pd.DataFrame) -> dict:
    """
    Fit leak-free, non-negative-slope per-station wind anchors strictly on `train_df`:
      anchor_s = clip(a_s + b1_s * nwp_gust_10m + b2_s * nwp_speed_80m, 0, None)
    Zero-centers the residual target across low-elevation (KFLG) and exposed ridge (ASBTP) sites.
    """
    base_w = (1.0 / np.maximum(1.0, train_df["hour_obs_count"].to_numpy(dtype=float))) * (
        1.0 / np.maximum(1.0, train_df["init_lead_density"].to_numpy(dtype=float))
    )

    def _fit_one(sub: pd.DataFrame, sw: np.ndarray) -> dict:
        X = sub[["nwp_gust_10m", "nwp_speed_80m"]].to_numpy(dtype=float)
        y = sub["obs_gust_mph"].to_numpy(dtype=float)
        if len(sub) < 50:
            return {"a": 0.0, "b_gust": 1.0, "b_spd80": 0.0}
        reg = Ridge(alpha=100.0, positive=True, fit_intercept=True)
        reg.fit(X, y, sample_weight=sw)
        return {
            "a": round(float(np.clip(reg.intercept_, -5.0, 25.0)), 4),
            "b_gust": round(float(max(0.0, reg.coef_[0])), 4),
            "b_spd80": round(float(max(0.0, reg.coef_[1])), 4),
        }

    anchors = {
        "global": _fit_one(train_df, base_w),
        "by_station": {},
    }
    for sid, grp in train_df.groupby("station_id", sort=True):
        idx_mask = (train_df["station_id"] == sid).to_numpy()
        anchors["by_station"][str(sid)] = _fit_one(grp, base_w[idx_mask])
    return anchors


def apply_station_wind_anchors(df: pd.DataFrame, anchors: dict) -> np.ndarray:
    """Apply saved per-station wind anchors to compute leak-free `wind_anchor_mph`."""
    g_anc = anchors["global"]
    by_st = anchors.get("by_station") or {}

    sids = df["station_id"]
    a = sids.map(lambda s: float(by_st.get(str(s), g_anc)["a"])).to_numpy(dtype=float)
    b1 = sids.map(lambda s: float(by_st.get(str(s), g_anc)["b_gust"])).to_numpy(dtype=float)
    b2 = sids.map(lambda s: float(by_st.get(str(s), g_anc)["b_spd80"])).to_numpy(dtype=float)

    gust10 = df["nwp_gust_10m"].to_numpy(dtype=float)
    spd80 = df["nwp_speed_80m"].to_numpy(dtype=float)
    return np.clip(a + b1 * gust10 + b2 * spd80, 0.0, None)


def _fit_station_hw_gates(train_df: pd.DataFrame) -> dict:
    """
    Compute station-adaptive High-Wind Specialist thresholds strictly on `train_df`
    (60th pct training floor / 65th pct sigmoid gate center clamped to [10.0, 22.0] mph)
    so coarse GFS never starves the specialist.
    """
    def _one_gate(sig: np.ndarray) -> dict:
        if len(sig) < 50:
            return {"train_thresh": 15.0, "center": 17.0, "scale": 3.5}
        q60 = float(np.quantile(sig, 0.60))
        q65 = float(np.quantile(sig, 0.65))
        spread = float(np.quantile(sig, 0.85) - np.quantile(sig, 0.45))
        return {
            "train_thresh": round(float(np.clip(q60, 9.0, 20.0)), 2),
            "center": round(float(np.clip(q65, 10.0, 22.0)), 2),
            "scale": round(float(np.clip(spread / 3.0, 2.0, 5.0)), 2),
        }

    gates = {
        "global": _one_gate(train_df["wind_gate_signal_mph"].to_numpy(dtype=float)),
        "by_station": {},
    }
    for sid, grp in train_df.groupby("station_id", sort=True):
        gates["by_station"][str(sid)] = _one_gate(grp["wind_gate_signal_mph"].to_numpy(dtype=float))
    return gates


def _compute_sigmoid_gate(df: pd.DataFrame, hw_gates: dict) -> np.ndarray:
    g_cfg = hw_gates["global"]
    by_st = hw_gates.get("by_station") or {}
    sids = df["station_id"]
    center = sids.map(lambda s: float(by_st.get(str(s), g_cfg)["center"])).to_numpy(dtype=float)
    scale = sids.map(lambda s: float(by_st.get(str(s), g_cfg)["scale"])).to_numpy(dtype=float)
    sig = df["wind_gate_signal_mph"].to_numpy(dtype=float)
    z = np.clip((sig - center) / np.maximum(scale, 0.5), -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _compute_weights(df: pd.DataFrame, specialist: bool = False) -> np.ndarray:
    """
    Station-balanced sample weights combining:
      1. Sub-hourly cadence normalization + lead-stride density normalization.
      2. Per-station total weight equalization so `ASBTP` is never outweighed by `KFLG`/`ASBLS`.
      3. Medium/extended lead-time boost (`>= 6h`) so trees don't coast on short-range obs persistence.
      4. Convex high-wind tail boost for gusts >= 20 mph.
    """
    inv_cadence = 1.0 / np.maximum(1.0, df["hour_obs_count"].to_numpy(dtype=float))
    inv_stride_density = 1.0 / np.maximum(1.0, df["init_lead_density"].to_numpy(dtype=float))
    base_w = inv_cadence * inv_stride_density

    # Equalize base mass per station so each station carries equal weight regardless of obs cadence/uptime
    st_sums = pd.Series(base_w, index=df.index).groupby(df["station_id"]).transform("sum").to_numpy(dtype=float)
    n_stations = max(1, int(df["station_id"].nunique()))
    st_balanced = (base_w / np.maximum(st_sums, 1e-9)) * (len(df) / n_stations)

    lead_h = df["lead_hours"].to_numpy(dtype=float)
    lead_boost = np.where(
        lead_h < 6.0,
        0.65,
        1.0 + 0.40 * np.clip((lead_h - 6.0) / 36.0, 0.0, 1.0),
    )

    gust = df["obs_gust_mph"].to_numpy(dtype=float)
    tail_norm = np.clip((gust - 20.0) / 20.0, 0.0, 1.85)
    tail_scale = 4.25 if specialist else 2.75
    tail_boost = 1.0 + tail_scale * np.power(tail_norm, 1.5)

    return st_balanced * lead_boost * tail_boost


def _predict_raw_quantiles(bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    work = feat_df.copy()
    if "station_wind_anchors" in bundle:
        anchor = apply_station_wind_anchors(work, bundle["station_wind_anchors"])
        work["wind_anchor_mph"] = anchor
    else:
        anchor = work["wind_anchor_mph"].to_numpy(dtype=float)

    cols = bundle["cols"]
    for c in cols:
        if c not in work.columns:
            work[c] = 0.0
    X = work[cols]

    q50_gen = np.clip(anchor + bundle["q50_model"].predict(X), 0.0, None)
    q10_gen = np.clip(anchor + bundle["q10_model"].predict(X), 0.0, None)
    q90_gen = np.clip(anchor + bundle["q90_model"].predict(X), 0.0, None)

    if bundle.get("hw_q50_model") is not None:
        gate = _compute_sigmoid_gate(work, bundle["hw_gates"])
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


def _fit_regime_and_lead_cqr(
    cal_df: pd.DataFrame,
    q50_cal: np.ndarray,
    q10_cal: np.ndarray,
    q90_cal: np.ndarray,
    alpha: float = 0.20,
) -> tuple[dict, dict]:
    """
    1. Fit 3-tier regime-conditioned (`low < 20`, `high 20-28`, `storm >= 28 mph`) spread-scaled
       asymmetric CQR with non-negative upper multipliers (`k_hi >= 0.0`) in `high` and `storm`.
    2. Fit non-negative lead-bucket residual adjustments (`7_24h`, `25_48h`, `49_120h`) to maintain
       ~80% coverage across multi-day forecast horizons.
    """
    y = cal_df["obs_gust_mph"].to_numpy(dtype=float)
    sids = cal_df["station_id"].to_numpy()
    leads = cal_df["lead_hours"].to_numpy(dtype=float)
    spread = np.maximum(q90_cal - q10_cal, CQR_MIN_SPREAD_MPH)

    score_lo = (q10_cal - y) / spread
    score_hi = (y - q90_cal) / spread
    q_level = 1.0 - (alpha / 2.0)

    masks = {
        "low": q50_cal < CQR_HIGH_WIND_THRESH,
        "high": (q50_cal >= CQR_HIGH_WIND_THRESH) & (q50_cal < CQR_STORM_WIND_THRESH),
        "storm": q50_cal >= CQR_STORM_WIND_THRESH,
    }
    regimes = {
        name: {"global_lo": 0.0, "global_hi": 0.0, "by_station_lo": {}, "by_station_hi": {}}
        for name in ("low", "high", "storm")
    }

    for regime_name in ("low", "high", "storm"):
        r_mask = masks[regime_name]
        clamp_hi = regime_name in {"high", "storm"}
        n_reg = int(np.sum(r_mask))

        if n_reg >= 25:
            adj_g = min(0.995, q_level * (1.0 + 1.0 / n_reg))
            g_lo = float(np.quantile(score_lo[r_mask], adj_g))
            g_hi = float(np.quantile(score_hi[r_mask], adj_g))
        elif regime_name == "storm":
            g_lo = float(regimes["high"]["global_lo"])
            g_hi = float(regimes["high"]["global_hi"])
        else:
            g_lo = float(np.quantile(score_lo, q_level))
            g_hi = float(np.quantile(score_hi, q_level))

        if clamp_hi:
            g_hi = max(0.0, g_hi)

        regimes[regime_name]["global_lo"] = round(g_lo, 4)
        regimes[regime_name]["global_hi"] = round(g_hi, 4)

        for sid in np.unique(sids):
            m = r_mask & (sids == sid)
            n = int(np.sum(m))
            if n >= 50:
                adj_q = min(0.995, q_level * (1.0 + 1.0 / n))
                st_lo = float(np.quantile(score_lo[m], adj_q))
                st_hi = float(np.quantile(score_hi[m], adj_q))
                if clamp_hi:
                    st_hi = max(0.0, st_hi)
                regimes[regime_name]["by_station_lo"][str(sid)] = round(st_lo, 4)
                regimes[regime_name]["by_station_hi"][str(sid)] = round(st_hi, 4)
            else:
                regimes[regime_name]["by_station_lo"][str(sid)] = round(g_lo, 4)
                regimes[regime_name]["by_station_hi"][str(sid)] = round(g_hi, 4)

    is_storm = q50_cal >= CQR_STORM_WIND_THRESH
    is_high = (q50_cal >= CQR_HIGH_WIND_THRESH) & (~is_storm)
    s_series = cal_df["station_id"]

    k_lo = np.where(
        is_storm,
        s_series.map(regimes["storm"]["by_station_lo"]).fillna(regimes["storm"]["global_lo"]),
        np.where(
            is_high,
            s_series.map(regimes["high"]["by_station_lo"]).fillna(regimes["high"]["global_lo"]),
            s_series.map(regimes["low"]["by_station_lo"]).fillna(regimes["low"]["global_lo"]),
        ),
    )
    k_hi = np.where(
        is_storm,
        s_series.map(regimes["storm"]["by_station_hi"]).fillna(regimes["storm"]["global_hi"]),
        np.where(
            is_high,
            s_series.map(regimes["high"]["by_station_hi"]).fillna(regimes["high"]["global_hi"]),
            s_series.map(regimes["low"]["by_station_hi"]).fillna(regimes["low"]["global_hi"]),
        ),
    )

    q10_stage1 = np.clip(q10_cal - k_lo * spread, 0.0, q50_cal)
    q90_stage1 = np.maximum(q50_cal, q90_cal + k_hi * spread)

    res_lo2 = (q10_stage1 - y) / spread
    res_hi2 = (y - q90_stage1) / spread

    lead_adj: dict[str, dict[str, float]] = {}
    for b_name, lo_h, hi_h in LEAD_BUCKETS:
        bm = (leads >= lo_h) & (leads <= hi_h) if lo_h > 1.0 else (leads <= hi_h)
        nb = int(np.sum(bm))
        if nb >= 80 and lo_h >= 7.0:
            adj_q = min(0.995, q_level * (1.0 + 1.0 / nb))
            extra_lo = max(0.0, float(np.quantile(res_lo2[bm], adj_q)))
            extra_hi = max(0.0, float(np.quantile(res_hi2[bm], adj_q)))
            lead_adj[b_name] = {"extra_lo": round(extra_lo, 4), "extra_hi": round(extra_hi, 4)}
        else:
            lead_adj[b_name] = {"extra_lo": 0.0, "extra_hi": 0.0}

    return regimes, lead_adj


def apply_bundle_predict(bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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

    lead_adj = bundle.get("cqr_lead_adjustments") or {}
    leads = feat_df["lead_hours"].to_numpy(dtype=float)
    extra_lo = np.zeros(len(feat_df), dtype=float)
    extra_hi = np.zeros(len(feat_df), dtype=float)
    for b_name, lo_h, hi_h in LEAD_BUCKETS:
        if b_name not in lead_adj:
            continue
        bm = (leads >= lo_h) & (leads <= hi_h) if lo_h > 1.0 else (leads <= hi_h)
        extra_lo = np.where(bm, float(lead_adj[b_name].get("extra_lo", 0.0)), extra_lo)
        extra_hi = np.where(bm, float(lead_adj[b_name].get("extra_hi", 0.0)), extra_hi)

    q10 = np.clip(q10_raw - (k_lo + extra_lo) * spread, 0.0, q50)
    q90 = np.maximum(q50, q90_raw + (k_hi + extra_hi) * spread)
    return np.round(q50, 2), np.round(q10, 2), np.round(q90, 2)


def _slice_metrics(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {
            "n": 0,
            "raw_mae": None,
            "mos_mae": None,
            "mos_bias": None,
            "mos_rmse": None,
            "pi80_cov": None,
            "pi80_width": None,
        }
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


def _chronological_init_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split chronologically by unique `init_time_utc` cycles (70% train / 15% cal / 15% test)
    and embargo cross-boundary `valid_time_utc` overlap so multi-day runs never leak events
    into calibration or holdout test windows.
    """
    unique_inits = np.sort(df["init_time_utc"].unique())
    n_inits = len(unique_inits)
    if n_inits < 12:
        raise RuntimeError(f"Need at least 12 init cycles to split train/cal/test cleanly (got {n_inits}).")

    i_cal = max(1, int(n_inits * 0.70))
    i_test = max(i_cal + 1, int(n_inits * 0.85))
    cal_start_utc = pd.Timestamp(unique_inits[i_cal])
    test_start_utc = pd.Timestamp(unique_inits[i_test])

    train_raw = df[df["init_time_utc"] < cal_start_utc]
    cal_raw = df[(df["init_time_utc"] >= cal_start_utc) & (df["init_time_utc"] < test_start_utc)]
    test_df = df[df["init_time_utc"] >= test_start_utc].copy()

    train_emb = train_raw[train_raw["valid_time_utc"] < cal_start_utc]
    cal_emb = cal_raw[cal_raw["valid_time_utc"] < test_start_utc]

    train_df = train_emb.copy() if len(train_emb) >= max(500, int(0.4 * len(train_raw))) else train_raw.copy()
    cal_df = cal_emb.copy() if len(cal_emb) >= max(200, int(0.35 * len(cal_raw))) else cal_raw.copy()
    return train_df, cal_df, test_df


def _update_eval_report(model_dir: str, model_key: str, metrics: dict) -> None:
    path = Path(model_dir) / "eval_report.json"
    existing = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    models_map = existing.get("models") if isinstance(existing.get("models"), dict) else {}
    models_map[model_key.lower()] = metrics
    payload = {
        "latest_model_key": model_key.lower(),
        "models": models_map,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def train_mos_model(
    obs_df: pd.DataFrame,
    nwp_hist_df: pd.DataFrame,
    stations: list[dict],
    model_key: str,
    model_dir: str = "models",
) -> tuple[dict, dict]:
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    key = model_key.strip().lower()
    tag = f"{key.upper()}_TRAIN"
    t0 = time.monotonic()
    total_steps = 8

    print(f"[{tag}] Building true (init_time, lead_time) core physics features...", flush=True)
    nwp_feat = build_features(nwp_hist_df, stations, obs_df=obs_df, is_live=False)

    lead_counts = nwp_feat.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("count")
    lead_span = np.maximum(6.0, nwp_feat.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("max"))
    nwp_feat["init_lead_density"] = lead_counts / (lead_span / 24.0)

    sub = obs_df.copy()
    sub["hour_utc"] = pd.to_datetime(sub["obs_time_utc"], utc=True).dt.floor("h")
    sub["hour_obs_count"] = sub.groupby(["station_id", "hour_utc"])["obs_gust_mph"].transform("count")

    df = pd.merge(
        sub[["station_id", "obs_time_utc", "hour_utc", "obs_gust_mph", "hour_obs_count"]],
        nwp_feat,
        left_on=["station_id", "hour_utc"],
        right_on=["station_id", "valid_time_utc"],
        how="inner",
    )
    if df.empty:
        raise RuntimeError(f"[{tag}] Zero overlapping observation and NWP valid_time_utc rows.")

    # Stage-2 NWP-assisted QC (safe whether or not upper-air 700 hPa wind was pulled)
    frozen_low = (df["obs_gust_mph"] <= 1.0) & (df["nwp_gust_10m"] >= 25.0)
    aloft_low = (
        (df["nwp_wspd_700"] < 50.0) if "nwp_wspd_700" in df.columns else (df["nwp_speed_80m"] < 40.0)
    )
    unphys_high = (df["obs_gust_mph"] >= 95.0) & (df["nwp_gust_10m"] < 35.0) & aloft_low
    n_low, n_high = int(frozen_low.sum()), int(unphys_high.sum())
    df = df[~(frozen_low | unphys_high)].sort_values(["init_time_utc", "obs_time_utc"]).reset_index(drop=True)

    train_df, cal_df, test_df = _chronological_init_split(df)

    # Fit leak-free per-station wind anchors & station-adaptive High-Wind gates strictly on train_df
    station_anchors = _fit_station_wind_anchors(train_df)
    hw_gates = _fit_station_hw_gates(train_df)
    for split_df in (train_df, cal_df, test_df):
        split_df["wind_anchor_mph"] = apply_station_wind_anchors(split_df, station_anchors)

    active_cols = select_active_feature_cols(train_df)
    log_progress(
        tag,
        1,
        total_steps,
        t0,
        detail=(
            f"features={len(active_cols)} | train={len(train_df):,}, cal={len(cal_df):,}, test={len(test_df):,} "
            f"| qc_drop=({n_low},{n_high})"
        ),
    )
    print(f"[{tag}] Station anchors: {station_anchors['by_station']}", flush=True)
    print(f"[{tag}] Adaptive HW gates: {hw_gates['by_station']}", flush=True)

    X_tr = train_df[active_cols]
    y_res_tr = train_df["obs_gust_mph"].to_numpy(dtype=float) - train_df["wind_anchor_mph"].to_numpy(dtype=float)
    w_tr = _compute_weights(train_df, specialist=False)

    q50_m = _make_q_model(0.50, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)
    log_progress(tag, 2, total_steps, t0, detail="General q50 fitted")

    q10_m = _make_q_model(0.10, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)
    log_progress(tag, 3, total_steps, t0, detail="General q10 fitted")

    q90_m = _make_q_model(0.90, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)
    log_progress(tag, 4, total_steps, t0, detail="General q90 fitted")

    # Station-adaptive High-Wind Specialist training subset
    g_gate = hw_gates["global"]
    by_st_gate = hw_gates["by_station"]
    row_thresh = (
        train_df["station_id"]
        .map(lambda s: float(by_st_gate.get(str(s), g_gate)["train_thresh"]))
        .to_numpy(dtype=float)
    )
    hw_mask = train_df["wind_gate_signal_mph"].to_numpy(dtype=float) >= row_thresh
    hw_train = train_df.loc[hw_mask]

    hw_q50_m = hw_q10_m = hw_q90_m = None
    if len(hw_train) >= 400:
        X_hw = hw_train[active_cols]
        y_res_hw = hw_train["obs_gust_mph"].to_numpy(dtype=float) - hw_train["wind_anchor_mph"].to_numpy(dtype=float)
        w_hw = _compute_weights(hw_train, specialist=True)

        hw_q50_m = _make_q_model(0.55, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw)
        log_progress(tag, 5, total_steps, t0, detail=f"Specialist q55 fitted ({len(hw_train):,} rows)")

        hw_q10_m = _make_q_model(0.10, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw)
        log_progress(tag, 6, total_steps, t0, detail="Specialist q10 fitted")

        hw_q90_m = _make_q_model(0.90, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw)
        log_progress(tag, 7, total_steps, t0, detail="Specialist q90 fitted")
    else:
        log_progress(tag, 7, total_steps, t0, detail=f"Specialist skipped ({len(hw_train)} rows)")

    bundle = {
        "model_key": key,
        "version": "v7.1_noaa_zarr_core_parity",
        "cols": active_cols,
        "station_wind_anchors": station_anchors,
        "hw_gates": hw_gates,
        "q50_model": q50_m,
        "q10_model": q10_m,
        "q90_model": q90_m,
        "hw_q50_model": hw_q50_m,
        "hw_q10_model": hw_q10_m,
        "hw_q90_model": hw_q90_m,
    }

    q50_cal, q10_cal, q90_cal = _predict_raw_quantiles(bundle, cal_df)
    regimes, lead_adj = _fit_regime_and_lead_cqr(cal_df, q50_cal, q10_cal, q90_cal, alpha=0.20)
    bundle["cqr_scaled_regimes"] = regimes
    bundle["cqr_lead_adjustments"] = lead_adj

    p50, p10, p90 = apply_bundle_predict(bundle, test_df)
    test_df["pred_q50"] = p50
    test_df["pred_q10"] = p10
    test_df["pred_q90"] = p90

    overall = _slice_metrics(test_df)
    g25 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 25.0])
    g35 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 35.0])
    g45 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 45.0])

    by_lead = {}
    for b_name, lo_h, hi_h in LEAD_BUCKETS:
        sub_b = test_df[(test_df["lead_hours"] >= lo_h) & (test_df["lead_hours"] <= hi_h)]
        by_lead[b_name] = _slice_metrics(sub_b)

    top_gen = sorted(
        zip(active_cols, [int(v) for v in q50_m.feature_importances_]),
        key=lambda x: x[1],
        reverse=True,
    )[:20]
    top_hw = (
        sorted(
            zip(active_cols, [int(v) for v in hw_q50_m.feature_importances_]),
            key=lambda x: x[1],
            reverse=True,
        )[:20]
        if hw_q50_m is not None
        else []
    )

    metrics = {
        "model_key": key,
        "version": "v7.1_noaa_zarr_core_parity",
        "n_features": len(active_cols),
        "active_features": active_cols,
        "n_total_joined": int(len(df)),
        "n_inits_total": int(df["init_time_utc"].nunique()),
        "n_train": int(len(train_df)),
        "n_train_hw_specialist": int(len(hw_train)),
        "n_cal": int(len(cal_df)),
        "n_test": int(len(test_df)),
        "qc_stage2_dropped": {"frozen_low": n_low, "unphysical_high": n_high},
        "station_wind_anchors": station_anchors,
        "hw_gates": hw_gates,
        "overall": overall,
        "gust_ge_25": g25,
        "gust_ge_35": g35,
        "gust_ge_45": g45,
        "by_lead_bucket": by_lead,
        "by_station": {s["id"]: _slice_metrics(test_df[test_df["station_id"] == s["id"]]) for s in stations},
        "cqr_scaled_regimes": regimes,
        "cqr_lead_adjustments": lead_adj,
        "top_20_features_general_q50": [{"feature": f, "splits": c} for f, c in top_gen],
        "top_20_features_specialist_q55": [{"feature": f, "splits": c} for f, c in top_hw],
    }

    joblib.dump(bundle, Path(model_dir) / f"gust_mos_{key}.joblib")
    (Path(model_dir) / f"metrics_{key}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _update_eval_report(model_dir, key, metrics)

    log_progress(tag, 8, total_steps, t0, detail="CQR calibrated & eval report saved")
    print(
        f"[{key.upper()}] OVERALL MAE={overall['mos_mae']} (raw={overall['raw_mae']}) | "
        f"PI80={overall['pi80_cov']} (w={overall['pi80_width']} mph)",
        flush=True,
    )
    print(
        f"[{key.upper()}] GUST>=25 MAE={g25['mos_mae']} (PI80={g25['pi80_cov']}) | "
        f"GUST>=35 MAE={g35['mos_mae']} (n={g35['n']}, bias={g35['mos_bias']}, PI80={g35['pi80_cov']}) | "
        f"GUST>=45 MAE={g45['mos_mae']} (n={g45['n']}, PI80={g45['pi80_cov']})",
        flush=True,
    )
    lead_summary = " | ".join(
        f"{k}: MAE={v['mos_mae']} (raw={v['raw_mae']}, PI80={v['pi80_cov']}, n={v['n']})"
        for k, v in by_lead.items()
        if v["n"] > 0
    )
    print(f"[{key.upper()}] BY LEAD -> {lead_summary}", flush=True)
    return bundle, metrics