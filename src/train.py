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

MIN_STATION_TRAIN_ROWS = 5000

CQR_HIGH_WIND_THRESH = 20.0
CQR_STORM_WIND_THRESH = 30.0
CQR_EXTREME_WIND_THRESH = 42.0
CQR_MIN_SPREAD_MPH = 2.5

LEAD_BUCKETS = (
    ("1_6h", 1.0, 6.0),
    ("7_24h", 7.0, 24.0),
    ("25_48h", 25.0, 48.0),
    ("49_120h", 49.0, 120.0),
)

ANCHOR_COLS = ("nwp_gust_10m", "nwp_speed_80m", "nwp_gust_nbhd_max", "geo_wspd_mph")


def _make_q_model(alpha: float, specialist: bool = False) -> LGBMRegressor:
    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=380 if specialist else 340,
        learning_rate=0.045,
        num_leaves=63 if specialist else 47,
        min_child_samples=18 if specialist else 28,
        reg_lambda=2.0 if specialist else 1.5,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        max_bin=127,
        subsample_for_bin=50000,
        n_jobs=int(os.environ.get("LGBM_N_JOBS", "-1")),
        random_state=42,
        verbose=-1,
    )


def _extract_anchor_matrix(df: pd.DataFrame) -> np.ndarray:
    gust10 = pd.to_numeric(df["nwp_gust_10m"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    spd80 = (
        pd.to_numeric(df["nwp_speed_80m"], errors="coerce").fillna(pd.Series(gust10, index=df.index)).to_numpy(dtype=float)
        if "nwp_speed_80m" in df.columns
        else gust10
    )
    nbhd = (
        pd.to_numeric(df["nwp_gust_nbhd_max"], errors="coerce").fillna(pd.Series(gust10, index=df.index)).to_numpy(dtype=float)
        if "nwp_gust_nbhd_max" in df.columns
        else gust10
    )
    geo = (
        pd.to_numeric(df["geo_wspd_mph"], errors="coerce").fillna(pd.Series(spd80, index=df.index)).to_numpy(dtype=float)
        if "geo_wspd_mph" in df.columns
        else spd80
    )
    X = np.column_stack([gust10, spd80, nbhd, geo])
    return np.nan_to_num(X, nan=0.0, posinf=180.0, neginf=0.0)


def _fit_wind_anchor(train_df: pd.DataFrame) -> dict:
    """
    Fit a leak-free, non-negative-slope multi-predictor Ridge wind anchor strictly on `train_df`
    using high-wind-weighted sample weights so slopes track accurately into 40-80+ mph storms.
    """
    if len(train_df) < 50:
        return {"a": 0.0, "b_gust": 1.0, "b_spd80": 0.0, "b_nbhd": 0.0, "b_geo": 0.0}

    inv_cadence = 1.0 / np.maximum(1.0, train_df["hour_obs_count"].to_numpy(dtype=float))
    inv_density = 1.0 / np.maximum(1.0, train_df["init_lead_density"].to_numpy(dtype=float))
    y = train_df["obs_gust_mph"].to_numpy(dtype=float)

    # Upweight 25 / 40 / 60+ mph gusts so calm hours never flatten the high-wind slope
    w_tail = (
        1.0
        + 1.5 * np.clip((y - 22.0) / 18.0, 0.0, 2.5)
        + 2.5 * np.clip((y - 38.0) / 22.0, 0.0, 2.5) ** 1.5
    )
    sw = inv_cadence * inv_density * w_tail

    X = _extract_anchor_matrix(train_df)
    reg = Ridge(alpha=250.0, positive=True, fit_intercept=True)
    reg.fit(X, y, sample_weight=sw)
    return {
        "a": round(float(np.clip(reg.intercept_, -5.0, 20.0)), 4),
        "b_gust": round(float(max(0.0, reg.coef_[0])), 4),
        "b_spd80": round(float(max(0.0, reg.coef_[1])), 4),
        "b_nbhd": round(float(max(0.0, reg.coef_[2])), 4),
        "b_geo": round(float(max(0.0, reg.coef_[3])), 4),
    }


def _apply_wind_anchor(df: pd.DataFrame, anchor_cfg: dict) -> np.ndarray:
    X = _extract_anchor_matrix(df)
    coefs = np.array(
        [
            float(anchor_cfg.get("b_gust", 1.0)),
            float(anchor_cfg.get("b_spd80", 0.0)),
            float(anchor_cfg.get("b_nbhd", 0.0)),
            float(anchor_cfg.get("b_geo", 0.0)),
        ],
        dtype=float,
    )
    pred = float(anchor_cfg.get("a", 0.0)) + X @ coefs
    return np.clip(pred, 0.0, None)


def _fit_hw_gate(train_df: pd.DataFrame) -> dict:
    """
    Compute an adaptive High-Wind Specialist threshold strictly on `train_df`:
      - `train_thresh`: 60th pct of `wind_gate_signal_mph` (top ~40% windy regime)
      - `center`: 65th pct sigmoid blend midpoint
      - `scale`: adaptive transition width
    """
    sig = train_df["wind_gate_signal_mph"].to_numpy(dtype=float)
    if len(sig) < 50:
        return {"train_thresh": 15.0, "center": 17.0, "scale": 3.5}
    q60 = float(np.quantile(sig, 0.60))
    q65 = float(np.quantile(sig, 0.65))
    spread = float(np.quantile(sig, 0.85) - np.quantile(sig, 0.45))
    return {
        "train_thresh": round(float(np.clip(q60, 10.0, 26.0)), 2),
        "center": round(float(np.clip(q65, 11.0, 28.0)), 2),
        "scale": round(float(np.clip(spread / 3.0, 2.0, 5.5)), 2),
    }


def _compute_sigmoid_gate(df: pd.DataFrame, gate_cfg: dict) -> np.ndarray:
    sig = df["wind_gate_signal_mph"].to_numpy(dtype=float)
    center = float(gate_cfg.get("center", 18.0))
    scale = max(0.5, float(gate_cfg.get("scale", 3.5)))
    z = np.clip((sig - center) / scale, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _compute_weights(
    df: pd.DataFrame,
    specialist: bool = False,
    upper_tail: bool = False,
    balance_stations: bool = False,
) -> np.ndarray:
    """
    Sample weights combining:
      1. Sub-hourly cadence normalization + lead-stride density normalization.
      2. Optional per-station total mass equalization (for pooled fallback models).
      3. Medium/extended lead-time boost (`>= 6h`) so trees don't coast on short-range obs persistence.
      4. Strong multi-tier convex tail weighting across 20-75+ mph with extra surge above 35 & 50 mph.
    """
    inv_cadence = 1.0 / np.maximum(1.0, df["hour_obs_count"].to_numpy(dtype=float))
    inv_stride_density = 1.0 / np.maximum(1.0, df["init_lead_density"].to_numpy(dtype=float))
    base_w = inv_cadence * inv_stride_density

    if balance_stations and int(df["station_id"].nunique()) > 1:
        st_sums = pd.Series(base_w, index=df.index).groupby(df["station_id"]).transform("sum").to_numpy(dtype=float)
        n_st = max(1, int(df["station_id"].nunique()))
        base_w = (base_w / np.maximum(st_sums, 1e-9)) * (len(df) / n_st)

    lead_h = df["lead_hours"].to_numpy(dtype=float)
    lead_boost = np.where(
        lead_h < 6.0,
        0.65,
        1.0 + 0.40 * np.clip((lead_h - 6.0) / 36.0, 0.0, 1.0),
    )

    gust = df["obs_gust_mph"].to_numpy(dtype=float)
    t20 = np.clip((gust - 20.0) / 20.0, 0.0, 2.75)
    t35 = np.clip((gust - 35.0) / 20.0, 0.0, 2.25)
    t50 = np.clip((gust - 50.0) / 20.0, 0.0, 1.75)

    if specialist:
        if upper_tail:
            tail_boost = 1.0 + 3.5 * np.power(t20, 1.4) + 5.5 * np.power(t35, 1.6) + 7.0 * np.power(t50, 1.5)
        else:
            tail_boost = 1.0 + 3.0 * np.power(t20, 1.4) + 4.5 * np.power(t35, 1.6) + 5.5 * np.power(t50, 1.5)
    else:
        tail_boost = 1.0 + 2.2 * np.power(t20, 1.4) + 2.5 * np.power(t35, 1.5) + 2.5 * np.power(t50, 1.4)

    return base_w * lead_boost * tail_boost


def _predict_sub_raw_quantiles(sub_bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    work = feat_df.copy()
    anchor = _apply_wind_anchor(work, sub_bundle["wind_anchor"])
    work["wind_anchor_mph"] = anchor

    cols = sub_bundle["cols"]
    for c in cols:
        if c not in work.columns:
            work[c] = 0.0
    X = work[cols]

    q50_gen = np.clip(anchor + sub_bundle["q50_model"].predict(X), 0.0, None)
    q10_gen = np.clip(anchor + sub_bundle["q10_model"].predict(X), 0.0, None)
    q90_gen = np.clip(anchor + sub_bundle["q90_model"].predict(X), 0.0, None)

    if sub_bundle.get("hw_q50_model") is not None:
        gate = _compute_sigmoid_gate(work, sub_bundle["hw_gate"])
        q50_hw = np.clip(anchor + sub_bundle["hw_q50_model"].predict(X), 0.0, None)
        q10_hw = np.clip(anchor + sub_bundle["hw_q10_model"].predict(X), 0.0, None)
        q90_hw = np.clip(anchor + sub_bundle["hw_q90_model"].predict(X), 0.0, None)

        q50 = (1.0 - gate) * q50_gen + gate * q50_hw
        q10 = (1.0 - gate) * q10_gen + gate * q10_hw
        q90 = (1.0 - gate) * q90_gen + gate * q90_hw
    else:
        q50, q10, q90 = q50_gen, q10_gen, q90_gen

    q10 = np.minimum(q10, q50)
    q90 = np.maximum(q90, q50)
    return q50, q10, q90


def _fit_4tier_regime_and_lead_cqr(
    cal_df: pd.DataFrame,
    q50_cal: np.ndarray,
    q10_cal: np.ndarray,
    q90_cal: np.ndarray,
    alpha: float = 0.20,
) -> tuple[dict, dict]:
    """
    Fit 4-tier regime-conditioned (`low < 20`, `high 20-30`, `storm 30-42`, `extreme >= 42 mph`)
    spread-scaled asymmetric CQR plus non-negative lead-bucket adjustments:
      - `high`: enforces `k_hi >= 0.0`
      - `storm` & `extreme`: enforces BOTH `k_lo >= 0.0` and `k_hi >= 0.0` (never narrows storm bands)
    """
    y = cal_df["obs_gust_mph"].to_numpy(dtype=float)
    leads = cal_df["lead_hours"].to_numpy(dtype=float)
    spread = np.maximum(q90_cal - q10_cal, CQR_MIN_SPREAD_MPH)

    score_lo = (q10_cal - y) / spread
    score_hi = (y - q90_cal) / spread
    q_level = 1.0 - (alpha / 2.0)

    masks = {
        "low": q50_cal < CQR_HIGH_WIND_THRESH,
        "high": (q50_cal >= CQR_HIGH_WIND_THRESH) & (q50_cal < CQR_STORM_WIND_THRESH),
        "storm": (q50_cal >= CQR_STORM_WIND_THRESH) & (q50_cal < CQR_EXTREME_WIND_THRESH),
        "extreme": q50_cal >= CQR_EXTREME_WIND_THRESH,
    }
    min_samples = {"low": 25, "high": 25, "storm": 30, "extreme": 40}
    fallback_parent = {"low": None, "high": "low", "storm": "high", "extreme": "storm"}

    regimes: dict[str, dict[str, float | int]] = {}
    for name in ("low", "high", "storm", "extreme"):
        m = masks[name]
        n_reg = int(np.sum(m))
        if n_reg >= min_samples[name]:
            adj_q = min(0.995, q_level * (1.0 + 1.0 / n_reg))
            k_lo = float(np.quantile(score_lo[m], adj_q))
            k_hi = float(np.quantile(score_hi[m], adj_q))
        elif fallback_parent[name] is not None and fallback_parent[name] in regimes:
            parent = regimes[fallback_parent[name]]
            k_lo = float(parent["k_lo"])
            k_hi = float(parent["k_hi"])
        else:
            k_lo = float(np.quantile(score_lo, q_level)) if len(score_lo) else 0.0
            k_hi = float(np.quantile(score_hi, q_level)) if len(score_hi) else 0.0

        if name in {"high", "storm", "extreme"}:
            k_hi = max(0.0, k_hi)
        if name in {"storm", "extreme"}:
            k_lo = max(0.0, k_lo)

        regimes[name] = {
            "n_cal": n_reg,
            "k_lo": round(k_lo, 4),
            "k_hi": round(k_hi, 4),
        }

    is_ext = q50_cal >= CQR_EXTREME_WIND_THRESH
    is_storm = (q50_cal >= CQR_STORM_WIND_THRESH) & (~is_ext)
    is_high = (q50_cal >= CQR_HIGH_WIND_THRESH) & (~is_storm) & (~is_ext)

    k_lo_arr = np.where(
        is_ext,
        regimes["extreme"]["k_lo"],
        np.where(is_storm, regimes["storm"]["k_lo"], np.where(is_high, regimes["high"]["k_lo"], regimes["low"]["k_lo"])),
    )
    k_hi_arr = np.where(
        is_ext,
        regimes["extreme"]["k_hi"],
        np.where(is_storm, regimes["storm"]["k_hi"], np.where(is_high, regimes["high"]["k_hi"], regimes["low"]["k_hi"])),
    )

    q10_s1 = np.clip(q10_cal - k_lo_arr * spread, 0.0, q50_cal)
    q90_s1 = np.maximum(q50_cal, q90_cal + k_hi_arr * spread)

    res_lo2 = (q10_s1 - y) / spread
    res_hi2 = (y - q90_s1) / spread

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


def _predict_sub_bundle(sub_bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q50, q10_raw, q90_raw = _predict_sub_raw_quantiles(sub_bundle, feat_df)
    spread = np.maximum(q90_raw - q10_raw, CQR_MIN_SPREAD_MPH)
    regimes = sub_bundle["cqr_scaled_regimes"]

    is_ext = q50 >= CQR_EXTREME_WIND_THRESH
    is_storm = (q50 >= CQR_STORM_WIND_THRESH) & (~is_ext)
    is_high = (q50 >= CQR_HIGH_WIND_THRESH) & (~is_storm) & (~is_ext)

    ext_reg = regimes.get("extreme", regimes["storm"])
    k_lo = np.where(
        is_ext,
        float(ext_reg["k_lo"]),
        np.where(
            is_storm,
            float(regimes["storm"]["k_lo"]),
            np.where(is_high, float(regimes["high"]["k_lo"]), float(regimes["low"]["k_lo"])),
        ),
    )
    k_hi = np.where(
        is_ext,
        float(ext_reg["k_hi"]),
        np.where(
            is_storm,
            float(regimes["storm"]["k_hi"]),
            np.where(is_high, float(regimes["high"]["k_hi"]), float(regimes["low"]["k_hi"])),
        ),
    )

    lead_adj = sub_bundle.get("cqr_lead_adjustments") or {}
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


def apply_bundle_predict(bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Backwards-compatible bundle inference entrypoint for `export_web.py` and evaluation.
    Routes each station's rows to its dedicated sub-bundle (falling back cleanly to `pooled_model`).
    """
    n = len(feat_df)
    if n == 0:
        empty = np.array([], dtype=float)
        return empty, empty, empty

    if "models_by_station" not in bundle:
        return _predict_sub_bundle(bundle, feat_df)

    q50_out = np.zeros(n, dtype=float)
    q10_out = np.zeros(n, dtype=float)
    q90_out = np.zeros(n, dtype=float)

    st_map = bundle.get("models_by_station") or {}
    fallback = bundle.get("pooled_model")
    sids_arr = feat_df["station_id"].astype(str).to_numpy()

    for sid in np.unique(sids_arr):
        mask = sids_arr == sid
        sub_bundle = st_map.get(sid) or fallback
        if sub_bundle is None:
            raise RuntimeError(f"No trained model found for station '{sid}' and no pooled fallback available.")
        p50, p10, p90 = _predict_sub_bundle(sub_bundle, feat_df.loc[mask])
        q50_out[mask] = p50
        q10_out[mask] = p10
        q90_out[mask] = p90

    return q50_out, q10_out, q90_out


def _all_season_embargoed_split(
    df: pd.DataFrame,
    model_key: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    1. Hold out the final chronological 15% of unique `init_time_utc` cycles strictly untouched as `test_df`
       (embargoing any `valid_time_utc >= test_start_utc` from train/cal).
    2. Within the first 85% (`train_pool`), carve evenly spaced contiguous 6-day calibration blocks across
       all seasons (~16-18% of pool span) with full forecast-horizon (`48h` HRRR / `120h` GFS) valid-time
       and init-time embargoes separating every calibration block from `train_df` on both sides.
    """
    embargo_h = 48.0 if model_key == "hrrr" else 120.0
    embargo_td = pd.Timedelta(hours=embargo_h)
    pre_obs_guard = pd.Timedelta(hours=6)

    unique_inits = np.sort(df["init_time_utc"].unique())
    n_inits = len(unique_inits)
    if n_inits < 12:
        raise RuntimeError(f"Need at least 12 init cycles to split train/cal/test cleanly (got {n_inits}).")

    i_test = max(6, int(n_inits * 0.85))
    test_start_utc = pd.Timestamp(unique_inits[i_test])
    test_df = df[df["init_time_utc"] >= test_start_utc].copy()

    pool_raw = df[df["init_time_utc"] < test_start_utc]
    pool_emb = pool_raw[pool_raw["valid_time_utc"] < test_start_utc]
    pool = pool_emb.copy() if len(pool_emb) >= max(500, int(0.5 * len(pool_raw))) else pool_raw.copy()

    pool_min = pd.Timestamp(pool["init_time_utc"].min())
    pool_max = pd.Timestamp(pool["init_time_utc"].max())
    span_days = max(1.0, (pool_max - pool_min).total_seconds() / 86400.0)

    # Short pilot windows (< 45d): fall back to a single embargoed trailing calibration block
    if span_days < 45.0:
        pool_inits = np.sort(pool["init_time_utc"].unique())
        i_cal = max(1, int(len(pool_inits) * 0.80))
        cal_start = pd.Timestamp(pool_inits[i_cal])
        cal_df = pool[pool["init_time_utc"] >= cal_start].copy()
        tr_emb = pool[(pool["init_time_utc"] < cal_start) & (pool["valid_time_utc"] < cal_start - pre_obs_guard)]
        train_df = tr_emb.copy() if len(tr_emb) >= max(300, int(0.4 * len(pool))) else pool[pool["init_time_utc"] < cal_start].copy()
        meta = {
            "strategy": "single_block_short_window",
            "embargo_hours": embargo_h,
            "n_cal_blocks": 1,
            "test_start_utc": test_start_utc.isoformat(),
        }
        return train_df, cal_df, test_df, meta

    block_days = 6.0
    block_td = pd.Timedelta(days=block_days)
    # Target ~16-17% of the pool span in evenly spaced 6-day blocks (e.g., 8-9 blocks over ~310 days)
    n_blocks = max(2, min(10, int(round((span_days * 0.165) / block_days))))
    stratum_td = (pool_max - pool_min) / n_blocks

    blocks: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    for k in range(n_blocks):
        s_lo = pool_min + stratum_td * k
        s_hi = pool_min + stratum_td * (k + 1)
        mid = s_lo + (s_hi - s_lo) / 2
        b_start = max(pool_min + pd.Timedelta(days=2), mid - block_td / 2)
        b_end = min(pool_max - pd.Timedelta(hours=12), b_start + block_td)
        if b_end > b_start + pd.Timedelta(days=2):
            blocks.append((b_start, b_end))

    init_s = pool["init_time_utc"]
    valid_s = pool["valid_time_utc"]
    cal_mask = np.zeros(len(pool), dtype=bool)
    excl_train_mask = np.zeros(len(pool), dtype=bool)

    for b_start, b_end in blocks:
        in_cal_block = ((init_s >= b_start) & (init_s < b_end)).to_numpy()
        cal_mask |= in_cal_block

        # Exclude any train row whose init OR valid timestamp falls inside [b_start - 6h, b_end + embargo_td)
        # so zero valid hours or pre-init obs windows overlap between train and calibration.
        block_lo = b_start - pre_obs_guard
        block_hi = b_end + embargo_td
        bad_init = ((init_s >= b_start) & (init_s < block_hi)).to_numpy()
        bad_valid = ((valid_s >= block_lo) & (valid_s < block_hi)).to_numpy()
        excl_train_mask |= in_cal_block | bad_init | bad_valid

    cal_df = pool.loc[cal_mask].copy()
    train_df = pool.loc[~excl_train_mask].copy()
    n_embargoed = int(np.sum(excl_train_mask & (~cal_mask)))

    meta = {
        "strategy": "all_season_embargoed_blocks",
        "embargo_hours": embargo_h,
        "block_days": block_days,
        "n_cal_blocks": len(blocks),
        "n_embargoed_pool_rows": n_embargoed,
        "test_start_utc": test_start_utc.isoformat(),
    }
    return train_df, cal_df, test_df, meta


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


def _threshold_event_metrics(sub: pd.DataFrame, threshold_mph: float) -> dict:
    if sub.empty:
        return {
            "threshold_mph": threshold_mph,
            "n_obs_events": 0,
            "pred_q50": {"n_fc_events": 0, "pod": None, "far": None, "csi": None, "freq_bias": None},
            "pred_q90": {"n_fc_events": 0, "pod": None, "far": None, "csi": None, "freq_bias": None},
        }
    y = sub["obs_gust_mph"].to_numpy(dtype=float)
    obs_ev = y >= threshold_mph
    n_obs = int(np.sum(obs_ev))

    def _eval_pred(col: str) -> dict:
        fc_ev = sub[col].to_numpy(dtype=float) >= threshold_mph
        hits = int(np.sum(obs_ev & fc_ev))
        misses = int(np.sum(obs_ev & (~fc_ev)))
        fa = int(np.sum((~obs_ev) & fc_ev))
        n_fc = hits + fa
        denom_csi = hits + misses + fa
        return {
            "n_fc_events": n_fc,
            "pod": round(hits / n_obs, 3) if n_obs > 0 else None,
            "far": round(fa / n_fc, 3) if n_fc > 0 else (0.0 if n_obs > 0 else None),
            "csi": round(hits / denom_csi, 3) if denom_csi > 0 else None,
            "freq_bias": round(n_fc / n_obs, 3) if n_obs > 0 else None,
        }

    return {
        "threshold_mph": threshold_mph,
        "n_obs_events": n_obs,
        "pred_q50": _eval_pred("pred_q50"),
        "pred_q90": _eval_pred("pred_q90"),
    }


def _fit_single_sub_bundle(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    label: str,
    balance_stations: bool = False,
) -> tuple[dict, dict]:
    """Fit one complete General + High-Wind Specialist + 4-Tier CQR sub-bundle."""
    tr = train_df.copy()
    cal = cal_df.copy()

    anchor_cfg = _fit_wind_anchor(tr)
    hw_gate = _fit_hw_gate(tr)
    tr["wind_anchor_mph"] = _apply_wind_anchor(tr, anchor_cfg)
    cal["wind_anchor_mph"] = _apply_wind_anchor(cal, anchor_cfg)

    active_cols = select_active_feature_cols(tr)
    X_tr = tr[active_cols]
    y_res_tr = tr["obs_gust_mph"].to_numpy(dtype=float) - tr["wind_anchor_mph"].to_numpy(dtype=float)
    w_tr = _compute_weights(tr, specialist=False, upper_tail=False, balance_stations=balance_stations)

    q50_m = _make_q_model(0.50, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)
    q10_m = _make_q_model(0.10, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)
    q90_m = _make_q_model(0.90, specialist=False).fit(X_tr, y_res_tr, sample_weight=w_tr)

    hw_mask = tr["wind_gate_signal_mph"].to_numpy(dtype=float) >= float(hw_gate["train_thresh"])
    hw_train = tr.loc[hw_mask]
    hw_q50_m = hw_q10_m = hw_q90_m = None
    if len(hw_train) >= 400:
        X_hw = hw_train[active_cols]
        y_res_hw = hw_train["obs_gust_mph"].to_numpy(dtype=float) - hw_train["wind_anchor_mph"].to_numpy(dtype=float)
        w_hw_mid = _compute_weights(hw_train, specialist=True, upper_tail=False, balance_stations=balance_stations)
        w_hw_hi = _compute_weights(hw_train, specialist=True, upper_tail=True, balance_stations=balance_stations)

        hw_q50_m = _make_q_model(0.58, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw_mid)
        hw_q10_m = _make_q_model(0.10, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw_mid)
        hw_q90_m = _make_q_model(0.90, specialist=True).fit(X_hw, y_res_hw, sample_weight=w_hw_hi)

    sub_bundle = {
        "label": label,
        "cols": active_cols,
        "wind_anchor": anchor_cfg,
        "hw_gate": hw_gate,
        "q50_model": q50_m,
        "q10_model": q10_m,
        "q90_model": q90_m,
        "hw_q50_model": hw_q50_m,
        "hw_q10_model": hw_q10_m,
        "hw_q90_model": hw_q90_m,
    }

    q50_cal, q10_cal, q90_cal = _predict_sub_raw_quantiles(sub_bundle, cal)
    regimes, lead_adj = _fit_4tier_regime_and_lead_cqr(cal, q50_cal, q10_cal, q90_cal, alpha=0.20)
    sub_bundle["cqr_scaled_regimes"] = regimes
    sub_bundle["cqr_lead_adjustments"] = lead_adj

    top_gen = sorted(
        zip(active_cols, [int(v) for v in q50_m.feature_importances_]),
        key=lambda x: x[1],
        reverse=True,
    )[:15]
    top_hw = (
        sorted(
            zip(active_cols, [int(v) for v in hw_q50_m.feature_importances_]),
            key=lambda x: x[1],
            reverse=True,
        )[:15]
        if hw_q50_m is not None
        else []
    )

    info = {
        "n_features": len(active_cols),
        "n_train": int(len(tr)),
        "n_train_hw_specialist": int(len(hw_train)),
        "n_cal": int(len(cal)),
        "wind_anchor": anchor_cfg,
        "hw_gate": hw_gate,
        "cqr_scaled_regimes": regimes,
        "cqr_lead_adjustments": lead_adj,
        "top_15_general_q50": [{"feature": f, "splits": c} for f, c in top_gen],
        "top_15_specialist_q58": [{"feature": f, "splits": c} for f, c in top_hw],
    }
    return sub_bundle, info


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

    print(f"[{tag}] Building true (init_time, lead_time) core + synoptic physics features...", flush=True)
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

    # Stage-2 NWP-assisted QC
    frozen_low = (df["obs_gust_mph"] <= 1.0) & (df["nwp_gust_10m"] >= 25.0)
    aloft_low = (
        (df["nwp_wspd_700"] < 50.0) if "nwp_wspd_700" in df.columns else (df["nwp_speed_80m"] < 40.0)
    )
    unphys_high = (df["obs_gust_mph"] >= 95.0) & (df["nwp_gust_10m"] < 35.0) & aloft_low
    n_low, n_high = int(frozen_low.sum()), int(unphys_high.sum())
    df = df[~(frozen_low | unphys_high)].sort_values(["init_time_utc", "obs_time_utc"]).reset_index(drop=True)

    train_df, cal_df, test_df, split_meta = _all_season_embargoed_split(df, model_key=key)

    station_ids = [s["id"] for s in stations]
    qualifying_sids = [
        sid
        for sid in station_ids
        if int((train_df["station_id"] == sid).sum()) >= MIN_STATION_TRAIN_ROWS
        and int((cal_df["station_id"] == sid).sum()) >= 300
    ]
    need_pooled = len(qualifying_sids) < len(station_ids)
    total_steps = 1 + len(qualifying_sids) + (1 if need_pooled else 0) + 1
    step_done = 1

    log_progress(
        tag,
        step_done,
        total_steps,
        t0,
        detail=(
            f"split={split_meta['strategy']} ({split_meta['n_cal_blocks']} cal blocks) | "
            f"train={len(train_df):,}, cal={len(cal_df):,}, test={len(test_df):,} | qc_drop=({n_low},{n_high})"
        ),
    )

    models_by_station: dict[str, dict] = {}
    station_fit_info: dict[str, dict] = {}
    for sid in qualifying_sids:
        st_tr = train_df[train_df["station_id"] == sid]
        st_cal = cal_df[cal_df["station_id"] == sid]
        sub_b, sub_info = _fit_single_sub_bundle(st_tr, st_cal, label=sid, balance_stations=False)
        models_by_station[sid] = sub_b
        station_fit_info[sid] = sub_info
        step_done += 1
        log_progress(
            tag,
            step_done,
            total_steps,
            t0,
            detail=(
                f"{sid} fitted ({sub_info['n_features']} feats, tr={sub_info['n_train']:,}, "
                f"hw={sub_info['n_train_hw_specialist']:,}, cal={sub_info['n_cal']:,})"
            ),
        )
        print(
            f"[{tag}] {sid} anchor={sub_info['wind_anchor']} | hw_gate={sub_info['hw_gate']}",
            flush=True,
        )

    pooled_model = None
    pooled_info = None
    if need_pooled:
        pooled_model, pooled_info = _fit_single_sub_bundle(train_df, cal_df, label="POOLED", balance_stations=True)
        step_done += 1
        log_progress(
            tag,
            step_done,
            total_steps,
            t0,
            detail=f"POOLED fallback fitted ({pooled_info['n_features']} feats, tr={pooled_info['n_train']:,})",
        )

    bundle = {
        "model_key": key,
        "version": "v8_noaa_zarr_per_station_synoptic",
        "models_by_station": models_by_station,
        "pooled_model": pooled_model,
    }

    p50, p10, p90 = apply_bundle_predict(bundle, test_df)
    test_df["pred_q50"] = p50
    test_df["pred_q10"] = p10
    test_df["pred_q90"] = p90

    overall = _slice_metrics(test_df)
    g25 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 25.0])
    g35 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 35.0])
    g40 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 40.0])
    g45 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 45.0])
    g60 = _slice_metrics(test_df[test_df["obs_gust_mph"] >= 60.0])

    by_lead = {}
    for b_name, lo_h, hi_h in LEAD_BUCKETS:
        sub_b = test_df[(test_df["lead_hours"] >= lo_h) & (test_df["lead_hours"] <= hi_h)]
        by_lead[b_name] = _slice_metrics(sub_b)

    by_station = {}
    for s in stations:
        sid = s["id"]
        sub_s = test_df[test_df["station_id"] == sid]
        st_m = _slice_metrics(sub_s)
        st_m["model_mode"] = "dedicated" if sid in models_by_station else "pooled_fallback"
        st_m["gust_ge_40"] = _slice_metrics(sub_s[sub_s["obs_gust_mph"] >= 40.0])
        st_m["gust_ge_60"] = _slice_metrics(sub_s[sub_s["obs_gust_mph"] >= 60.0])
        st_m["threshold_events"] = {
            "ge_40": _threshold_event_metrics(sub_s, 40.0),
            "ge_60": _threshold_event_metrics(sub_s, 60.0),
        }
        by_station[sid] = st_m

    threshold_events = {
        "ge_40": _threshold_event_metrics(test_df, 40.0),
        "ge_60": _threshold_event_metrics(test_df, 60.0),
    }

    metrics = {
        "model_key": key,
        "version": "v8_noaa_zarr_per_station_synoptic",
        "dedicated_stations": qualifying_sids,
        "has_pooled_fallback": bool(pooled_model is not None),
        "n_total_joined": int(len(df)),
        "n_inits_total": int(df["init_time_utc"].nunique()),
        "n_train": int(len(train_df)),
        "n_cal": int(len(cal_df)),
        "n_test": int(len(test_df)),
        "split_meta": split_meta,
        "qc_stage2_dropped": {"frozen_low": n_low, "unphysical_high": n_high},
        "overall": overall,
        "gust_ge_25": g25,
        "gust_ge_35": g35,
        "gust_ge_40": g40,
        "gust_ge_45": g45,
        "gust_ge_60": g60,
        "threshold_events": threshold_events,
        "by_lead_bucket": by_lead,
        "by_station": by_station,
        "station_models_summary": station_fit_info,
        "pooled_model_summary": pooled_info,
    }

    joblib.dump(bundle, Path(model_dir) / f"gust_mos_{key}.joblib")
    (Path(model_dir) / f"metrics_{key}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _update_eval_report(model_dir, key, metrics)

    step_done += 1
    log_progress(tag, step_done, total_steps, t0, detail="Evaluation & bundles saved")
    print(
        f"[{key.upper()}] OVERALL MAE={overall['mos_mae']} (raw={overall['raw_mae']}) | "
        f"bias={overall['mos_bias']} | PI80={overall['pi80_cov']} (w={overall['pi80_width']} mph)",
        flush=True,
    )
    print(
        f"[{key.upper()}] GUST>=40 MAE={g40['mos_mae']} (raw={g40['raw_mae']}, bias={g40['mos_bias']}, "
        f"PI80={g40['pi80_cov']}, n={g40['n']}) | "
        f"GUST>=60 MAE={g60['mos_mae']} (raw={g60['raw_mae']}, bias={g60['mos_bias']}, "
        f"PI80={g60['pi80_cov']}, n={g60['n']})",
        flush=True,
    )
    ev40 = threshold_events["ge_40"]
    ev60 = threshold_events["ge_60"]
    print(
        f"[{key.upper()}] EVENTS >=40 (n={ev40['n_obs_events']}): q50 POD={ev40['pred_q50']['pod']}/FAR={ev40['pred_q50']['far']}/CSI={ev40['pred_q50']['csi']} "
        f"| q90 POD={ev40['pred_q90']['pod']}/FAR={ev40['pred_q90']['far']} | "
        f">=60 (n={ev60['n_obs_events']}): q50 POD={ev60['pred_q50']['pod']}/FAR={ev60['pred_q50']['far']} "
        f"| q90 POD={ev60['pred_q90']['pod']}/FAR={ev60['pred_q90']['far']}",
        flush=True,
    )
    lead_summary = " | ".join(
        f"{k}: MAE={v['mos_mae']} (raw={v['raw_mae']}, PI80={v['pi80_cov']}, n={v['n']})"
        for k, v in by_lead.items()
        if v["n"] > 0
    )
    print(f"[{key.upper()}] BY LEAD -> {lead_summary}", flush=True)
    return bundle, metrics