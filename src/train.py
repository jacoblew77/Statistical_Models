import json
import math
import os
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from features import build_features, select_active_feature_cols
from progress import log_progress

MIN_STATION_TRAIN_ROWS = 5000
EXTREME_SITE_P98_MPH = 38.0  # Guarantees ASBTP (~42-45 mph p98) activates while ASBLS (~30) & KFLG (~27) stay moderate

CQR_HIGH_WIND_THRESH = 20.0
CQR_STORM_WIND_THRESH = 30.0
CQR_EXTREME_WIND_THRESH = 42.0
CQR_MIN_SPREAD_MPH = 2.5
CQR_MAX_MULT_LOW_HIGH = 1.25
CQR_MAX_MULT_STORM_EXTREME = 1.50
CQR_MAX_LEAD_EXTRA = 0.25

LEAD_BUCKETS = (
    ("1_6h", 1.0, 6.0),
    ("7_24h", 7.0, 24.0),
    ("25_48h", 25.0, 48.0),
    ("49_120h", 49.0, 120.0),
)

ANCHOR_KEYS = (
    "b_gust",
    "b_nbhd",
    "b_spd80",
    "b_geo",
    "b_snd_crest_max",
    "b_crest_nne",
    "b_crest_sw",
    "b_crest_nw",
    "b_snd_gust",
    "b_wave_boost",
)

TAIL_HUBER_KEYS = (
    "b_gust",
    "b_nbhd",
    "b_spd80",
    "b_geo",
    "b_snd_crest_max",
    "b_crest_nne",
    "b_crest_sw",
    "b_crest_nw",
    "b_snd_gust",
    "b_wave_boost",
    "b_slab_crest",
    "b_post_frontal",
)


def _make_q_model(alpha: float, specialist: bool = False, is_extreme_site: bool = False) -> LGBMRegressor:
    if specialist and is_extreme_site:
        n_est = 420
        n_leaves = 79
        min_child = 10
        reg_lam = 1.5
    elif specialist:
        n_est = 380
        n_leaves = 63
        min_child = 18
        reg_lam = 2.0
    else:
        n_est = 340
        n_leaves = 47
        min_child = 28
        reg_lam = 1.5

    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=n_est,
        learning_rate=0.045,
        num_leaves=n_leaves,
        min_child_samples=min_child,
        reg_lambda=reg_lam,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        max_bin=127,
        subsample_for_bin=50000,
        n_jobs=int(os.environ.get("LGBM_N_JOBS", "-1")),
        random_state=42,
        verbose=-1,
    )


def _make_exceedance_clf() -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        n_estimators=260,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=25,
        reg_lambda=2.5,
        colsample_bytree=0.75,
        subsample=0.85,
        subsample_freq=1,
        max_bin=127,
        n_jobs=int(os.environ.get("LGBM_N_JOBS", "-1")),
        random_state=42,
        verbose=-1,
    )


def _safe_series(df: pd.DataFrame, col: str, fallback: np.ndarray | float) -> np.ndarray:
    if col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        if isinstance(fallback, np.ndarray):
            return s.fillna(pd.Series(fallback, index=df.index)).to_numpy(dtype=float)
        return s.fillna(float(fallback)).to_numpy(dtype=float)
    if isinstance(fallback, np.ndarray):
        return fallback.copy()
    return np.full(len(df), float(fallback), dtype=float)


def _extract_anchor_matrix(df: pd.DataFrame) -> np.ndarray:
    gust10 = _safe_series(df, "nwp_gust_10m", 0.0)
    nbhd = _safe_series(df, "nwp_gust_nbhd_max", gust10)
    spd80 = _safe_series(df, "nwp_speed_80m", gust10)
    geo = _safe_series(df, "geo_wspd_mph", spd80)
    snd_crest_max = _safe_series(df, "snd_max_wspd_3200_4400m", _safe_series(df, "snd_wspd_3850m", 0.0))
    crest_nne = _safe_series(df, "snd_crest_nne_mph", np.maximum(0.0, _safe_series(df, "snd_u_ne_3850m", 0.0)))
    crest_sw = _safe_series(df, "snd_crest_sw_mph", 0.0)
    crest_nw = _safe_series(df, "snd_crest_nw_mph", 0.0)
    snd_gust = _safe_series(df, "snd_bufkit_gust_mph", 0.0)
    wave_boost = np.clip(_safe_series(df, "snd_any_wave_amp_idx", 0.0) / 15.0, 0.0, 40.0)

    X = np.column_stack(
        [gust10, nbhd, spd80, geo, snd_crest_max, crest_nne, crest_sw, crest_nw, snd_gust, wave_boost]
    )
    return np.nan_to_num(X, nan=0.0, posinf=180.0, neginf=0.0)


def _extract_tail_matrix(df: pd.DataFrame) -> np.ndarray:
    base = _extract_anchor_matrix(df)
    slab_crest = np.clip(_safe_series(df, "snd_slab_at_crest_score", _safe_series(df, "snd_inv_at_crest_score", 0.0)), 0.0, 35.0)
    post_frontal = np.clip(_safe_series(df, "post_frontal_wave_idx", 0.0) / 50.0, 0.0, 40.0)
    X = np.column_stack([base, slab_crest, post_frontal])
    return np.nan_to_num(X, nan=0.0, posinf=180.0, neginf=0.0)


def _regime_bin_weights(
    y: np.ndarray,
    base_w: np.ndarray,
    edges: tuple[float, ...],
    power: float = 1.0,
    max_ratio: float = 25.0,
) -> np.ndarray:
    """
    Compute regime-bin-equalized multipliers across observed gust bins so rare 60-85 mph storms
    aren't drowned out by 15-30 mph breezes during anchor, specialist, and tail-corrector fits.
    """
    bins = np.digitize(y, bins=np.asarray(edges, dtype=float), right=False)
    n_bins = len(edges) + 1
    mass = np.zeros(n_bins, dtype=float)
    for b in range(n_bins):
        m = bins == b
        if np.any(m):
            mass[b] = float(np.sum(base_w[m]))

    pos_mass = mass[mass > 0.0]
    if len(pos_mass) == 0:
        return np.ones(len(y), dtype=float)
    ref_mass = float(np.max(pos_mass))

    bin_mult = np.ones(n_bins, dtype=float)
    for b in range(n_bins):
        if mass[b] > 0.0:
            raw_ratio = ref_mass / mass[b]
            bin_mult[b] = float(np.clip(raw_ratio ** power, 1.0, max_ratio))

    return bin_mult[bins]


def _fit_wind_anchor(train_df: pd.DataFrame, is_extreme_site: bool) -> dict:
    """
    Fit a leak-free, non-negative-slope 10-predictor Ridge wind anchor strictly on `train_df`.
    On extreme ridge sites (ASBTP), uses 15-mph bin-equalized weights (capped at 25x) so the
    anchor slope tracks accurately into 60-85 mph storms instead of flattening out.
    """
    default_cfg = {"a": 0.0, **{k: (1.0 if k == "b_gust" else 0.0) for k in ANCHOR_KEYS}}
    if len(train_df) < 50:
        return default_cfg

    inv_cadence = 1.0 / np.maximum(1.0, train_df["hour_obs_count"].to_numpy(dtype=float))
    inv_density = 1.0 / np.maximum(1.0, train_df["init_lead_density"].to_numpy(dtype=float))
    base_w = inv_cadence * inv_density
    y = train_df["obs_gust_mph"].to_numpy(dtype=float)

    if is_extreme_site:
        bin_w = _regime_bin_weights(y, base_w, edges=(15.0, 30.0, 45.0, 60.0), power=1.0, max_ratio=25.0)
        sw = base_w * bin_w
    else:
        w_tail = 1.0 + 0.6 * np.clip((y - 20.0) / 20.0, 0.0, 1.5)
        sw = base_w * w_tail

    X = _extract_anchor_matrix(train_df)
    reg = Ridge(alpha=300.0, positive=True, fit_intercept=True)
    reg.fit(X, y, sample_weight=sw)

    out = {"a": round(float(np.clip(reg.intercept_, -5.0, 18.0)), 4)}
    for k, val in zip(ANCHOR_KEYS, reg.coef_):
        out[k] = round(float(max(0.0, val)), 4)
    return out


def _apply_wind_anchor(df: pd.DataFrame, anchor_cfg: dict) -> np.ndarray:
    X = _extract_anchor_matrix(df)
    coefs = np.array([float(anchor_cfg.get(k, 0.0)) for k in ANCHOR_KEYS], dtype=float)
    pred = float(anchor_cfg.get("a", 0.0)) + X @ coefs
    return np.clip(pred, 0.0, None)


def _fit_tail_extrapolator(train_df: pd.DataFrame) -> dict | None:
    """
    For extreme ridge stations (ASBTP), fit a symmetric median-like HuberRegressor (epsilon=1.35)
    on the top 12% wind-gate rows (`sig >= q88`) using regime-balanced weights so `q50` extrapolates
    cleanly to a 75-80 mph centerline during extreme mountain waves without one-sided upward bias.
    """
    sig = train_df["wind_gate_signal_mph"].to_numpy(dtype=float)
    if len(sig) < 1000:
        return None

    q88_gate = float(np.quantile(sig, 0.88))
    q94_gate = float(np.quantile(sig, 0.94))
    top_mask = sig >= q88_gate
    sub = train_df.loc[top_mask]
    if len(sub) < 250:
        return None

    inv_cadence = 1.0 / np.maximum(1.0, sub["hour_obs_count"].to_numpy(dtype=float))
    inv_density = 1.0 / np.maximum(1.0, sub["init_lead_density"].to_numpy(dtype=float))
    base_w = inv_cadence * inv_density
    y = sub["obs_gust_mph"].to_numpy(dtype=float)

    bin_w = _regime_bin_weights(y, base_w, edges=(25.0, 40.0, 55.0, 70.0), power=0.75, max_ratio=18.0)
    sw = base_w * bin_w

    X = _extract_tail_matrix(sub)
    scaler = StandardScaler()
    X_sc = scaler.fit_transform(X)
    safe_scale = np.where(scaler.scale_ > 1e-8, scaler.scale_, 1.0)

    huber = HuberRegressor(epsilon=1.35, alpha=15.0, max_iter=500)
    huber.fit(X_sc, y, sample_weight=sw)

    # Convert back to raw feature units so inference is pure matrix math and 100% JSON-serializable
    raw_coefs = huber.coef_ / safe_scale
    raw_intercept = float(huber.intercept_ - np.sum(huber.coef_ * scaler.mean_ / safe_scale))

    scale = max(2.5, (q94_gate - q88_gate) * 0.85)
    cfg = {
        "model_type": "huber_symmetric_centerline",
        "gate_q88": round(q88_gate, 2),
        "blend_center": round(q94_gate, 2),
        "blend_scale": round(scale, 2),
        "max_weight": 0.55,
        "n_fit_rows": int(len(sub)),
        "a": round(raw_intercept, 4),
    }
    for k, val in zip(TAIL_HUBER_KEYS, raw_coefs):
        cfg[k] = round(float(val), 4)
    return cfg


def _apply_tail_extrapolator(
    df: pd.DataFrame,
    tail_cfg: dict | None,
    q50: np.ndarray,
    q10: np.ndarray,
    q90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not tail_cfg:
        return q50, q10, q90

    sig = df["wind_gate_signal_mph"].to_numpy(dtype=float)
    center = float(tail_cfg["blend_center"])
    scale = max(1.0, float(tail_cfg["blend_scale"]))
    max_w = float(tail_cfg.get("max_weight", 0.55))
    floor_gate = float(tail_cfg.get("gate_q88", tail_cfg.get("gate_q90", center)))

    z = np.clip((sig - center) / scale, -20.0, 20.0)
    w = max_w / (1.0 + np.exp(-z))
    w = np.where(sig >= floor_gate, w, 0.0)

    X = _extract_tail_matrix(df)
    coefs = np.array([float(tail_cfg.get(k, 0.0)) for k in TAIL_HUBER_KEYS], dtype=float)
    lin_pred = np.clip(float(tail_cfg["a"]) + X @ coefs, 0.0, 120.0)

    # Symmetric centerline blend (no one-sided np.maximum bias); shift q10 & q90 with the centerline
    q50_new = np.clip((1.0 - w) * q50 + w * lin_pred, 0.0, 120.0)
    delta = q50_new - q50
    q10_new = np.clip(q10 + delta, 0.0, q50_new)
    q90_new = np.maximum(q50_new, q90 + delta)
    return q50_new, q10_new, q90_new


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
        "train_thresh": round(float(np.clip(q60, 10.0, 34.0)), 2),
        "center": round(float(np.clip(q65, 11.0, 36.0)), 2),
        "scale": round(float(np.clip(spread / 3.0, 2.0, 6.0)), 2),
    }


def _compute_sigmoid_gate(df: pd.DataFrame, gate_cfg: dict) -> np.ndarray:
    sig = df["wind_gate_signal_mph"].to_numpy(dtype=float)
    center = float(gate_cfg.get("center", 18.0))
    scale = max(0.5, float(gate_cfg.get("scale", 3.5)))
    z = np.clip((sig - center) / scale, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def _compute_weights(
    df: pd.DataFrame,
    is_extreme_site: bool = True,
    specialist: bool = False,
    upper_tail: bool = False,
    balance_stations: bool = False,
) -> np.ndarray:
    """
    Station-climatology-adaptive sample weights:
      - Extreme ridge sites (ASBTP): sqrt-inverse wind-bin balanced weights across
        [<25, 25-40, 40-55, 55-70, >=70 mph] (up to 18x on specialist) so 70-85 mph
        mountain-wave hours form pure high-wind leaves without diluting moderate regimes.
      - Moderate/sheltered sites (ASBLS, KFLG): restrained tail weights keeping bias near zero.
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
    if is_extreme_site:
        if specialist:
            max_r = 22.0 if upper_tail else 18.0
            pwr = 0.58 if upper_tail else 0.50
            tail_boost = _regime_bin_weights(
                gust,
                base_w * lead_boost,
                edges=(25.0, 40.0, 55.0, 70.0),
                power=pwr,
                max_ratio=max_r,
            )
        else:
            tail_boost = _regime_bin_weights(
                gust,
                base_w * lead_boost,
                edges=(20.0, 35.0, 50.0, 65.0),
                power=0.38,
                max_ratio=8.0,
            )
    else:
        t20 = np.clip((gust - 20.0) / 20.0, 0.0, 2.0)
        t35 = np.clip((gust - 35.0) / 20.0, 0.0, 1.5)
        if specialist:
            if upper_tail:
                tail_boost = 1.0 + 1.2 * np.power(t20, 1.3) + 1.6 * np.power(t35, 1.4)
            else:
                tail_boost = 1.0 + 0.8 * np.power(t20, 1.3) + 1.1 * np.power(t35, 1.4)
        else:
            tail_boost = 1.0 + 0.5 * np.power(t20, 1.3) + 0.6 * np.power(t35, 1.4)

    return base_w * lead_boost * tail_boost


def _weighted_quantile(values: np.ndarray, q: float, weights: np.ndarray) -> float:
    """Compute exact weighted quantile for winter-aware CQR & median bias de-centering."""
    if len(values) == 0:
        return 0.0
    q_c = float(np.clip(q, 0.0, 1.0))
    w = np.asarray(weights, dtype=float)
    v = np.asarray(values, dtype=float)
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0.0)
    if not np.any(ok):
        return float(np.quantile(v[np.isfinite(v)], q_c)) if np.any(np.isfinite(v)) else 0.0
    v = v[ok]
    w = w[ok]
    order = np.argsort(v)
    v = v[order]
    w = w[order]
    cum_w = np.cumsum(w)
    total_w = float(cum_w[-1])
    if total_w <= 0.0:
        return float(np.quantile(v, q_c))
    probs = (cum_w - 0.5 * w) / total_w
    return float(np.interp(q_c, probs, v))


def _fit_median_bias_offsets(cal_df: pd.DataFrame, q50_cal: np.ndarray) -> dict:
    """
    For moderate/sheltered stations (ASBLS, KFLG), fit a small regime-conditioned median bias
    de-centering offset strictly on `cal_df` (`low < 20 mph` vs `high >= 20 mph`) so overall
    bias stays centered near 0.0 mph instead of drifting +2.8 mph high.
    """
    y = cal_df["obs_gust_mph"].to_numpy(dtype=float)
    inv_cad = 1.0 / np.maximum(1.0, cal_df["hour_obs_count"].to_numpy(dtype=float))
    inv_den = 1.0 / np.maximum(1.0, cal_df["init_lead_density"].to_numpy(dtype=float))
    w = inv_cad * inv_den
    err = y - q50_cal  # Positive => under-predicting, negative => over-predicting

    low_m = q50_cal < CQR_HIGH_WIND_THRESH
    high_m = ~low_m

    low_off = float(np.clip(_weighted_quantile(err[low_m], 0.50, w[low_m]), -4.5, 4.5)) if int(np.sum(low_m)) >= 100 else 0.0
    high_off = float(np.clip(_weighted_quantile(err[high_m], 0.50, w[high_m]), -4.5, 4.5)) if int(np.sum(high_m)) >= 100 else low_off
    return {
        "low_offset_mph": round(low_off, 3),
        "high_offset_mph": round(high_off, 3),
    }


def _apply_median_bias_offsets(
    bias_cfg: dict | None,
    q50: np.ndarray,
    q10: np.ndarray,
    q90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not bias_cfg:
        return q50, q10, q90
    low_off = float(bias_cfg.get("low_offset_mph", 0.0))
    high_off = float(bias_cfg.get("high_offset_mph", 0.0))
    off = np.where(q50 < CQR_HIGH_WIND_THRESH, low_off, high_off)
    q50_c = np.clip(q50 + off, 0.0, 120.0)
    q10_c = np.clip(q10 + off, 0.0, q50_c)
    q90_c = np.maximum(q50_c, q90 + off)
    return q50_c, q10_c, q90_c


def _predict_sub_raw_quantiles(sub_bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    work = feat_df.copy()
    anchor = _apply_wind_anchor(work, sub_bundle["wind_anchor"])
    work["wind_anchor_mph"] = anchor

    cols = sub_bundle["cols"]
    missing_cols = {c: 0.0 for c in cols if c not in work.columns}
    if missing_cols:
        work = pd.concat([work, pd.DataFrame(missing_cols, index=work.index)], axis=1)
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

    if sub_bundle.get("tail_extrapolator") is not None:
        q50, q10, q90 = _apply_tail_extrapolator(work, sub_bundle["tail_extrapolator"], q50, q10, q90)

    if sub_bundle.get("median_bias_offsets") is not None:
        q50, q10, q90 = _apply_median_bias_offsets(sub_bundle["median_bias_offsets"], q50, q10, q90)

    q10 = np.minimum(q10, q50)
    q90 = np.maximum(q90, q50)
    return q50, q10, q90


def _effective_cqr_spread(q50: np.ndarray, q10: np.ndarray, q90: np.ndarray, is_extreme_site: bool) -> np.ndarray:
    """
    Ensure natural sub-hourly mountain-wave oscillation floor on ridge sites (`max(2.5, 0.22 * q50)`)
    so `q10-q90` wraps the ±9 to ±12 mph intra-hour waviness around 60-85 mph centerlines.
    """
    raw_spread = np.maximum(0.0, q90 - q10)
    if is_extreme_site:
        min_spread = np.maximum(CQR_MIN_SPREAD_MPH, 0.22 * q50)
    else:
        min_spread = np.maximum(CQR_MIN_SPREAD_MPH, 0.10 * q50)
    return np.maximum(raw_spread, min_spread)


def _fit_4tier_regime_and_lead_cqr(
    cal_df: pd.DataFrame,
    q50_cal: np.ndarray,
    q10_cal: np.ndarray,
    q90_cal: np.ndarray,
    is_extreme_site: bool = False,
) -> tuple[dict, dict]:
    """
    Winter-weighted, regime-capped 4-tier CQR (`low < 20`, `high 20-30`, `storm 30-42`, `extreme >= 42`):
      - Upweights Nov-Apr winter calibration blocks (1.6x) vs quiet Jul-Sep blocks (0.7x).
      - Uses regime-aware target coverage (`alpha = 0.16` in storm/extreme, `0.18` in low/high).
      - Dynamic spread floor (`0.22 * q50` on extreme ridge sites) + `1.50` cap in storm/extreme
        (keeping `1.25` cap in low/high) so PI80 wraps turbulent mountain waves without quiet spikes.
    """
    y = cal_df["obs_gust_mph"].to_numpy(dtype=float)
    leads = cal_df["lead_hours"].to_numpy(dtype=float)
    months = pd.to_datetime(cal_df["valid_time_utc"], utc=True).dt.month.to_numpy(dtype=int)
    spread = _effective_cqr_spread(q50_cal, q10_cal, q90_cal, is_extreme_site=is_extreme_site)

    inv_cad = 1.0 / np.maximum(1.0, cal_df["hour_obs_count"].to_numpy(dtype=float))
    inv_den = 1.0 / np.maximum(1.0, cal_df["init_lead_density"].to_numpy(dtype=float))
    season_w = np.where(
        np.isin(months, [11, 12, 1, 2, 3, 4]),
        1.6,
        np.where(np.isin(months, [7, 8, 9]), 0.7, 1.0),
    )
    cal_w = inv_cad * inv_den * season_w

    score_lo = (q10_cal - y) / spread
    score_hi = (y - q90_cal) / spread

    masks = {
        "low": q50_cal < CQR_HIGH_WIND_THRESH,
        "high": (q50_cal >= CQR_HIGH_WIND_THRESH) & (q50_cal < CQR_STORM_WIND_THRESH),
        "storm": (q50_cal >= CQR_STORM_WIND_THRESH) & (q50_cal < CQR_EXTREME_WIND_THRESH),
        "extreme": q50_cal >= CQR_EXTREME_WIND_THRESH,
    }
    regime_alphas = {"low": 0.18, "high": 0.18, "storm": 0.16, "extreme": 0.16}
    min_samples = {"low": 25, "high": 25, "storm": 30, "extreme": 35}
    fallback_parent = {"low": None, "high": "low", "storm": "high", "extreme": "storm"}

    regimes: dict[str, dict[str, float | int]] = {}
    for name in ("low", "high", "storm", "extreme"):
        m = masks[name]
        n_reg = int(np.sum(m))
        q_level = 1.0 - (regime_alphas[name] / 2.0)
        cap = CQR_MAX_MULT_STORM_EXTREME if name in {"storm", "extreme"} else CQR_MAX_MULT_LOW_HIGH

        if n_reg >= min_samples[name]:
            adj_q = min(0.99, q_level * (1.0 + 1.0 / max(10, n_reg)))
            k_lo = _weighted_quantile(score_lo[m], adj_q, cal_w[m])
            k_hi = _weighted_quantile(score_hi[m], adj_q, cal_w[m])
        elif fallback_parent[name] is not None and fallback_parent[name] in regimes:
            parent = regimes[fallback_parent[name]]
            k_lo = float(parent["k_lo"])
            k_hi = float(parent["k_hi"])
        else:
            k_lo = _weighted_quantile(score_lo, q_level, cal_w)
            k_hi = _weighted_quantile(score_hi, q_level, cal_w)

        if name in {"high", "storm", "extreme"}:
            k_hi = max(0.0, k_hi)
        if name in {"storm", "extreme"}:
            k_lo = max(0.0, k_lo)

        k_lo = float(np.clip(k_lo, -0.35, cap))
        k_hi = float(np.clip(k_hi, -0.25 if name == "low" else 0.0, cap))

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
    q_lead = 1.0 - (0.18 / 2.0)
    for b_name, lo_h, hi_h in LEAD_BUCKETS:
        bm = (leads >= lo_h) & (leads <= hi_h) if lo_h > 1.0 else (leads <= hi_h)
        nb = int(np.sum(bm))
        if nb >= 80 and lo_h >= 7.0:
            adj_q = min(0.99, q_lead * (1.0 + 1.0 / nb))
            extra_lo = float(np.clip(_weighted_quantile(res_lo2[bm], adj_q, cal_w[bm]), 0.0, CQR_MAX_LEAD_EXTRA))
            extra_hi = float(np.clip(_weighted_quantile(res_hi2[bm], adj_q, cal_w[bm]), 0.0, CQR_MAX_LEAD_EXTRA))
            lead_adj[b_name] = {"extra_lo": round(extra_lo, 4), "extra_hi": round(extra_hi, 4)}
        else:
            lead_adj[b_name] = {"extra_lo": 0.0, "extra_hi": 0.0}

    return regimes, lead_adj


def _fit_exceedance_classifier(
    train_df: pd.DataFrame,
    cal_df: pd.DataFrame,
    active_cols: list[str],
    threshold_mph: float,
) -> dict | None:
    """
    Fit a calibrated LightGBM binary exceedance classifier `P(obs_gust >= threshold_mph)`.
    Searches CSI-optimal alert threshold across [0.05 .. 0.75] so rare >= 60 mph events calibrate cleanly.
    """
    y_tr = (train_df["obs_gust_mph"].to_numpy(dtype=float) >= threshold_mph).astype(int)
    y_cal = (cal_df["obs_gust_mph"].to_numpy(dtype=float) >= threshold_mph).astype(int)
    n_pos_tr = int(np.sum(y_tr))
    n_pos_cal = int(np.sum(y_cal))
    if n_pos_tr < 40 or n_pos_cal < 10 or n_pos_tr == len(y_tr) or n_pos_cal == len(y_cal):
        return None

    inv_cad = 1.0 / np.maximum(1.0, train_df["hour_obs_count"].to_numpy(dtype=float))
    inv_den = 1.0 / np.maximum(1.0, train_df["init_lead_density"].to_numpy(dtype=float))
    pos_ratio = (len(y_tr) - n_pos_tr) / max(1, n_pos_tr)
    pos_boost = min(10.0, math.sqrt(max(1.0, pos_ratio)))
    sw_tr = inv_cad * inv_den * np.where(y_tr == 1, pos_boost, 1.0)

    clf = _make_exceedance_clf()
    clf.fit(train_df[active_cols], y_tr, sample_weight=sw_tr)

    raw_cal = clf.predict_proba(cal_df[active_cols])[:, 1]
    if n_pos_cal >= 30:
        cal_model = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        cal_model.fit(raw_cal, y_cal)
        cal_method = "isotonic"
        p_cal = cal_model.predict(raw_cal)
    else:
        eps = 1e-6
        logits = np.log(np.clip(raw_cal, eps, 1.0 - eps) / np.clip(1.0 - raw_cal, eps, 1.0 - eps)).reshape(-1, 1)
        cal_model = LogisticRegression(C=1.0)
        cal_model.fit(logits, y_cal)
        cal_method = "platt"
        p_cal = cal_model.predict_proba(logits)[:, 1]

    best_thr = 0.25
    best_csi = -1.0
    for thr in np.linspace(0.05, 0.75, 36):
        pred = p_cal >= thr
        hits = int(np.sum((y_cal == 1) & pred))
        misses = int(np.sum((y_cal == 1) & (~pred)))
        fa = int(np.sum((y_cal == 0) & pred))
        denom = hits + misses + fa
        csi = (hits / denom) if denom > 0 else 0.0
        if csi > best_csi:
            best_csi = csi
            best_thr = float(thr)

    return {
        "threshold_mph": float(threshold_mph),
        "clf": clf,
        "cal_model": cal_model,
        "cal_method": cal_method,
        "opt_prob_threshold": round(best_thr, 3),
        "n_pos_train": n_pos_tr,
        "n_pos_cal": n_pos_cal,
    }


def _predict_exceedance_prob(clf_bundle: dict, feat_df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    work = feat_df.copy()
    missing_cols = {c: 0.0 for c in cols if c not in work.columns}
    if missing_cols:
        work = pd.concat([work, pd.DataFrame(missing_cols, index=work.index)], axis=1)
    raw_p = clf_bundle["clf"].predict_proba(work[cols])[:, 1]
    if clf_bundle["cal_method"] == "isotonic":
        return np.clip(clf_bundle["cal_model"].predict(raw_p), 0.0, 1.0)
    eps = 1e-6
    logits = np.log(np.clip(raw_p, eps, 1.0 - eps) / np.clip(1.0 - raw_p, eps, 1.0 - eps)).reshape(-1, 1)
    return np.clip(clf_bundle["cal_model"].predict_proba(logits)[:, 1], 0.0, 1.0)


def _eval_exceedance_classifier(
    sub_bundle: dict,
    test_sub: pd.DataFrame,
    thr_key: str,
) -> dict | None:
    clfs = sub_bundle.get("exceedance_classifiers") or {}
    clf_b = clfs.get(thr_key)
    if clf_b is None or test_sub.empty:
        return None

    work = test_sub.copy()
    work["wind_anchor_mph"] = _apply_wind_anchor(work, sub_bundle["wind_anchor"])
    probs = _predict_exceedance_prob(clf_b, work, sub_bundle["cols"])
    y_true = (test_sub["obs_gust_mph"].to_numpy(dtype=float) >= float(clf_b["threshold_mph"])).astype(int)
    n_obs = int(np.sum(y_true))
    brier = round(float(brier_score_loss(y_true, probs)), 4)

    opt_t = float(clf_b["opt_prob_threshold"])
    fc_ev = probs >= opt_t
    hits = int(np.sum((y_true == 1) & fc_ev))
    misses = int(np.sum((y_true == 1) & (~fc_ev)))
    fa = int(np.sum((y_true == 0) & fc_ev))
    n_fc = hits + fa
    denom = hits + misses + fa

    return {
        "threshold_mph": float(clf_b["threshold_mph"]),
        "cal_method": clf_b["cal_method"],
        "opt_prob_threshold": opt_t,
        "brier_score": brier,
        "n_obs_events": n_obs,
        "n_fc_events": n_fc,
        "pod": round(hits / n_obs, 3) if n_obs > 0 else None,
        "far": round(fa / n_fc, 3) if n_fc > 0 else (0.0 if n_obs > 0 else None),
        "csi": round(hits / denom, 3) if denom > 0 else None,
        "freq_bias": round(n_fc / n_obs, 3) if n_obs > 0 else None,
    }


def _predict_sub_bundle(sub_bundle: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q50, q10_raw, q90_raw = _predict_sub_raw_quantiles(sub_bundle, feat_df)
    is_extreme_site = bool(sub_bundle.get("is_extreme_site", False))
    spread = _effective_cqr_spread(q50, q10_raw, q90_raw, is_extreme_site=is_extreme_site)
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
    1. Hold out the final chronological 15% of unique `init_time_utc` cycles strictly untouched as `test_df`.
    2. Within the first 85% (`train_pool`), carve evenly spaced contiguous 6-day calibration blocks across
       all seasons with full forecast-horizon (`48h` HRRR / `120h` GFS) valid-time and init-time embargoes.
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

    if span_days < 45.0:
        pool_inits = np.sort(pool["init_time_utc"].unique())
        i_cal = max(1, int(len(pool_inits) * 0.80))
        cal_start = pd.Timestamp(pool_inits[i_cal])
        cal_df = pool[pool["init_time_utc"] >= cal_start].copy()
        tr_emb = pool[(pool["init_time_utc"] < cal_start) & (pool["valid_time_utc"] < cal_start - pre_obs_guard)]
        train_df = (
            tr_emb.copy()
            if len(tr_emb) >= max(300, int(0.4 * len(pool)))
            else pool[pool["init_time_utc"] < cal_start].copy()
        )
        meta = {
            "strategy": "single_block_short_window",
            "embargo_hours": embargo_h,
            "n_cal_blocks": 1,
            "test_start_utc": test_start_utc.isoformat(),
        }
        return train_df, cal_df, test_df, meta

    block_days = 6.0
    block_td = pd.Timedelta(days=block_days)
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
    """Fit one station-adaptive true-centerline General + Specialist + Huber Tail + CQR sub-bundle."""
    tr = train_df.copy()
    cal = cal_df.copy()

    y_tr_all = tr["obs_gust_mph"].to_numpy(dtype=float)
    p98_obs = float(np.quantile(y_tr_all, 0.98)) if len(tr) else 30.0
    p99_obs = float(np.quantile(y_tr_all, 0.99)) if len(tr) else 35.0
    is_extreme_site = bool((p98_obs >= EXTREME_SITE_P98_MPH) or (p99_obs >= 45.0))
    spec_alpha_mid = 0.50  # True sub-hourly centerline everywhere

    anchor_cfg = _fit_wind_anchor(tr, is_extreme_site=is_extreme_site)
    hw_gate = _fit_hw_gate(tr)
    tr["wind_anchor_mph"] = _apply_wind_anchor(tr, anchor_cfg)
    cal["wind_anchor_mph"] = _apply_wind_anchor(cal, anchor_cfg)

    active_cols = select_active_feature_cols(tr)
    X_tr = tr[active_cols]
    y_res_tr = y_tr_all - tr["wind_anchor_mph"].to_numpy(dtype=float)
    w_tr = _compute_weights(
        tr,
        is_extreme_site=is_extreme_site,
        specialist=False,
        upper_tail=False,
        balance_stations=balance_stations,
    )

    q50_m = _make_q_model(0.50, specialist=False, is_extreme_site=is_extreme_site).fit(X_tr, y_res_tr, sample_weight=w_tr)
    q10_m = _make_q_model(0.10, specialist=False, is_extreme_site=is_extreme_site).fit(X_tr, y_res_tr, sample_weight=w_tr)
    q90_m = _make_q_model(0.90, specialist=False, is_extreme_site=is_extreme_site).fit(X_tr, y_res_tr, sample_weight=w_tr)

    hw_mask = tr["wind_gate_signal_mph"].to_numpy(dtype=float) >= float(hw_gate["train_thresh"])
    hw_train = tr.loc[hw_mask]
    hw_q50_m = hw_q10_m = hw_q90_m = None
    if len(hw_train) >= 400:
        X_hw = hw_train[active_cols]
        y_res_hw = hw_train["obs_gust_mph"].to_numpy(dtype=float) - hw_train["wind_anchor_mph"].to_numpy(dtype=float)
        w_hw_mid = _compute_weights(
            hw_train,
            is_extreme_site=is_extreme_site,
            specialist=True,
            upper_tail=False,
            balance_stations=balance_stations,
        )
        w_hw_hi = _compute_weights(
            hw_train,
            is_extreme_site=is_extreme_site,
            specialist=True,
            upper_tail=True,
            balance_stations=balance_stations,
        )

        hw_q50_m = _make_q_model(spec_alpha_mid, specialist=True, is_extreme_site=is_extreme_site).fit(
            X_hw, y_res_hw, sample_weight=w_hw_mid
        )
        hw_q10_m = _make_q_model(0.10, specialist=True, is_extreme_site=is_extreme_site).fit(
            X_hw, y_res_hw, sample_weight=w_hw_mid
        )
        hw_q90_m = _make_q_model(0.90, specialist=True, is_extreme_site=is_extreme_site).fit(
            X_hw, y_res_hw, sample_weight=w_hw_hi
        )

    tail_extrap = _fit_tail_extrapolator(tr) if is_extreme_site else None

    exc_clfs: dict[str, dict] = {}
    for thr_key, thr_val in (("ge_40", 40.0), ("ge_60", 60.0)):
        c_b = _fit_exceedance_classifier(tr, cal, active_cols, threshold_mph=thr_val)
        if c_b is not None:
            exc_clfs[thr_key] = c_b

    sub_bundle = {
        "label": label,
        "p98_obs_train": round(p98_obs, 2),
        "p99_obs_train": round(p99_obs, 2),
        "is_extreme_site": is_extreme_site,
        "spec_alpha_mid": spec_alpha_mid,
        "cols": active_cols,
        "wind_anchor": anchor_cfg,
        "hw_gate": hw_gate,
        "tail_extrapolator": tail_extrap,
        "median_bias_offsets": None,
        "q50_model": q50_m,
        "q10_model": q10_m,
        "q90_model": q90_m,
        "hw_q50_model": hw_q50_m,
        "hw_q10_model": hw_q10_m,
        "hw_q90_model": hw_q90_m,
        "exceedance_classifiers": exc_clfs,
    }

    q50_cal, q10_cal, q90_cal = _predict_sub_raw_quantiles(sub_bundle, cal)

    # De-center moderate/sheltered stations (e.g., ASBLS) strictly on cal_df before CQR
    bias_offsets = None
    if not is_extreme_site:
        bias_offsets = _fit_median_bias_offsets(cal, q50_cal)
        sub_bundle["median_bias_offsets"] = bias_offsets
        q50_cal, q10_cal, q90_cal = _apply_median_bias_offsets(bias_offsets, q50_cal, q10_cal, q90_cal)

    regimes, lead_adj = _fit_4tier_regime_and_lead_cqr(
        cal, q50_cal, q10_cal, q90_cal, is_extreme_site=is_extreme_site
    )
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
        "p98_obs_train": round(p98_obs, 2),
        "p99_obs_train": round(p99_obs, 2),
        "is_extreme_site": is_extreme_site,
        "spec_alpha_mid": spec_alpha_mid,
        "n_features": len(active_cols),
        "n_train": int(len(tr)),
        "n_train_hw_specialist": int(len(hw_train)),
        "n_cal": int(len(cal)),
        "wind_anchor": anchor_cfg,
        "hw_gate": hw_gate,
        "tail_extrapolator": tail_extrap,
        "median_bias_offsets": bias_offsets,
        "cqr_scaled_regimes": regimes,
        "cqr_lead_adjustments": lead_adj,
        "top_15_general_q50": [{"feature": f, "splits": c} for f, c in top_gen],
        "top_15_specialist": [{"feature": f, "splits": c} for f, c in top_hw],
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

    print(f"[{tag}] Building true (init_time, lead_time) core + synoptic + BUFKIT physics features...", flush=True)
    nwp_feat = build_features(nwp_hist_df, stations, obs_df=obs_df, is_live=False)

    lead_counts = nwp_feat.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("count")
    lead_span = np.maximum(6.0, nwp_feat.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("max"))
    nwp_feat = pd.concat(
        [nwp_feat, pd.DataFrame({"init_lead_density": lead_counts / (lead_span / 24.0)}, index=nwp_feat.index)],
        axis=1,
    )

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
    if "snd_max_wspd_3200_4400m" in df.columns:
        aloft_low = df["snd_max_wspd_3200_4400m"] < 45.0
    elif "snd_wspd_3850m" in df.columns:
        aloft_low = df["snd_wspd_3850m"] < 45.0
    elif "nwp_wspd_700" in df.columns:
        aloft_low = df["nwp_wspd_700"] < 50.0
    else:
        aloft_low = df["nwp_speed_80m"] < 40.0
    unphys_high = (df["obs_gust_mph"] >= 95.0) & (df["nwp_gust_10m"] < 35.0) & aloft_low
    n_low, n_high = int(frozen_low.sum()), int(unphys_high.sum())
    df = df[~(frozen_low | unphys_high)].sort_values(["init_time_utc", "obs_time_utc"]).reset_index(drop=True)

    train_df, cal_df, test_df, split_meta = _all_season_embargoed_split(df, model_key=key)

    def _bk_pct(d: pd.DataFrame) -> float:
        if "has_bufkit_sounding" not in d.columns or d.empty:
            return 0.0
        return round(100.0 * float(d["has_bufkit_sounding"].mean()), 1)

    bufkit_diag = {
        "overall_row_pct": _bk_pct(df),
        "train_row_pct": _bk_pct(train_df),
        "cal_row_pct": _bk_pct(cal_df),
        "test_row_pct": _bk_pct(test_df),
        "raw_gust_sources": {str(k): int(v) for k, v in df["raw_gust_source"].value_counts().items()}
        if "raw_gust_source" in df.columns
        else {},
    }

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
            f"train={len(train_df):,}, cal={len(cal_df):,}, test={len(test_df):,} | "
            f"bufkit={bufkit_diag['overall_row_pct']:.1f}% | qc_drop=({n_low},{n_high})"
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
                f"{sid} fitted ({sub_info['n_features']} feats, extreme={sub_info['is_extreme_site']}, "
                f"p98={sub_info['p98_obs_train']}mph, alpha={sub_info['spec_alpha_mid']}, "
                f"tr={sub_info['n_train']:,}, hw={sub_info['n_train_hw_specialist']:,})"
            ),
        )
        print(
            f"[{tag}] {sid} anchor={sub_info['wind_anchor']} | hw_gate={sub_info['hw_gate']} "
            f"| bias_off={sub_info['median_bias_offsets']}",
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
        "version": "v10_wave_centerline_mos",
        "models_by_station": models_by_station,
        "pooled_model": pooled_model,
    }

    p50, p10, p90 = apply_bundle_predict(bundle, test_df)
    test_df = pd.concat(
        [test_df, pd.DataFrame({"pred_q50": p50, "pred_q10": p10, "pred_q90": p90}, index=test_df.index)],
        axis=1,
    )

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
        sub_bundle = models_by_station.get(sid) or pooled_model
        st_m["exceedance_classifiers"] = {
            "ge_40": _eval_exceedance_classifier(sub_bundle, sub_s, "ge_40") if sub_bundle else None,
            "ge_60": _eval_exceedance_classifier(sub_bundle, sub_s, "ge_60") if sub_bundle else None,
        }
        by_station[sid] = st_m

    threshold_events = {
        "ge_40": _threshold_event_metrics(test_df, 40.0),
        "ge_60": _threshold_event_metrics(test_df, 60.0),
    }

    metrics = {
        "model_key": key,
        "version": "v10_wave_centerline_mos",
        "dedicated_stations": qualifying_sids,
        "has_pooled_fallback": bool(pooled_model is not None),
        "n_total_joined": int(len(df)),
        "n_inits_total": int(df["init_time_utc"].nunique()),
        "n_train": int(len(train_df)),
        "n_cal": int(len(cal_df)),
        "n_test": int(len(test_df)),
        "bufkit_coverage": bufkit_diag,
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
    asbtp_clf = by_station.get("ASBTP", {}).get("exceedance_classifiers") or {}
    c40 = asbtp_clf.get("ge_40")
    c60 = asbtp_clf.get("ge_60")
    if c40 or c60:
        parts = []
        if c40:
            parts.append(
                f"ASBTP P>=40: Brier={c40['brier_score']} POD={c40['pod']}/FAR={c40['far']}/CSI={c40['csi']} (thr={c40['opt_prob_threshold']})"
            )
        if c60:
            parts.append(
                f"ASBTP P>=60: Brier={c60['brier_score']} POD={c60['pod']}/FAR={c60['far']}/CSI={c60['csi']} (thr={c60['opt_prob_threshold']})"
            )
        print(f"[{key.upper()}] EXCEEDANCE -> {' | '.join(parts)}", flush=True)

    lead_summary = " | ".join(
        f"{k}: MAE={v['mos_mae']} (raw={v['raw_mae']}, PI80={v['pi80_cov']}, n={v['n']})"
        for k, v in by_lead.items()
        if v["n"] > 0
    )
    print(f"[{key.upper()}] BY LEAD -> {lead_summary}", flush=True)
    return bundle, metrics