import math
import warnings
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import HuberRegressor, Ridge

warnings.filterwarnings("ignore", category=UserWarning, module="lightgbm")

# =============================================================================
# Centralized Tuning & Target Definitions (roll3h + subhourly only)
# =============================================================================
TARGET_DEFS: dict[str, dict[str, Any]] = {
    "roll3h": {
        "key": "roll3h",
        "label": "3-Hour Rolling Peak",
        "window_hours": 3,
        "spec_alpha_mid": 0.58,
    },
    "subhourly": {
        "key": "subhourly",
        "label": "Sub-Hourly Gust",
        "window_hours": 0,
        "spec_alpha_mid": 0.52,
    },
}

TUNING: dict[str, Any] = {
    "extreme_site_elev_m": 3000.0,
    "extreme_site_p98_mph": 38.0,
    "train_frac": 0.70,
    "cal_frac": 0.15,
    "obs_resid_decay_h": 12.0,
    "lgb_base": {
        "n_estimators": 420,
        "learning_rate": 0.04,
        "num_leaves": 47,
        "min_child_samples": 24,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.5,
        "reg_lambda": 2.0,
        "random_state": 42,
        "n_jobs": -1,
        "verbose": -1,
    },
    "lgb_specialist": {
        "n_estimators": 360,
        "learning_rate": 0.04,
        "num_leaves": 63,
        "min_child_samples": 12,
        "subsample": 0.85,
        "subsample_freq": 1,
        "colsample_bytree": 0.80,
        "reg_alpha": 0.4,
        "reg_lambda": 1.5,
        "random_state": 108,
        "n_jobs": -1,
        "verbose": -1,
    },
    "tail_gate_q": 0.86,
    "tail_max_blend": 0.55,
    "cqr_min_half_width": {"hrrr": 4.0, "gfs": 5.0},
    "cqr_max_upper_ratio": {"hrrr": 0.45, "gfs": 0.36},
    "cqr_max_upper_floor": {"hrrr": 16.0, "gfs": 14.0},
}

ANCHOR_COLS: list[str] = [
    "nwp_gust_10m",
    "nwp_gust_nbhd_max",
    "nwp_speed_80m",
    "geo_wspd_mph",
    "snd_max_wspd_3200_4400m",
    "snd_crest_nne_mph",
    "snd_crest_sw_mph",
    "snd_crest_nw_mph",
    "snd_bufkit_gust_mph",
    "wave_boost_term",
]

CANDIDATE_FEATURES: list[str] = [
    # Core surface & 80m kinematics
    "nwp_gust_10m",
    "nwp_speed_10m",
    "nwp_speed_80m",
    "nwp_gust_nbhd_max",
    "nwp_gust_nbhd_spread",
    "nwp_spd80_nbhd_max",
    "gust_factor_nwp",
    "wind_shear_80_10",
    "ratio_80_10",
    "nwp_gust_1h_prev",
    "nwp_gust_1h_next",
    "nwp_gust_ramp_1h",
    "nwp_gust_3h_max",
    "nwp_gust_3h_std",
    "nwp_gust_win7_max",
    # Direction & terrain alignment
    "dir_sin",
    "dir_cos",
    "dir_shift_1h_abs",
    "ne_flow_alignment",
    "canyon_channel_cos",
    # Surface thermo, pressure & radiation
    "nwp_temp_2m",
    "temp_tendency_1h",
    "temp_tendency_3h",
    "nwp_mslp",
    "mslp_tendency_1h",
    "mslp_tendency_3h",
    "mslp_tendency_6h",
    "nwp_dlwrf",
    # Regional geostrophic stencil
    "geo_u_mph",
    "geo_v_mph",
    "geo_wspd_mph",
    "geo_dir_sin",
    "geo_dir_cos",
    "geo_grad_t2m_f_per_100km",
    # Time, lead & live observation residual
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "nocturnal_flag",
    "lead_hours",
    "decayed_obs_residual_mph",
    "decayed_obs_p90_residual_mph",
    "has_bufkit_sounding",
    # BUFKIT KFLG vertical sounding & mountain-wave physics (NaN-safe in LightGBM)
    "snd_bufkit_gust_mph",
    "snd_wspd_3500m",
    "snd_wspd_3850m",
    "snd_wspd_4200m",
    "snd_wspd_5500m",
    "snd_wdir_3850m_sin",
    "snd_wdir_3850m_cos",
    "snd_u_ne_3500m",
    "snd_u_ne_3850m",
    "snd_u_ne_4200m",
    "snd_ne_flow_max_3200_4500m",
    "snd_crest_nne_mph",
    "snd_crest_se_mph",
    "snd_crest_sw_mph",
    "snd_crest_nw_mph",
    "snd_max_wspd_3200_4400m",
    "snd_inv_base_msl_m",
    "snd_inv_top_msl_m",
    "snd_inv_rel_crest_m",
    "snd_inv_strength_dtheta_k",
    "snd_inv_max_dtdz_k_km",
    "snd_inv_max_n2",
    "snd_inv_at_crest_score",
    "snd_slab_base_msl_m",
    "snd_slab_rel_crest_m",
    "snd_slab_dtheta_500m_k",
    "snd_slab_at_crest_score",
    "snd_slab_at_crest_score_delta_6h",
    "snd_max_wspd_3200_4400m_delta_6h",
    "snd_n_below_crest",
    "snd_n_at_crest",
    "snd_n_above_crest",
    "snd_stab_crest_to_below",
    "snd_stab_crest_to_above",
    "snd_vosper_fi",
    "snd_nd_mtn_height",
    "snd_scorer_ratio",
    "snd_crit_layer_rel_crest_m",
    "snd_reverse_shear_flag",
    "snd_ne_shear_5500_3850",
    "snd_veer_5500_3500_deg",
    "snd_cir",
    "snd_ne_wave_break_idx",
    "snd_ne_trapped_wave_idx",
    "snd_any_wave_amp_idx",
    # Derived crest-to-surface & post-frontal decoupling features
    "crest_to_sfc_gust_ratio",
    "crest_minus_sfc_gust_mph",
    "post_frontal_wave_idx",
    "wave_boost_term",
    "wind_gate_signal_mph",
]


# =============================================================================
# Feature Engineering (De-fragmented, NaN-Preserving for BUFKIT Soundings)
# =============================================================================
def _compute_decayed_obs_residuals(
    nwp_df: pd.DataFrame,
    obs_df: pd.DataFrame | None,
    is_live: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute pre-cycle lagged observation residuals (obs - nwp_gust_10m) strictly before init_time_utc,
    decayed exponentially over lead_hours (tau = 12h) to prevent data leakage.
    """
    n = len(nwp_df)
    res_med = np.zeros(n, dtype=float)
    res_p90 = np.zeros(n, dtype=float)
    if obs_df is None or obs_df.empty or n == 0:
        return res_med, res_p90

    obs = obs_df.copy()
    obs["obs_time_utc"] = pd.to_datetime(obs["obs_time_utc"], utc=True, errors="coerce")
    obs["hour_utc"] = obs["obs_time_utc"].dt.floor("h")
    obs = obs.dropna(subset=["station_id", "hour_utc", "obs_gust_mph"])
    if obs.empty:
        return res_med, res_p90

    hr_obs = (
        obs.groupby(["station_id", "hour_utc"], as_index=False)["obs_gust_mph"]
        .agg(obs_med="median", obs_p90=lambda s: float(np.nanpercentile(s, 90)))
    )

    tau = float(TUNING["obs_resid_decay_h"])
    lead_h = pd.to_numeric(nwp_df["lead_hours"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    decay = np.exp(-np.maximum(0.0, lead_h) / tau)

    if is_live:
        # Use latest 3-hour window of recent obs vs F+0..F+2 raw gust for each station
        for sid, grp_idx in nwp_df.groupby("station_id").groups.items():
            st_obs = hr_obs[hr_obs["station_id"] == sid].sort_values("hour_utc").tail(3)
            if st_obs.empty:
                continue
            st_nwp = nwp_df.loc[grp_idx].sort_values("lead_hours")
            base_raw = float(pd.to_numeric(st_nwp["nwp_gust_10m"].iloc[:3], errors="coerce").mean())
            if not np.isfinite(base_raw):
                continue
            r_med = float(np.clip(st_obs["obs_med"].mean() - base_raw, -30.0, 45.0))
            r_p90 = float(np.clip(st_obs["obs_p90"].mean() - base_raw, -30.0, 55.0))
            pos = nwp_df.index.get_indexer(grp_idx)
            res_med[pos] = r_med * decay[pos]
            res_p90[pos] = r_p90 * decay[pos]
        return res_med, res_p90

    # Historical / replay: compute lagged 3h pre-init residual strictly before each init_time_utc
    f0 = (
        nwp_df[nwp_df["lead_hours"] <= 3.0]
        .groupby(["station_id", "valid_time_utc"], as_index=False)["nwp_gust_10m"]
        .mean()
        .rename(columns={"valid_time_utc": "hour_utc", "nwp_gust_10m": "ref_raw"})
    )
    hr_err = hr_obs.merge(f0, on=["station_id", "hour_utc"], how="inner").sort_values(["station_id", "hour_utc"])
    if hr_err.empty:
        return res_med, res_p90

    hr_err["err_med"] = np.clip(hr_err["obs_med"] - hr_err["ref_raw"], -30.0, 45.0)
    hr_err["err_p90"] = np.clip(hr_err["obs_p90"] - hr_err["ref_raw"], -30.0, 55.0)
    hr_err["roll_err_med"] = hr_err.groupby("station_id")["err_med"].transform(lambda s: s.rolling(3, min_periods=1).mean())
    hr_err["roll_err_p90"] = hr_err.groupby("station_id")["err_p90"].transform(lambda s: s.rolling(3, min_periods=1).mean())

    # Strictly backward merge_asof on init_time_utc (tolerance 4h, allow_exact_matches=False -> no leakage)
    keys = nwp_df[["station_id", "init_time_utc"]].copy()
    keys["_orig_pos"] = np.arange(n)
    keys = keys.sort_values("init_time_utc")
    hr_err = hr_err.sort_values("hour_utc")

    joined = pd.merge_asof(
        keys,
        hr_err[["station_id", "hour_utc", "roll_err_med", "roll_err_p90"]],
        left_on="init_time_utc",
        right_on="hour_utc",
        by="station_id",
        direction="backward",
        allow_exact_matches=False,
        tolerance=pd.Timedelta(hours=4),
    )
    pos = joined["_orig_pos"].to_numpy()
    res_med[pos] = joined["roll_err_med"].fillna(0.0).to_numpy(dtype=float) * decay[pos]
    res_p90[pos] = joined["roll_err_p90"].fillna(0.0).to_numpy(dtype=float) * decay[pos]
    return res_med, res_p90


def build_features(
    nwp_df: pd.DataFrame,
    stations: list[dict],
    obs_df: pd.DataFrame | None = None,
    is_live: bool = False,
) -> pd.DataFrame:
    """Build all kinematic, terrain, geostrophic, tendency, and BUFKIT features in one concat pass."""
    if nwp_df is None or nwp_df.empty:
        return pd.DataFrame()

    df = nwp_df.copy()
    df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True, errors="coerce")
    df["valid_time_utc"] = pd.to_datetime(df["valid_time_utc"], utc=True, errors="coerce")
    df = df.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)

    # For GFS where Zarr has no raw surface gust, promote BUFKIT PBL gust if available
    has_raw_zarr = pd.to_numeric(df.get("nwp_has_raw_gust", 1.0), errors="coerce").fillna(1.0)
    if "snd_bufkit_gust_mph" in df.columns and float(has_raw_zarr.mean()) < 0.5:
        bk_gust = pd.to_numeric(df["snd_bufkit_gust_mph"], errors="coerce")
        zarr_spd = pd.to_numeric(df["nwp_gust_10m"], errors="coerce")
        df["nwp_gust_10m"] = np.where(bk_gust.notna(), bk_gust, zarr_spd)
        df["raw_gust_source"] = np.where(bk_gust.notna(), "bufkit_gust", "zarr_10m_wind")
    else:
        df["raw_gust_source"] = "zarr_gust"

    gust = pd.to_numeric(df["nwp_gust_10m"], errors="coerce").fillna(0.0)
    spd10 = pd.to_numeric(df.get("nwp_speed_10m", gust), errors="coerce").fillna(gust)
    spd80 = pd.to_numeric(df.get("nwp_speed_80m", spd10), errors="coerce").fillna(spd10)
    dir10 = pd.to_numeric(df.get("nwp_dir_10m", 0.0), errors="coerce").fillna(0.0)
    geo_dir = pd.to_numeric(df.get("geo_wdir_deg", 0.0), errors="coerce").fillna(0.0)
    t2m = pd.to_numeric(df.get("nwp_temp_2m", np.nan), errors="coerce")
    mslp = pd.to_numeric(df.get("nwp_mslp", np.nan), errors="coerce")

    grp = df.groupby(["station_id", "init_time_utc"], sort=False)

    # Lead-time tendencies & local storm envelope windows
    gust_prev = grp["nwp_gust_10m"].shift(1).fillna(gust)
    gust_next = grp["nwp_gust_10m"].shift(-1).fillna(gust)
    gust_3h_max = grp["nwp_gust_10m"].transform(lambda s: s.rolling(3, min_periods=1, center=True).max())
    gust_3h_std = grp["nwp_gust_10m"].transform(lambda s: s.rolling(3, min_periods=1, center=True).std()).fillna(0.0)
    gust_win7_max = grp["nwp_gust_10m"].transform(lambda s: s.rolling(7, min_periods=1, center=True).max())

    dir_prev = grp["nwp_dir_10m"].shift(1).fillna(dir10)
    dir_diff = np.abs(((dir10 - dir_prev + 180.0) % 360.0) - 180.0)

    temp_1h = (t2m - grp["nwp_temp_2m"].shift(1)).fillna(0.0)
    temp_3h = (t2m - grp["nwp_temp_2m"].shift(3)).fillna(0.0)
    mslp_1h = (mslp - grp["nwp_mslp"].shift(1)).fillna(0.0)
    mslp_3h = (mslp - grp["nwp_mslp"].shift(3)).fillna(0.0)
    mslp_6h = (mslp - grp["nwp_mslp"].shift(6)).fillna(0.0)

    # Sounding tendencies (preserve NaN where sounding is missing)
    if "snd_slab_at_crest_score" in df.columns:
        slab_score = pd.to_numeric(df["snd_slab_at_crest_score"], errors="coerce")
        slab_delta_6h = slab_score - grp["snd_slab_at_crest_score"].shift(6)
    else:
        slab_score = pd.Series(np.nan, index=df.index)
        slab_delta_6h = pd.Series(np.nan, index=df.index)

    if "snd_max_wspd_3200_4400m" in df.columns:
        crest_max = pd.to_numeric(df["snd_max_wspd_3200_4400m"], errors="coerce")
        crest_delta_6h = crest_max - grp["snd_max_wspd_3200_4400m"].shift(6)
    else:
        crest_max = pd.Series(np.nan, index=df.index)
        crest_delta_6h = pd.Series(np.nan, index=df.index)

    any_wave = pd.to_numeric(df.get("snd_any_wave_amp_idx", np.nan), errors="coerce")
    wave_boost = np.minimum(40.0, np.maximum(0.0, any_wave / 15.0))

    crest_to_sfc = crest_max / (gust + 3.0)
    crest_minus_sfc = crest_max - gust
    post_frontal_wave = np.maximum(0.0, mslp_6h) * np.maximum(0.0, -temp_3h + 1.0) * slab_score

    # Wind gate signal: falls back cleanly to Zarr/geostrophic when crest_max is NaN
    nbhd_max = pd.to_numeric(df.get("nwp_gust_nbhd_max", gust), errors="coerce").fillna(gust)
    geo_wspd = pd.to_numeric(df.get("geo_wspd_mph", 0.0), errors="coerce").fillna(0.0)
    crest_or_zero = crest_max.fillna(0.0)
    wind_gate = np.maximum.reduce([gust.to_numpy(), nbhd_max.to_numpy(), 0.90 * spd80.to_numpy(), 0.95 * crest_or_zero.to_numpy(), 0.70 * geo_wspd.to_numpy()])

    # Calendar / diurnal cycles (Arizona MST = UTC - 7)
    mst_dt = df["valid_time_utc"] - pd.Timedelta(hours=7)
    hr = mst_dt.dt.hour.to_numpy(dtype=float)
    mo = mst_dt.dt.month.to_numpy(dtype=float)
    rad10 = np.radians(dir10.to_numpy(dtype=float))
    rad_geo = np.radians(geo_dir.to_numpy(dtype=float))

    res_med, res_p90 = _compute_decayed_obs_residuals(df, obs_df, is_live=is_live)

    new_cols: dict[str, Any] = {
        "gust_factor_nwp": gust / (spd10 + 1.5),
        "wind_shear_80_10": spd80 - spd10,
        "ratio_80_10": spd80 / (spd10 + 1.5),
        "nwp_gust_1h_prev": gust_prev,
        "nwp_gust_1h_next": gust_next,
        "nwp_gust_ramp_1h": gust - gust_prev,
        "nwp_gust_3h_max": gust_3h_max,
        "nwp_gust_3h_std": gust_3h_std,
        "nwp_gust_win7_max": gust_win7_max,
        "dir_sin": np.sin(rad10),
        "dir_cos": np.cos(rad10),
        "dir_shift_1h_abs": dir_diff,
        "ne_flow_alignment": np.cos(np.radians(dir10 - 35.0)),
        "canyon_channel_cos": np.cos(2.0 * np.radians(dir10 - 315.0)),
        "temp_tendency_1h": temp_1h,
        "temp_tendency_3h": temp_3h,
        "mslp_tendency_1h": mslp_1h,
        "mslp_tendency_3h": mslp_3h,
        "mslp_tendency_6h": mslp_6h,
        "geo_dir_sin": np.sin(rad_geo),
        "geo_dir_cos": np.cos(rad_geo),
        "hour_sin": np.sin(2.0 * np.pi * hr / 24.0),
        "hour_cos": np.cos(2.0 * np.pi * hr / 24.0),
        "month_sin": np.sin(2.0 * np.pi * (mo - 1.0) / 12.0),
        "month_cos": np.cos(2.0 * np.pi * (mo - 1.0) / 12.0),
        "nocturnal_flag": ((hr < 6.0) | (hr >= 19.0)).astype(float),
        "decayed_obs_residual_mph": res_med,
        "decayed_obs_p90_residual_mph": res_p90,
        "snd_slab_at_crest_score_delta_6h": slab_delta_6h,
        "snd_max_wspd_3200_4400m_delta_6h": crest_delta_6h,
        "crest_to_sfc_gust_ratio": crest_to_sfc,
        "crest_minus_sfc_gust_mph": crest_minus_sfc,
        "post_frontal_wave_idx": post_frontal_wave,
        "wave_boost_term": wave_boost,
        "wind_gate_signal_mph": wind_gate,
    }
    if "has_bufkit_sounding" not in df.columns:
        new_cols["has_bufkit_sounding"] = 0.0

    out = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1).copy()
    return out


# =============================================================================
# Target Observation Alignment (roll3h & subhourly)
# =============================================================================
def build_target_obs_table(obs_df: pd.DataFrame, target_key: str) -> pd.DataFrame:
    """
    Build the station-hour target observation table for `roll3h` (trailing 3-hour max gust)
    or `subhourly` (all individual sub-hourly gusts snapped to nearest hour).
    """
    if obs_df is None or obs_df.empty:
        return pd.DataFrame(columns=["station_id", "valid_time_utc", "obs_gust_mph"])

    tdef = TARGET_DEFS[target_key]
    win_h = int(tdef["window_hours"])

    obs = obs_df[["station_id", "obs_time_utc", "obs_gust_mph"]].copy()
    obs["obs_time_utc"] = pd.to_datetime(obs["obs_time_utc"], utc=True, errors="coerce")
    obs["obs_gust_mph"] = pd.to_numeric(obs["obs_gust_mph"], errors="coerce")
    obs = obs.dropna(subset=["station_id", "obs_time_utc", "obs_gust_mph"])
    if obs.empty:
        return pd.DataFrame(columns=["station_id", "valid_time_utc", "obs_gust_mph"])

    if win_h == 0:
        obs["valid_time_utc"] = obs["obs_time_utc"].dt.round("h")
        return obs[["station_id", "valid_time_utc", "obs_gust_mph"]].reset_index(drop=True)

    # Trailing rolling maximum over [hour - (win_h - 1)h, hour] using hourly max gusts
    obs["hour_utc"] = obs["obs_time_utc"].dt.floor("h")
    hourly = (
        obs.groupby(["station_id", "hour_utc"], as_index=False)["obs_gust_mph"]
        .max()
        .sort_values(["station_id", "hour_utc"])
    )

    parts = []
    for sid, grp in hourly.groupby("station_id", sort=False):
        s = grp.set_index("hour_utc")["obs_gust_mph"].sort_index()
        roll = s.rolling(f"{win_h}h", min_periods=1).max()
        parts.append(pd.DataFrame({
            "station_id": sid,
            "valid_time_utc": roll.index,
            "obs_gust_mph": roll.to_numpy(dtype=float),
        }))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["station_id", "valid_time_utc", "obs_gust_mph"])


# =============================================================================
# Linear Helpers (NaN-Safe Imputation for Ridge Anchor & Huber Tail Corrector)
# =============================================================================
def _prepare_linear_matrix(
    df: pd.DataFrame,
    cols: list[str],
    fill_medians: dict[str, float] | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """Return a finite 2D float array for linear models without mutating NaNs in LightGBM inputs."""
    medians: dict[str, float] = {} if fill_medians is None else dict(fill_medians)
    mat_cols = []
    for c in cols:
        if c in df.columns:
            s = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        else:
            s = np.full(len(df), np.nan, dtype=float)
        if fill_medians is None:
            med = float(np.nanmedian(s)) if np.any(np.isfinite(s)) else 0.0
            medians[c] = med
        else:
            med = float(medians.get(c, 0.0))
        mat_cols.append(np.where(np.isfinite(s), s, med))
    return np.column_stack(mat_cols), medians


def _regime_bin_weights(y: np.ndarray, max_ratio: float = 20.0, sqrt_mode: bool = False) -> np.ndarray:
    bins = np.digitize(y, [15.0, 30.0, 45.0, 60.0])
    counts = np.bincount(bins, minlength=5).astype(float)
    w = np.ones_like(y, dtype=float)
    non_empty = counts[counts > 0]
    if len(non_empty) == 0:
        return w
    ref = float(np.max(non_empty))
    for b in range(5):
        if counts[b] > 0:
            ratio = ref / counts[b]
            w[bins == b] = min(max_ratio, math.sqrt(ratio) if sqrt_mode else ratio)
    return w / np.mean(w)


def _fit_wind_anchor(train_df: pd.DataFrame, is_extreme: bool) -> dict[str, Any]:
    cols = [c for c in ANCHOR_COLS if c in train_df.columns]
    X, medians = _prepare_linear_matrix(train_df, cols, fill_medians=None)
    y = train_df["obs_gust_mph"].to_numpy(dtype=float)
    sw = _regime_bin_weights(y, max_ratio=20.0, sqrt_mode=False) if is_extreme else None

    model = Ridge(alpha=25.0, positive=True)
    model.fit(X, y, sample_weight=sw)
    return {"model": model, "cols": cols, "medians": medians}


def _predict_wind_anchor(anchor: dict[str, Any], df: pd.DataFrame) -> np.ndarray:
    X, _ = _prepare_linear_matrix(df, anchor["cols"], fill_medians=anchor["medians"])
    return np.clip(anchor["model"].predict(X), 0.0, 140.0)


# =============================================================================
# Training, CQR Calibration & Evaluation
# =============================================================================
def _slice_metrics(y_true: np.ndarray, q50: np.ndarray, q10: np.ndarray, q90: np.ndarray, raw: np.ndarray, thresh: float | None = None) -> dict[str, Any]:
    if thresh is not None:
        m = y_true >= thresh
    else:
        m = np.ones(len(y_true), dtype=bool)
    n = int(m.sum())
    if n == 0:
        return {"n": 0}

    yt, p50, p10, p90, rw = y_true[m], q50[m], q10[m], q90[m], raw[m]
    out: dict[str, Any] = {
        "n": n,
        "mos_mae": round(float(np.mean(np.abs(p50 - yt))), 2),
        "mos_bias": round(float(np.mean(p50 - yt)), 2),
        "raw_mae": round(float(np.mean(np.abs(rw - yt))), 2),
        "raw_bias": round(float(np.mean(rw - yt)), 2),
        "pi80_cov": round(float(np.mean((yt >= p10) & (yt <= p90))), 3),
        "pi80_width": round(float(np.mean(p90 - p10)), 1),
    }
    if thresh is not None:
        hits = int(np.sum((y_true >= thresh) & (q50 >= thresh)))
        misses = int(np.sum((y_true >= thresh) & (q50 < thresh)))
        fa = int(np.sum((y_true < thresh) & (q50 >= thresh)))
        out["q50_pod"] = round(hits / max(1, hits + misses), 3)
        out["q50_far"] = round(fa / max(1, hits + fa), 3)
        out["q50_csi"] = round(hits / max(1, hits + misses + fa), 3)
    return out


def _train_single_station_target(
    st_feat: pd.DataFrame,
    st_obs: pd.DataFrame,
    station: dict,
    model_key: str,
    target_key: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    tdef = TARGET_DEFS[target_key]
    merged = st_feat.merge(st_obs, on=["station_id", "valid_time_utc"], how="inner")
    merged = merged.dropna(subset=["obs_gust_mph", "nwp_gust_10m"]).sort_values(["valid_time_utc", "init_time_utc"]).reset_index(drop=True)

    if len(merged) < 300:
        raise RuntimeError(f"Insufficient training rows ({len(merged)}) for {station['id']} {model_key} {target_key}.")

    # Chronological 70 / 15 / 15 split by valid_time_utc
    n = len(merged)
    i_tr = int(n * float(TUNING["train_frac"]))
    i_cal = int(n * float(TUNING["train_frac"] + TUNING["cal_frac"]))
    tr_df = merged.iloc[:i_tr].copy()
    cal_df = merged.iloc[i_tr:i_cal].copy()
    te_df = merged.iloc[i_cal:].copy()

    elev_m = float(station.get("elevation_m") or 0.0)
    p98_obs = float(np.nanpercentile(tr_df["obs_gust_mph"], 98))
    is_extreme = bool(elev_m >= float(TUNING["extreme_site_elev_m"]) or p98_obs >= float(TUNING["extreme_site_p98_mph"]))

    # Fit non-negative physics wind anchor
    anchor = _fit_wind_anchor(tr_df, is_extreme=is_extreme)
    for part in (tr_df, cal_df, te_df):
        part["wind_anchor_mph"] = _predict_wind_anchor(anchor, part)

    feat_cols = [c for c in CANDIDATE_FEATURES if c in tr_df.columns and tr_df[c].notna().any()] + ["wind_anchor_mph"]

    X_tr, y_tr = tr_df[feat_cols], tr_df["obs_gust_mph"].to_numpy(dtype=float)
    X_cal, y_cal = cal_df[feat_cols], cal_df["obs_gust_mph"].to_numpy(dtype=float)
    X_te, y_te = te_df[feat_cols], te_df["obs_gust_mph"].to_numpy(dtype=float)

    base_p = dict(TUNING["lgb_base"])
    m_q50 = lgb.LGBMRegressor(objective="quantile", alpha=0.50, **base_p)
    m_q10 = lgb.LGBMRegressor(objective="quantile", alpha=0.10, **base_p)
    m_q90 = lgb.LGBMRegressor(objective="quantile", alpha=0.90, **base_p)

    m_q50.fit(X_tr, y_tr)
    m_q10.fit(X_tr, y_tr)
    m_q90.fit(X_tr, y_tr)

    # High-wind specialist + Huber tail corrector for extreme ridge sites
    spec_model = None
    tail_corrector = None
    gate_thresh = float(np.nanpercentile(tr_df["wind_gate_signal_mph"], float(TUNING["tail_gate_q"]) * 100.0))

    if is_extreme:
        spec_w = _regime_bin_weights(y_tr, max_ratio=16.0, sqrt_mode=True)
        spec_model = lgb.LGBMRegressor(
            objective="quantile",
            alpha=float(tdef["spec_alpha_mid"]),
            **dict(TUNING["lgb_specialist"]),
        )
        spec_model.fit(X_tr, y_tr, sample_weight=spec_w)

        top_mask = tr_df["wind_gate_signal_mph"].to_numpy(dtype=float) >= gate_thresh
        if int(top_mask.sum()) >= 80:
            X_tail, tail_meds = _prepare_linear_matrix(tr_df.loc[top_mask], anchor["cols"] + ["wind_anchor_mph"], fill_medians=None)
            huber = HuberRegressor(epsilon=1.35, alpha=10.0, max_iter=300)
            huber.fit(X_tail, y_tr[top_mask], sample_weight=spec_w[top_mask])
            tail_corrector = {"model": huber, "cols": anchor["cols"] + ["wind_anchor_mph"], "medians": tail_meds}

    def _raw_preds(df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_in = df_in[feat_cols]
        p50 = np.clip(m_q50.predict(X_in), 0.0, 145.0)
        p10 = np.clip(m_q10.predict(X_in), 0.0, 145.0)
        p90 = np.clip(m_q90.predict(X_in), 0.0, 145.0)

        if spec_model is not None:
            gate = df_in["wind_gate_signal_mph"].to_numpy(dtype=float)
            blend = np.clip((gate - (gate_thresh - 8.0)) / 16.0, 0.0, 1.0)
            sp50 = np.clip(spec_model.predict(X_in), 0.0, 145.0)
            p50 = (1.0 - 0.65 * blend) * p50 + (0.65 * blend) * sp50

            if tail_corrector is not None:
                X_t, _ = _prepare_linear_matrix(df_in, tail_corrector["cols"], fill_medians=tail_corrector["medians"])
                t_pred = np.clip(tail_corrector["model"].predict(X_t), 0.0, 145.0)
                t_w = float(TUNING["tail_max_blend"]) * np.clip((gate - gate_thresh) / 14.0, 0.0, 1.0)
                p50 = (1.0 - t_w) * p50 + t_w * t_pred

        p10 = np.minimum(p10, p50)
        p90 = np.maximum(p90, p50)
        return p50, p10, p90

    # Regime-conditioned CQR calibration on cal_df (clamped >= 0 on high winds)
    c50, c10, c90 = _raw_preds(cal_df)
    low_cut = float(np.nanpercentile(c50, 70))
    cqr_offsets: dict[str, dict[str, float]] = {}

    for tier, mask in (("low", c50 < low_cut), ("high", c50 >= low_cut)):
        if int(mask.sum()) < 40:
            cqr_offsets[tier] = {"lo": 1.0, "hi": 1.0}
            continue
        err_lo = c10[mask] - y_cal[mask]
        err_hi = y_cal[mask] - c90[mask]
        q_lo = float(np.nanquantile(err_lo, 0.90))
        q_hi = float(np.nanquantile(err_hi, 0.90))
        if tier == "high":
            q_lo = max(0.0, q_lo)
            q_hi = max(0.0, q_hi)
        cqr_offsets[tier] = {"lo": q_lo, "hi": q_hi}

    # De-center median bias on non-extreme stations strictly from cal_df
    bias_offset = 0.0 if is_extreme else float(np.clip(np.nanmedian(y_cal - c50), -4.0, 4.0))

    st_artifact = {
        "station_id": station["id"],
        "is_extreme_site": is_extreme,
        "feat_cols": feat_cols,
        "anchor": anchor,
        "m_q50": m_q50,
        "m_q10": m_q10,
        "m_q90": m_q90,
        "spec_model": spec_model,
        "tail_corrector": tail_corrector,
        "gate_thresh": gate_thresh,
        "cqr_low_cut": low_cut,
        "cqr_offsets": cqr_offsets,
        "bias_offset": bias_offset,
        "model_key": model_key,
        "target_key": target_key,
    }

    # Evaluate on held-out chronological test split
    t50, t10, t90 = _predict_station_artifact(st_artifact, te_df)
    raw_te = te_df["nwp_gust_10m"].to_numpy(dtype=float)

    report = {
        "n_train": len(tr_df),
        "n_cal": len(cal_df),
        "n_test": len(te_df),
        "is_extreme_site": is_extreme,
        "bufkit_coverage_test_pct": round(float(te_df["has_bufkit_sounding"].mean()) * 100.0, 1),
        "overall": _slice_metrics(y_te, t50, t10, t90, raw_te, thresh=None),
        "gust_ge_25": _slice_metrics(y_te, t50, t10, t90, raw_te, thresh=25.0),
        "gust_ge_40": _slice_metrics(y_te, t50, t10, t90, raw_te, thresh=40.0),
        "gust_ge_60": _slice_metrics(y_te, t50, t10, t90, raw_te, thresh=60.0),
    }
    return st_artifact, report


def _predict_station_artifact(art: dict[str, Any], df_in: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    work = df_in.copy()
    work["wind_anchor_mph"] = _predict_wind_anchor(art["anchor"], work)

    for c in art["feat_cols"]:
        if c not in work.columns:
            work[c] = np.nan

    X_in = work[art["feat_cols"]]
    p50 = np.clip(art["m_q50"].predict(X_in), 0.0, 145.0)
    p10 = np.clip(art["m_q10"].predict(X_in), 0.0, 145.0)
    p90 = np.clip(art["m_q90"].predict(X_in), 0.0, 145.0)

    if art.get("spec_model") is not None:
        gate = pd.to_numeric(work.get("wind_gate_signal_mph", work["nwp_gust_10m"]), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        g_th = float(art["gate_thresh"])
        blend = np.clip((gate - (g_th - 8.0)) / 16.0, 0.0, 1.0)
        sp50 = np.clip(art["spec_model"].predict(X_in), 0.0, 145.0)
        p50 = (1.0 - 0.65 * blend) * p50 + (0.65 * blend) * sp50

        tc = art.get("tail_corrector")
        if tc is not None:
            X_t, _ = _prepare_linear_matrix(work, tc["cols"], fill_medians=tc["medians"])
            t_pred = np.clip(tc["model"].predict(X_t), 0.0, 145.0)
            t_w = float(TUNING["tail_max_blend"]) * np.clip((gate - g_th) / 14.0, 0.0, 1.0)
            p50 = (1.0 - t_w) * p50 + t_w * t_pred

    p50 = np.clip(p50 + float(art.get("bias_offset", 0.0)), 0.0, 145.0)

    # Apply regime-conditioned CQR & physical half-width bounds
    mk = art.get("model_key", "hrrr")
    low_cut = float(art["cqr_low_cut"])
    offs = art["cqr_offsets"]
    is_hi = p50 >= low_cut

    add_lo = np.where(is_hi, offs["high"]["lo"], offs["low"]["lo"])
    add_hi = np.where(is_hi, offs["high"]["hi"], offs["low"]["hi"])

    q10 = np.clip(p10 - add_lo, 0.0, p50)
    q90 = np.clip(p90 + add_hi, p50, 155.0)

    min_hw = float(TUNING["cqr_min_half_width"].get(mk, 4.0))
    max_ratio = float(TUNING["cqr_max_upper_ratio"].get(mk, 0.40))
    max_floor = float(TUNING["cqr_max_upper_floor"].get(mk, 15.0))

    q10 = np.minimum(q10, np.maximum(0.0, p50 - min_hw))
    max_up = np.maximum(max_floor, max_ratio * p50)
    q90 = np.minimum(np.maximum(q90, p50 + min_hw), p50 + max_up)
    return p50, q10, q90


def train_all_targets(
    obs_df: pd.DataFrame,
    nwp_df: pd.DataFrame,
    stations: list[dict],
    model_key: str,
    model_dir: str = "models",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Train both `roll3h` and `subhourly` MOS models on a shared feature build and save one joblib bundle."""
    feat_df = build_features(nwp_df, stations, obs_df=obs_df, is_live=False)
    if feat_df.empty:
        raise RuntimeError(f"Empty feature table for {model_key}.")

    bundle: dict[str, Any] = {
        "version": "v14_hrrr48_clean",
        "model_key": model_key,
        "targets": {},
    }
    eval_out: dict[str, Any] = {"model_key": model_key, "targets": {}}

    for target_key in TARGET_DEFS.keys():
        t_obs = build_target_obs_table(obs_df, target_key)
        bundle["targets"][target_key] = {}
        eval_out["targets"][target_key] = {}

        for st in stations:
            sid = st["id"]
            st_feat = feat_df[feat_df["station_id"] == sid].copy()
            st_obs = t_obs[t_obs["station_id"] == sid].copy()
            art, rep = _train_single_station_target(st_feat, st_obs, st, model_key=model_key, target_key=target_key)
            bundle["targets"][target_key][sid] = art
            eval_out["targets"][target_key][sid] = rep

            ov = rep["overall"]
            g40 = rep["gust_ge_40"]
            g60 = rep["gust_ge_60"]
            print(
                f"[{model_key.upper()}][{target_key}][{sid}] "
                f"Overall MAE={ov.get('mos_mae')} (Raw {ov.get('raw_mae')}) PI80={ov.get('pi80_cov')} | "
                f">=40 MAE={g40.get('mos_mae')} Bias={g40.get('mos_bias')} | "
                f">=60 MAE={g60.get('mos_mae')} Bias={g60.get('mos_bias')} POD={g60.get('q50_pod')} | "
                f"BUFKIT={rep['bufkit_coverage_test_pct']}%",
                flush=True,
            )

    out_dir = Path(model_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_dir / f"gust_mos_{model_key}.joblib", compress=3)
    return bundle, eval_out


def predict_bundle(
    bundle: dict[str, Any],
    feat_df: pd.DataFrame,
    target_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict (q50, q10, q90) for every row in `feat_df` for the requested `target_key`."""
    n = len(feat_df)
    p50 = np.full(n, np.nan, dtype=float)
    p10 = np.full(n, np.nan, dtype=float)
    p90 = np.full(n, np.nan, dtype=float)

    t_map = (bundle.get("targets") or {}).get(target_key) or {}
    for sid, grp_idx in feat_df.groupby("station_id").groups.items():
        art = t_map.get(str(sid))
        if art is None:
            continue
        sub = feat_df.loc[grp_idx]
        s50, s10, s90 = _predict_station_artifact(art, sub)
        pos = feat_df.index.get_indexer(grp_idx)
        p50[pos] = s50
        p10[pos] = s10
        p90[pos] = s90

    return p50, p10, p90
