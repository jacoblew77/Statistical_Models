import json
import math
import os
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

from data import log_progress

# =============================================================================
# A. Easy-to-Edit Experiment & Hyperparameter Config
# =============================================================================

BUNDLE_VERSION = "v16_multi_station_scaled"

TARGET_SPECS = {
    "subhourly": {"label": "Sub-Hourly (Raw Dots)", "window_hours": 0},
    "roll3h": {"label": "3-Hour Rolling Peak", "window_hours": 3},
}

TUNING = {
    # Extreme summit-ridge activation (ASBTP = 3,522 m; KFLG = 2,137 m)
    "extreme_elev_m": 3000.0,
    # High-Wind Specialist quantile & upper-bin sample equalization (extreme summit ridges)
    "specialist_gate_quantile": 0.58,
    "specialist_alpha_subhourly": 0.56,
    "specialist_alpha_rolling": 0.62,
    "specialist_bin_edges": (28.0, 42.0, 56.0, 70.0),
    "specialist_bin_power": 0.72,
    "specialist_max_weight_ratio": 28.0,
    # Valley / ASOS / RWIS (< 3,000 m) mixed-PBL storm specialist & tail preservation
    "valley_specialist_gate_quantile": 0.72,
    "valley_specialist_alpha_subhourly": 0.55,
    "valley_specialist_alpha_rolling": 0.57,
    "valley_specialist_bin_edges": (20.0, 28.0, 36.0, 44.0),
    "valley_specialist_bin_power": 0.60,
    "valley_specialist_max_weight_ratio": 16.0,
    "valley_tail_gate_quantile": 0.88,
    "valley_tail_max_blend": 0.58,
    "valley_cal_min_q50": 24.0,
    "valley_cal_hinge_mph": (22.0, 36.0),
    "valley_cal_quantile": {"subhourly": 0.54, "rolling": 0.55},
    "valley_cal_max_lift_mph": {"hrrr": 5.0, "gfs": 6.5},
    # All-sector bounded-intercept non-negative Ridge anchor & high-wind tail lift
    "anchor_ridge_alpha": 90.0,
    "anchor_intercept_bounds": (-4.0, 8.0),
    "tail_gate_quantile": 0.84,
    "tail_ridge_alpha": 65.0,
    "tail_intercept_bounds": (-4.0, 10.0),
    "tail_underpred_irls_boost": 1.45,
    "tail_overpred_irls_damp": 0.85,
    "tail_max_blend": 0.64,
    # Closed-loop calibration hinge above 40 mph for extreme summit ridges
    "high_regime_cal_min_q50": 44.0,
    "high_regime_cal_hinge_mph": (40.0, 58.0),
    "high_regime_cal_quantile": {"subhourly": 0.54, "rolling": 0.56},
    "high_regime_cal_max_lift_mph": {"hrrr": 6.0, "gfs": 7.5},
    # Calm-safe valley/ASOS/RWIS bias taper threshold
    "valley_bias_taper_mph": 5.0,
    # Regime-adaptive 4-bin CQR edges + minimum spread floors + physical half-width ceilings
    "cqr_edges_extreme": (20.0, 32.0, 45.0),
    "cqr_edges_valley": (10.0, 20.0, 32.0),
    "cqr_min_spread_extreme": 2.5,
    "cqr_min_spread_valley": 1.5,
    "cqr_quantile_low_high": 0.91,
    "cqr_quantile_storm_extreme": 0.915,
    "cqr_max_mult": {"hrrr": 1.15, "gfs": 0.82},
    "max_upper_halfwidth_frac": {"hrrr": 0.35, "gfs": 0.37},
    "max_lower_halfwidth_frac": {"hrrr": 0.32, "gfs": 0.33},
    # Model bundle compression (per-station bundles stay ~6-14 MB each for GitHub pushes)
    "joblib_compress": 3,
}

CANDIDATE_FEATURES = [
    # Surface, 80m, 100m, PBL decoupling & spatial neighborhood NWP kinematics
    "nwp_speed_10m", "nwp_gust_10m", "gust_excess_10m", "nwp_speed_80m", "nwp_speed_100m", "nwp_shear_100_10",
    "nwp_gust_nbhd_max", "nwp_gust_nbhd_spread", "nwp_spd80_nbhd_max", "kinematic_crest_env_mph",
    "nwp_gust_prev_3h", "nwp_gust_next_3h", "nwp_gust_ramp_rate", "nwp_gust_delta_3h",
    "nwp_gust_win6_max", "nwp_gust_win6_spread", "gust_factor_nwp", "wind_shear_80_10", "ratio_80_10",
    "pbl_decouple_idx",
    "dir_sin", "dir_cos", "dir_shift_rate_abs",
    "ne_flow_alignment", "ne_lee_mask", "ne_lee_gust_potential", "ne_lee_ridge_interaction",
    "snd_non_nne_crest_mph", "non_nne_ridge_gust_potential", "canyon_channel_cos",
    # Regional 4-point geostrophic wind & horizontal thermal gradient
    "geo_wspd_mph", "geo_wdir_sin", "geo_wdir_cos", "geo_ne_flow_mph", "geo_cross_barrier_abs",
    "geo_wspd_win6_max", "geo_wspd_delta_6h", "geo_to_sfc_ratio", "geo_grad_t2m_f_per_100km",
    # Anchor & specialist gate
    "wind_anchor_mph", "wind_gate_signal_mph",
    # Thermodynamics, radiation, pressure tendencies & GFS boundary-layer fields
    "nwp_temp_2m", "nwp_temp_80m", "nwp_lapse_80m_2m", "nwp_pres_80m", "nwp_pwat",
    "nwp_rh_2m", "dewpoint_depression_2m", "nwp_tcc",
    "has_cloud_ceiling", "nwp_cloud_ceiling_m", "ceiling_above_station_m",
    "nwp_swrad", "nwp_dlwrf", "dlwrf_tendency_3h",
    "temp_tendency_3h", "cooling_3h_proxy_f", "nwp_mslp", "mslp_tendency_3h", "mslp_tendency_6h",
    # Pre-init obs residuals, lead time, diurnal/seasonal & terrain metadata
    "decayed_obs_residual_mph", "decayed_obs_p90_residual_mph",
    "lead_hours", "init_hour_sin", "init_hour_cos", "valid_hour_sin", "valid_hour_cos",
    "month_sin", "month_cos", "nocturnal_flag", "elev_m", "is_high_ridge", "elev_diff_from_flg_m", "station_code",
    # KFLG BUFKIT vertical sounding, 500 m slab cap, Klemp-Lilly stability sandwich & 4-quadrant crest winds
    "has_bufkit_sounding", "snd_bufkit_gust_mph",
    "snd_inv_base_msl_m", "snd_inv_top_msl_m", "snd_inv_rel_crest_m", "snd_inv_rel_station_m",
    "snd_inv_strength_dtheta_k", "snd_inv_max_dtdz_k_km", "snd_inv_max_n2", "snd_inv_at_crest_score",
    "snd_slab_base_msl_m", "snd_slab_rel_crest_m", "snd_slab_rel_station_m",
    "snd_slab_dtheta_500m_k", "snd_slab_at_crest_score",
    "snd_slab_at_crest_score_win6_max", "snd_slab_at_crest_score_delta_6h",
    "snd_n_below_crest", "snd_n_at_crest", "snd_n_above_crest",
    "snd_stab_crest_to_below", "snd_stab_crest_to_above",
    "snd_wspd_3500m", "snd_wspd_3850m", "snd_wspd_4200m", "snd_wspd_5500m",
    "snd_max_wspd_3200_4400m", "snd_max_wspd_3200_4400m_win6_max", "snd_max_wspd_3200_4400m_delta_6h",
    "snd_wspd_3850m_win6_max", "snd_wspd_3850m_delta_6h",
    "snd_wdir_3850m_sin", "snd_wdir_3850m_cos",
    "snd_crest_nne_mph", "snd_crest_se_mph", "snd_crest_sw_mph", "snd_crest_nw_mph",
    "snd_u_ne_3500m", "snd_u_ne_3850m", "snd_u_ne_3850m_pos", "snd_u_ne_3850m_delta_6h",
    "snd_u_ne_4200m", "snd_ne_flow_max_3200_4500m",
    "snd_vosper_fi", "snd_nd_mtn_height", "snd_scorer_ratio", "snd_crit_layer_rel_crest_m",
    "snd_reverse_shear_flag", "snd_ne_shear_5500_3850", "snd_veer_5500_3500_deg", "snd_cir",
    "snd_ne_wave_break_idx", "snd_ne_trapped_wave_idx", "snd_any_wave_amp_idx",
    "crest_to_sfc_gust_ratio", "crest_minus_sfc_gust_mph", "post_frontal_wave_idx",
]

ANCHOR_BASE_NAMES = (
    "nwp_gust_10m",
    "nwp_gust_nbhd_max",
    "nwp_speed_80m",
    "geo_wspd_mph",
    "snd_max_wspd_3200_4400m",
    "kinematic_crest_env_mph",
    "snd_crest_nne_mph",
    "snd_crest_sw_mph",
    "snd_crest_nw_mph",
    "snd_bufkit_gust_mph",
    "wave_amp_scaled",
)

TAIL_EXTRA_NAMES = (
    "slab_crest_scaled",
    "post_frontal_scaled",
    "trapped_wave_scaled",
)

LEAD_BUCKETS = (("1_6h", 1.0, 6.0), ("7_24h", 7.0, 24.0), ("25_48h", 25.0, 48.0), ("49_120h", 49.0, 120.0))


# =============================================================================
# B. Per-Station Bundle Storage Helpers (GitHub-Safe Multi-Station Scaling)
# =============================================================================

def station_bundle_path(model_dir: str | Path, model_key: str, station_id: str) -> Path:
    return Path(model_dir) / f"gust_mos_{model_key.lower()}_{station_id}.joblib"


def bundle_covers_stations(
    model_dir: str | Path,
    model_key: str,
    station_ids: list[str],
    target_keys: list[str],
) -> bool:
    """Verify per-station `.joblib` bundles exist, match `BUNDLE_VERSION`, and cover all active targets."""
    key = model_key.lower()
    for sid in station_ids:
        p = station_bundle_path(model_dir, key, sid)
        if not p.exists():
            return False
        try:
            sb_doc = joblib.load(p)
            if sb_doc.get("version") != BUNDLE_VERSION or sb_doc.get("station_id") != sid:
                return False
            t_map = sb_doc.get("targets") or {}
            if not all(tk in t_map for tk in target_keys):
                return False
        except Exception:
            return False
    return True


def load_model_bundle(model_dir: str | Path, model_key: str, station_ids: list[str]) -> dict | None:
    """Assemble unified in-memory model bundle across `station_ids` from per-station `.joblib` files."""
    key = model_key.lower()
    targets: dict[str, dict] = {}
    target_keys: list[str] = []
    loaded_any = False

    for sid in station_ids:
        p = station_bundle_path(model_dir, key, sid)
        if not p.exists():
            continue
        sb_doc = joblib.load(p)
        loaded_any = True
        for tk, sb in (sb_doc.get("targets") or {}).items():
            if tk not in target_keys:
                target_keys.append(tk)
            targets.setdefault(tk, {})[sid] = sb

    if loaded_any:
        return {
            "model_key": key,
            "version": BUNDLE_VERSION,
            "target_keys": target_keys,
            "targets": targets,
        }

    legacy_path = Path(model_dir) / f"gust_mos_{key}.joblib"
    if legacy_path.exists():
        return joblib.load(legacy_path)
    return None


# =============================================================================
# C. Single-Pass De-Fragmented Feature Engineering
# =============================================================================

def _circ_diff(a: np.ndarray, b: float | np.ndarray) -> np.ndarray:
    return ((a - b + 180.0) % 360.0) - 180.0


def _has_col(df: pd.DataFrame, col: str, min_frac: float = 0.05) -> bool:
    return col in df.columns and float(pd.to_numeric(df[col], errors="coerce").notna().mean()) >= min_frac


def _col(df: pd.DataFrame, col: str, default: float | pd.Series) -> pd.Series:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(default)
    return default.copy() if isinstance(default, pd.Series) else pd.Series(float(default), index=df.index, dtype=float)


def _lead_offset(key_df: pd.DataFrame, val_map: dict[str, pd.Series], cols: list[str], offset_h: int) -> pd.DataFrame:
    ref_d = {"station_id": key_df["station_id"], "init_time_utc": key_df["init_time_utc"], "_li": key_df["_li"] - int(offset_h)}
    out_names = []
    for c in cols:
        nm = f"{c}_{offset_h:+d}"
        ref_d[nm] = val_map[c]
        out_names.append(nm)
    ref = pd.DataFrame(ref_d, index=key_df.index).drop_duplicates(["station_id", "init_time_utc", "_li"], keep="last")
    m = pd.merge(key_df[["station_id", "init_time_utc", "_li"]], ref, on=["station_id", "init_time_utc", "_li"], how="left")
    m.index = key_df.index
    return m[out_names]


def _frozen_obs_residuals(base_df: pd.DataFrame, obs_df: pd.DataFrame | None, is_live: bool) -> tuple[np.ndarray, np.ndarray]:
    n = len(base_df)
    if obs_df is None or obs_df.empty or n == 0:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    oc = obs_df.dropna(subset=["obs_time_utc", "obs_gust_mph"]).copy()
    if oc.empty:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    oc["hour_utc"] = pd.to_datetime(oc["obs_time_utc"], utc=True).dt.floor("h")
    hr = oc.groupby(["station_id", "hour_utc"], as_index=False)["obs_gust_mph"].agg(
        _med="median", _p90=lambda s: float(np.quantile(s, 0.90))
    )
    min_h = min(hr["hour_utc"].min(), base_df["init_time_utc"].min()) - pd.Timedelta(hours=4)
    max_h = max(hr["hour_utc"].max(), base_df["init_time_utc"].max()) + pd.Timedelta(hours=2)
    grid = pd.date_range(min_h.floor("h"), max_h.floor("h"), freq="1h", tz="UTC")

    priors = []
    for sid, grp in hr.groupby("station_id"):
        g = grp.set_index("hour_utc")[["_med", "_p90"]].reindex(grid)
        priors.append(
            pd.DataFrame(
                {
                    "station_id": sid,
                    "init_time_utc": grid,
                    "_p_med": g["_med"].shift(1).rolling(3, min_periods=1).mean().to_numpy(dtype=float),
                    "_p_p90": g["_p90"].shift(1).rolling(3, min_periods=1).mean().to_numpy(dtype=float),
                }
            )
        )
    p_lu = pd.concat(priors, ignore_index=True)
    f0 = (
        base_df.sort_values(["station_id", "init_time_utc", "lead_hours"])
        .groupby(["station_id", "init_time_utc"], as_index=False)["nwp_gust_10m"]
        .first()
        .rename(columns={"nwp_gust_10m": "_f0"})
    )
    ie = pd.merge(f0, p_lu, on=["station_id", "init_time_utc"], how="left")
    ie["_rmed"] = (ie["_p_med"] - ie["_f0"]).fillna(0.0).clip(-15.0, 45.0)
    ie["_rp90"] = (ie["_p_p90"] - ie["_f0"]).fillna(0.0).clip(-10.0, 50.0)

    j = pd.merge(
        base_df[["station_id", "init_time_utc", "lead_hours"]],
        ie[["station_id", "init_time_utc", "_rmed", "_rp90"]],
        on=["station_id", "init_time_utc"],
        how="left",
    )
    decay = np.exp(-np.maximum(0.0, j["lead_hours"].to_numpy(dtype=float)) / 12.0)
    dec_med = j["_rmed"].fillna(0.0).to_numpy(dtype=float) * decay
    dec_p90 = j["_rp90"].fillna(0.0).to_numpy(dtype=float) * decay

    if is_live:
        for sid, so in oc.groupby("station_id"):
            lt = so["obs_time_utc"].max()
            tail = so[so["obs_time_utc"] >= (lt - pd.Timedelta(hours=3))]["obs_gust_mph"]
            if tail.empty:
                continue
            sm = (base_df["station_id"] == sid).to_numpy()
            if not np.any(sm):
                continue
            idx_near = int((base_df.loc[sm, "valid_time_utc"] - lt).abs().idxmin())
            ref_g = float(base_df.loc[idx_near, "nwp_gust_10m"])
            l_med = float(np.clip(float(tail.median()) - ref_g, -15.0, 45.0))
            l_p90 = float(np.clip(float(np.quantile(tail, 0.90)) - ref_g, -10.0, 50.0))
            fm = sm & (base_df["valid_time_utc"] > lt).to_numpy()
            if np.any(fm):
                hrs = (base_df.loc[fm, "valid_time_utc"] - lt).dt.total_seconds().to_numpy(dtype=float) / 3600.0
                fd = np.exp(-np.maximum(0.0, hrs) / 12.0)
                dec_med[fm] = l_med * fd
                dec_p90[fm] = l_p90 * fd

    return dec_med, dec_p90


def build_features(nwp_df: pd.DataFrame, stations: list[dict], obs_df: pd.DataFrame | None = None, is_live: bool = False) -> pd.DataFrame:
    meta = {s["id"]: s for s in stations}
    sid_code = {sid: i for i, sid in enumerate(sorted(meta.keys()))}

    out = nwp_df.copy()
    out["init_time_utc"] = pd.to_datetime(out["init_time_utc"], utc=True, errors="coerce")
    out["lead_hours"] = pd.to_numeric(out["lead_hours"], errors="coerce").fillna(0.0)
    out["valid_time_utc"] = out["init_time_utc"] + pd.to_timedelta(out["lead_hours"], unit="h")
    out = out.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)

    li = pd.Series(np.rint(out["lead_hours"].to_numpy(dtype=float)).astype(int), index=out.index)
    key_df = pd.DataFrame({"station_id": out["station_id"], "init_time_utc": out["init_time_utc"], "_li": li}, index=out.index)
    nc: dict[str, pd.Series | np.ndarray] = {}

    elev = out["station_id"].map(lambda s: float(meta.get(s, {}).get("elevation_m", 2137.0))).astype(float)
    is_ridge = (elev >= 2800.0).astype(float)
    is_ext_row = (elev.to_numpy(dtype=float) >= float(TUNING["extreme_elev_m"]))
    nc["elev_m"] = elev
    nc["is_high_ridge"] = is_ridge
    nc["elev_diff_from_flg_m"] = elev - 2137.0
    nc["station_code"] = out["station_id"].map(sid_code).fillna(0).astype(int)

    spd10 = _col(out, "nwp_speed_10m", 0.0)
    g_col = "nwp_gust_surface" if "nwp_gust_surface" in out.columns else "nwp_gust_10m"
    g_zarr = pd.Series(np.maximum(_col(out, g_col, spd10).to_numpy(dtype=float), spd10.to_numpy(dtype=float)), index=out.index)
    spd80 = _col(out, "nwp_speed_80m", spd10 * 1.15)

    has_raw_g = (
        pd.to_numeric(out["nwp_has_raw_gust"], errors="coerce").fillna(1).to_numpy(dtype=float) > 0.5
        if "nwp_has_raw_gust" in out.columns
        else np.ones(len(out), dtype=bool)
    )
    has_bk = _has_col(out, "snd_wspd_3850m")
    bk_g_raw = pd.to_numeric(out["snd_bufkit_gust_mph"], errors="coerce") if "snd_bufkit_gust_mph" in out.columns else pd.Series(np.nan, index=out.index)
    use_bk_g = (~has_raw_g) & bk_g_raw.notna().to_numpy()

    gust10 = pd.Series(
        np.where(use_bk_g, np.maximum(bk_g_raw.fillna(0.0).to_numpy(dtype=float), spd10.to_numpy(dtype=float)), g_zarr.to_numpy(dtype=float)),
        index=out.index,
    )
    nc["raw_gust_source"] = np.where(has_raw_g, "zarr_gust", np.where(use_bk_g, "bufkit_gust", "zarr_10m_wind"))

    nbhd_max = pd.Series(np.maximum(_col(out, "nwp_gust_nbhd_max", gust10).to_numpy(dtype=float), gust10.to_numpy(dtype=float)), index=out.index)
    nbhd_spr = pd.Series(np.maximum(0.0, _col(out, "nwp_gust_nbhd_spread", nbhd_max - gust10).to_numpy(dtype=float)), index=out.index)
    spd80_mx = pd.Series(np.maximum(_col(out, "nwp_spd80_nbhd_max", spd80).to_numpy(dtype=float), spd80.to_numpy(dtype=float)), index=out.index)

    t2m = _col(out, "nwp_temp_2m", 40.0)
    rh2m = _col(out, "nwp_rh_2m", 45.0).clip(0.0, 100.0)
    td2m = _col(out, "nwp_dewpoint_2m", t2m - 12.0)
    mslp = _col(out, "nwp_mslp", 1013.25)
    swrad = _col(out, "nwp_swrad", 0.0).clip(0.0, 1365.0)
    tcc = _col(out, "nwp_tcc", 0.0).clip(0.0, 100.0)
    dir_s = _col(out, "nwp_dir_10m", 240.0)
    dir_deg = dir_s.to_numpy(dtype=float)

    nc.update({
        "nwp_speed_10m": spd10, "nwp_gust_10m": gust10, "gust_excess_10m": gust10 - spd10, "nwp_speed_80m": spd80,
        "nwp_gust_nbhd_max": nbhd_max, "nwp_gust_nbhd_spread": nbhd_spr, "nwp_spd80_nbhd_max": spd80_mx,
        "nwp_temp_2m": t2m, "nwp_rh_2m": rh2m, "dewpoint_depression_2m": np.clip((t2m - td2m).to_numpy(dtype=float), 0.0, 80.0),
        "nwp_tcc": tcc, "nwp_swrad": swrad, "nwp_mslp": mslp,
    })

    geo_spd = _col(out, "geo_wspd_mph", spd80).clip(0.0, 180.0)
    geo_dir = _col(out, "geo_wdir_deg", dir_s).to_numpy(dtype=float)
    geo_ne_cos = np.cos(np.deg2rad(_circ_diff(geo_dir, 35.0)))
    geo_ne = pd.Series(geo_ne_cos * geo_spd.to_numpy(dtype=float), index=out.index)
    nc.update({
        "geo_wspd_mph": geo_spd, "geo_wdir_sin": np.sin(np.deg2rad(geo_dir)), "geo_wdir_cos": np.cos(np.deg2rad(geo_dir)),
        "geo_ne_flow_mph": geo_ne, "geo_cross_barrier_abs": np.abs(geo_ne_cos) * geo_spd.to_numpy(dtype=float),
        "geo_to_sfc_ratio": geo_spd.to_numpy(dtype=float) / (spd10.to_numpy(dtype=float) + 2.0),
        "geo_grad_t2m_f_per_100km": _col(out, "geo_grad_t2m_f_per_100km", 0.0).clip(0.0, 40.0),
    })

    if "nwp_cloud_ceiling_m" in out.columns:
        cr = pd.to_numeric(out["nwp_cloud_ceiling_m"], errors="coerce")
        cf = cr.fillna(15000.0).clip(0.0, 15000.0)
        nc["has_cloud_ceiling"] = cr.notna().astype(float)
        nc["nwp_cloud_ceiling_m"] = cf
        nc["ceiling_above_station_m"] = np.clip((cf - elev).to_numpy(dtype=float), -500.0, 13000.0)

    has_dlw = _has_col(out, "nwp_dlwrf")
    dlwrf = _col(out, "nwp_dlwrf", 280.0) if has_dlw else None
    if has_dlw and dlwrf is not None:
        nc["nwp_dlwrf"] = dlwrf
    if _has_col(out, "nwp_temp_80m"):
        t80 = _col(out, "nwp_temp_80m", t2m)
        nc["nwp_temp_80m"] = t80
        nc["nwp_lapse_80m_2m"] = t2m - t80
    if _has_col(out, "nwp_pres_80m"):
        nc["nwp_pres_80m"] = _col(out, "nwp_pres_80m", 780.0)
    has_s100 = _has_col(out, "nwp_speed_100m")
    spd100 = _col(out, "nwp_speed_100m", spd80) if has_s100 else None
    if has_s100 and spd100 is not None:
        nc["nwp_speed_100m"] = spd100
        nc["nwp_shear_100_10"] = spd100 - spd10
    if _has_col(out, "nwp_pwat"):
        nc["nwp_pwat"] = _col(out, "nwp_pwat", 10.0)

    cfb_arr = np.maximum(spd80_mx.to_numpy(dtype=float), geo_spd.to_numpy(dtype=float))
    cfb = pd.Series(cfb_arr, index=out.index)
    fb_nne = pd.Series(np.maximum(0.0, cfb_arr * np.cos(np.deg2rad(_circ_diff(geo_dir, 35.0)))), index=out.index)
    fb_se = pd.Series(np.maximum(0.0, cfb_arr * np.cos(np.deg2rad(_circ_diff(geo_dir, 125.0)))), index=out.index)
    fb_sw = pd.Series(np.maximum(0.0, cfb_arr * np.cos(np.deg2rad(_circ_diff(geo_dir, 215.0)))), index=out.index)
    fb_nw = pd.Series(np.maximum(0.0, cfb_arr * np.cos(np.deg2rad(_circ_diff(geo_dir, 305.0)))), index=out.index)

    snd_bkg = _col(out, "snd_bufkit_gust_mph", gust10).clip(0.0, 140.0)
    snd_w38 = _col(out, "snd_wspd_3850m", cfb).clip(0.0, 160.0)
    snd_mc = _col(out, "snd_max_wspd_3200_4400m", snd_w38).clip(0.0, 175.0)
    snd_crest_nne = _col(out, "snd_crest_nne_mph", fb_nne).clip(0.0, 160.0)
    snd_crest_se = _col(out, "snd_crest_se_mph", fb_se).clip(0.0, 160.0)
    snd_crest_sw = _col(out, "snd_crest_sw_mph", fb_sw).clip(0.0, 160.0)
    snd_crest_nw = _col(out, "snd_crest_nw_mph", fb_nw).clip(0.0, 160.0)
    snd_une = _col(out, "snd_u_ne_3850m", geo_ne).clip(-160.0, 160.0)
    snd_slab = _col(out, "snd_slab_at_crest_score", 0.5).clip(0.0, 35.0)
    snd_wave_amp = _col(out, "snd_any_wave_amp_idx", 0.0).clip(0.0, 4000.0)
    snd_trap_wave = _col(out, "snd_ne_trapped_wave_idx", 0.0).clip(0.0, 5000.0)

    kin_crest_env = np.maximum.reduce([
        nbhd_max.to_numpy(dtype=float),
        spd80_mx.to_numpy(dtype=float),
        0.90 * snd_mc.to_numpy(dtype=float),
        snd_bkg.to_numpy(dtype=float),
    ])
    non_nne_crest = np.hypot(snd_crest_sw.to_numpy(dtype=float), snd_crest_nw.to_numpy(dtype=float))
    nc["kinematic_crest_env_mph"] = kin_crest_env
    nc["snd_non_nne_crest_mph"] = non_nne_crest
    nc["non_nne_ridge_gust_potential"] = non_nne_crest * is_ridge.to_numpy(dtype=float)

    if has_bk:
        inv_b = _col(out, "snd_inv_base_msl_m", 4500.0).clip(2200.0, 7000.0)
        slab_b = _col(out, "snd_slab_base_msl_m", inv_b).clip(2200.0, 7000.0)
        une_pos = np.maximum(0.0, snd_une.to_numpy(dtype=float))

        nc.update({
            "has_bufkit_sounding": pd.to_numeric(out["snd_wspd_3850m"], errors="coerce").notna().astype(float),
            "snd_bufkit_gust_mph": snd_bkg,
            "snd_inv_base_msl_m": inv_b,
            "snd_inv_top_msl_m": _col(out, "snd_inv_top_msl_m", inv_b + 300.0).clip(2200.0, 8000.0),
            "snd_inv_rel_crest_m": _col(out, "snd_inv_rel_crest_m", inv_b - 3851.0),
            "snd_inv_rel_station_m": inv_b - elev,
            "snd_inv_strength_dtheta_k": _col(out, "snd_inv_strength_dtheta_k", 1.5).clip(0.0, 35.0),
            "snd_inv_max_dtdz_k_km": _col(out, "snd_inv_max_dtdz_k_km", -5.0).clip(-15.0, 50.0),
            "snd_inv_max_n2": _col(out, "snd_inv_max_n2", 1.5e-4).clip(0.0, 0.005),
            "snd_inv_at_crest_score": _col(out, "snd_inv_at_crest_score", 0.5).clip(0.0, 35.0),
            "snd_slab_base_msl_m": slab_b,
            "snd_slab_rel_crest_m": _col(out, "snd_slab_rel_crest_m", slab_b - 3851.0),
            "snd_slab_rel_station_m": slab_b - elev,
            "snd_slab_dtheta_500m_k": _col(out, "snd_slab_dtheta_500m_k", 1.5).clip(0.0, 35.0),
            "snd_slab_at_crest_score": snd_slab,
            "snd_n_below_crest": _col(out, "snd_n_below_crest", 0.01).clip(0.002, 0.05),
            "snd_n_at_crest": _col(out, "snd_n_at_crest", 0.01).clip(0.002, 0.05),
            "snd_n_above_crest": _col(out, "snd_n_above_crest", 0.01).clip(0.002, 0.05),
            "snd_stab_crest_to_below": _col(out, "snd_stab_crest_to_below", 1.0).clip(0.1, 8.0),
            "snd_stab_crest_to_above": _col(out, "snd_stab_crest_to_above", 1.0).clip(0.1, 8.0),
            "snd_wspd_3500m": _col(out, "snd_wspd_3500m", cfb).clip(0.0, 160.0),
            "snd_wspd_3850m": snd_w38,
            "snd_wspd_4200m": _col(out, "snd_wspd_4200m", snd_w38).clip(0.0, 160.0),
            "snd_wspd_5500m": _col(out, "snd_wspd_5500m", snd_w38).clip(0.0, 180.0),
            "snd_max_wspd_3200_4400m": snd_mc,
            "snd_wdir_3850m_sin": _col(out, "snd_wdir_3850m_sin", pd.Series(nc["geo_wdir_sin"], index=out.index)).clip(-1.0, 1.0),
            "snd_wdir_3850m_cos": _col(out, "snd_wdir_3850m_cos", pd.Series(nc["geo_wdir_cos"], index=out.index)).clip(-1.0, 1.0),
            "snd_crest_nne_mph": snd_crest_nne,
            "snd_crest_se_mph": snd_crest_se,
            "snd_crest_sw_mph": snd_crest_sw,
            "snd_crest_nw_mph": snd_crest_nw,
            "snd_u_ne_3500m": _col(out, "snd_u_ne_3500m", geo_ne).clip(-160.0, 160.0),
            "snd_u_ne_3850m": snd_une,
            "snd_u_ne_3850m_pos": une_pos,
            "snd_u_ne_4200m": _col(out, "snd_u_ne_4200m", snd_une).clip(-160.0, 160.0),
            "snd_ne_flow_max_3200_4500m": _col(out, "snd_ne_flow_max_3200_4500m", snd_une).clip(-160.0, 160.0),
            "snd_vosper_fi": _col(out, "snd_vosper_fi", 0.5).clip(0.0, 5.0),
            "snd_nd_mtn_height": _col(out, "snd_nd_mtn_height", 2.0).clip(0.0, 15.0),
            "snd_scorer_ratio": _col(out, "snd_scorer_ratio", 1.0).clip(0.0, 10.0),
            "snd_crit_layer_rel_crest_m": _col(out, "snd_crit_layer_rel_crest_m", 6000.0).clip(0.0, 6000.0),
            "snd_reverse_shear_flag": _col(out, "snd_reverse_shear_flag", 0.0).clip(0.0, 1.0),
            "snd_ne_shear_5500_3850": _col(out, "snd_ne_shear_5500_3850", 0.0).clip(-160.0, 160.0),
            "snd_veer_5500_3500_deg": _col(out, "snd_veer_5500_3500_deg", 0.0).clip(-180.0, 180.0),
            "snd_cir": _col(out, "snd_cir", 1.0).clip(0.0, 10.0),
            "snd_ne_wave_break_idx": _col(out, "snd_ne_wave_break_idx", 0.0).clip(0.0, 2000.0),
            "snd_ne_trapped_wave_idx": snd_trap_wave,
            "snd_any_wave_amp_idx": snd_wave_amp,
            "crest_to_sfc_gust_ratio": np.clip(snd_mc.to_numpy(dtype=float) / (gust10.to_numpy(dtype=float) + 3.0), 0.0, 15.0),
            "crest_minus_sfc_gust_mph": snd_mc.to_numpy(dtype=float) - gust10.to_numpy(dtype=float),
        })
    else:
        nc.update({
            "has_bufkit_sounding": np.zeros(len(out), dtype=float),
            "snd_bufkit_gust_mph": snd_bkg,
            "snd_max_wspd_3200_4400m": snd_mc,
            "snd_crest_nne_mph": snd_crest_nne,
            "snd_crest_sw_mph": snd_crest_sw,
            "snd_crest_nw_mph": snd_crest_nw,
            "snd_any_wave_amp_idx": snd_wave_amp,
            "snd_ne_trapped_wave_idx": snd_trap_wave,
            "snd_slab_at_crest_score": snd_slab,
        })

    step_df = pd.DataFrame({"station_id": out["station_id"], "init_time_utc": out["init_time_utc"], "lead_hours": out["lead_hours"], "g": gust10, "d": dir_s}, index=out.index)
    tgrp = step_df.groupby(["station_id", "init_time_utc"], sort=False)
    dt_p = (step_df["lead_hours"] - tgrp["lead_hours"].shift(1)).fillna(1.0).clip(lower=1.0).to_numpy(dtype=float)
    nc["nwp_gust_ramp_rate"] = (gust10.to_numpy(dtype=float) - tgrp["g"].shift(1).fillna(gust10).to_numpy(dtype=float)) / dt_p
    nc["dir_shift_rate_abs"] = np.abs(_circ_diff(dir_deg, tgrp["d"].shift(1).fillna(dir_s).to_numpy(dtype=float))) / dt_p

    vmap: dict[str, pd.Series] = {"g": gust10, "t": t2m, "p": mslp, "geo": geo_spd}
    cm3, cp3, cm6 = ["g", "t", "p", "geo"], ["g", "geo"], ["p", "geo"]
    if has_dlw and dlwrf is not None:
        vmap["dlw"] = dlwrf
        cm3.append("dlw")
    if has_bk:
        vmap.update({"w38": snd_w38, "mc": snd_mc, "une": snd_une, "sl": snd_slab})
        cm3.extend(["w38", "mc", "sl"])
        cp3.extend(["w38", "mc", "sl"])
        cm6.extend(["w38", "mc", "une", "sl"])

    om3 = _lead_offset(key_df, vmap, cm3, -3)
    op3 = _lead_offset(key_df, vmap, cp3, +3)
    om6 = _lead_offset(key_df, vmap, cm6, -6)

    gm3, gp3 = om3["g_-3"].fillna(gust10), op3["g_+3"].fillna(gust10)
    gw_max = np.maximum(np.maximum(gm3.to_numpy(dtype=float), gust10.to_numpy(dtype=float)), gp3.to_numpy(dtype=float))
    gw_min = np.minimum(np.minimum(gm3.to_numpy(dtype=float), gust10.to_numpy(dtype=float)), gp3.to_numpy(dtype=float))
    tt3 = t2m - om3["t_-3"].fillna(t2m)
    pt3 = mslp - om3["p_-3"].fillna(mslp)
    pt6 = mslp - om6["p_-6"].fillna(mslp)

    nc.update({
        "nwp_gust_prev_3h": gm3, "nwp_gust_next_3h": gp3, "nwp_gust_delta_3h": gust10 - gm3,
        "nwp_gust_win6_max": gw_max, "nwp_gust_win6_spread": gw_max - gw_min,
        "geo_wspd_win6_max": np.maximum(np.maximum(om3["geo_-3"].fillna(geo_spd).to_numpy(dtype=float), geo_spd.to_numpy(dtype=float)), op3["geo_+3"].fillna(geo_spd).to_numpy(dtype=float)),
        "geo_wspd_delta_6h": geo_spd - om6["geo_-6"].fillna(geo_spd),
        "temp_tendency_3h": tt3, "mslp_tendency_3h": pt3, "mslp_tendency_6h": pt6,
        "post_frontal_wave_idx": np.clip(
            np.maximum(0.0, pt6.to_numpy(dtype=float)) * np.maximum(0.0, -tt3.to_numpy(dtype=float) + 1.0) * snd_slab.to_numpy(dtype=float),
            0.0,
            2000.0,
        ),
    })
    if has_dlw and dlwrf is not None:
        nc["dlwrf_tendency_3h"] = dlwrf - om3["dlw_-3"].fillna(dlwrf)

    if has_bk:
        nc.update({
            "snd_wspd_3850m_win6_max": np.maximum(np.maximum(om3["w38_-3"].fillna(snd_w38).to_numpy(dtype=float), snd_w38.to_numpy(dtype=float)), op3["w38_+3"].fillna(snd_w38).to_numpy(dtype=float)),
            "snd_wspd_3850m_delta_6h": snd_w38 - om6["w38_-6"].fillna(snd_w38),
            "snd_u_ne_3850m_delta_6h": snd_une - om6["une_-6"].fillna(snd_une),
            "snd_max_wspd_3200_4400m_win6_max": np.maximum(np.maximum(om3["mc_-3"].fillna(snd_mc).to_numpy(dtype=float), snd_mc.to_numpy(dtype=float)), op3["mc_+3"].fillna(snd_mc).to_numpy(dtype=float)),
            "snd_max_wspd_3200_4400m_delta_6h": snd_mc - om6["mc_-6"].fillna(snd_mc),
            "snd_slab_at_crest_score_win6_max": np.maximum(np.maximum(om3["sl_-3"].fillna(snd_slab).to_numpy(dtype=float), snd_slab.to_numpy(dtype=float)), op3["sl_+3"].fillna(snd_slab).to_numpy(dtype=float)),
            "snd_slab_at_crest_score_delta_6h": snd_slab - om6["sl_-6"].fillna(snd_slab),
        })

    ne_al = np.cos(np.deg2rad(_circ_diff(dir_deg, 35.0)))
    ne_m = np.clip(ne_al, 0.0, 1.0)
    ih = out["init_time_utc"].dt.hour.to_numpy(dtype=float)
    vh = out["valid_time_utc"].dt.hour.to_numpy(dtype=float)
    vm = out["valid_time_utc"].dt.month.to_numpy(dtype=float)
    noct = ((vh >= 2) & (vh <= 13)).astype(float)
    shear_80_10 = spd80 - spd10

    nc.update({
        "gust_factor_nwp": gust10.to_numpy(dtype=float) / (spd10.to_numpy(dtype=float) + 1.0),
        "wind_shear_80_10": shear_80_10,
        "ratio_80_10": spd80.to_numpy(dtype=float) / np.maximum(spd10.to_numpy(dtype=float), 0.5),
        "pbl_decouple_idx": noct * (1.0 - tcc.to_numpy(dtype=float) / 100.0) * np.maximum(0.0, shear_80_10.to_numpy(dtype=float)),
        "dir_sin": np.sin(np.deg2rad(dir_deg)), "dir_cos": np.cos(np.deg2rad(dir_deg)),
        "ne_flow_alignment": ne_al, "ne_lee_mask": ne_m,
        "ne_lee_gust_potential": ne_m * gust10.to_numpy(dtype=float),
        "ne_lee_ridge_interaction": ne_m * is_ridge.to_numpy(dtype=float) * spd10.to_numpy(dtype=float),
        "canyon_channel_cos": np.cos(np.deg2rad(_circ_diff(dir_deg, 315.0))),
        "init_hour_sin": np.sin(2.0 * np.pi * ih / 24.0), "init_hour_cos": np.cos(2.0 * np.pi * ih / 24.0),
        "valid_hour_sin": np.sin(2.0 * np.pi * vh / 24.0), "valid_hour_cos": np.cos(2.0 * np.pi * vh / 24.0),
        "month_sin": np.sin(2.0 * np.pi * vm / 12.0), "month_cos": np.cos(2.0 * np.pi * vm / 12.0),
        "nocturnal_flag": noct,
        "cooling_3h_proxy_f": np.maximum(0.0, -tt3.to_numpy(dtype=float)) * (0.5 + 0.5 * noct),
        "wind_anchor_mph": gust10.to_numpy(dtype=float).copy(),
    })

    gate_ext = np.maximum.reduce([
        gust10.to_numpy(dtype=float),
        nbhd_max.to_numpy(dtype=float),
        spd80_mx.to_numpy(dtype=float),
        0.78 * geo_spd.to_numpy(dtype=float),
        0.92 * snd_w38.to_numpy(dtype=float),
        0.95 * snd_mc.to_numpy(dtype=float),
        snd_bkg.to_numpy(dtype=float),
        1.05 * snd_crest_nne.to_numpy(dtype=float),
        0.95 * non_nne_crest,
    ])
    gate_val = np.maximum.reduce([
        gust10.to_numpy(dtype=float),
        nbhd_max.to_numpy(dtype=float),
        spd80.to_numpy(dtype=float),
        snd_bkg.to_numpy(dtype=float),
    ])
    if has_s100 and spd100 is not None:
        s100_arr = spd100.to_numpy(dtype=float)
        gate_ext = np.maximum(gate_ext, s100_arr)
        gate_val = np.maximum(gate_val, s100_arr)
    nc["wind_gate_signal_mph"] = np.where(is_ext_row, gate_ext, gate_val)

    res_base = pd.DataFrame(
        {"station_id": out["station_id"], "init_time_utc": out["init_time_utc"], "valid_time_utc": out["valid_time_utc"], "lead_hours": out["lead_hours"], "nwp_gust_10m": gust10},
        index=out.index,
    )
    d_med, d_p90 = _frozen_obs_residuals(res_base, obs_df=obs_df, is_live=is_live)
    nc["decayed_obs_residual_mph"] = d_med
    nc["decayed_obs_p90_residual_mph"] = d_p90

    keep = [c for c in out.columns if c not in nc]
    return pd.concat([out[keep], pd.DataFrame(nc, index=out.index)], axis=1).copy()


def active_feature_cols(df: pd.DataFrame) -> list[str]:
    cols = []
    for c in CANDIDATE_FEATURES:
        if c not in df.columns:
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.isna().all():
            continue
        if c not in {"wind_anchor_mph", "wind_gate_signal_mph"} and int(s.nunique(dropna=True)) <= 1:
            continue
        cols.append(c)
    return cols


# =============================================================================
# D. Multi-Window Target Builder (subhourly & roll3h)
# =============================================================================

def build_target_obs_table(obs_df: pd.DataFrame, target_key: str) -> pd.DataFrame:
    if target_key not in TARGET_SPECS:
        raise ValueError(f"Unknown target_key '{target_key}'. Valid: {list(TARGET_SPECS)}")

    win_h = int(TARGET_SPECS[target_key]["window_hours"])
    sub = obs_df.copy()
    sub["hour_utc"] = pd.to_datetime(sub["obs_time_utc"], utc=True).dt.floor("h")
    sub["hour_obs_count"] = sub.groupby(["station_id", "hour_utc"])["obs_gust_mph"].transform("count")

    if win_h == 0:
        return sub[["station_id", "obs_time_utc", "hour_utc", "obs_gust_mph", "hour_obs_count"]].copy()

    hourly = (
        sub.groupby(["station_id", "hour_utc"], as_index=False)
        .agg(_hmax=("obs_gust_mph", "max"), hour_obs_count=("hour_obs_count", "max"))
        .sort_values(["station_id", "hour_utc"])
    )
    parts = []
    for sid, grp in hourly.groupby("station_id", sort=False):
        g = grp.sort_values("hour_utc").set_index("hour_utc")
        idx = pd.date_range(g.index.min(), g.index.max(), freq="1h", tz="UTC")
        re = g.reindex(idx)
        rmax = re["_hmax"].rolling(win_h, min_periods=1).max()
        keep = re["_hmax"].notna()
        parts.append(
            pd.DataFrame(
                {
                    "station_id": sid,
                    "hour_utc": idx[keep],
                    "obs_gust_mph": rmax[keep].to_numpy(dtype=float),
                    "hour_obs_count": re.loc[keep, "hour_obs_count"].fillna(1.0).to_numpy(dtype=float),
                }
            )
        )
    return pd.concat(parts, ignore_index=True).sort_values(["station_id", "hour_utc"]).reset_index(drop=True) if parts else pd.DataFrame()


# =============================================================================
# E. Quantile MOS + Regime-Isolated Ridge Tail + Closed-Loop Calibration
# =============================================================================

def _make_lgbm(alpha: float, specialist: bool, is_extreme: bool) -> LGBMRegressor:
    if is_extreme:
        n_est = 450 if specialist else 320
        n_leaves = 75 if specialist else 45
        min_child = 8 if specialist else 25
        reg_l = 1.2 if specialist else 1.5
        m_bin = 191 if specialist else 127
    else:
        # Leaner trees for 5-min ASOS / 10-min RWIS prevent noise overfitting & keep bundles ~6-8 MB/station
        n_est = 320 if specialist else 280
        n_leaves = 45 if specialist else 35
        min_child = 18 if specialist else 30
        reg_l = 1.8 if specialist else 2.2
        m_bin = 127

    return LGBMRegressor(
        objective="quantile",
        alpha=alpha,
        n_estimators=n_est,
        learning_rate=0.045,
        num_leaves=n_leaves,
        min_child_samples=min_child,
        reg_lambda=reg_l,
        colsample_bytree=0.78,
        subsample=0.85,
        subsample_freq=1,
        max_bin=m_bin,
        n_jobs=int(os.environ.get("LGBM_N_JOBS", "-1")),
        random_state=42,
        verbose=-1,
    )


def _num_arr(df: pd.DataFrame, col: str) -> np.ndarray:
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce").fillna(0.0).to_numpy(dtype=float)
    return np.zeros(len(df), dtype=float)


def _anchor_matrix(df: pd.DataFrame, extra_tail: bool = False, is_extreme: bool = True) -> np.ndarray:
    """
    Build linear kinematics matrix for bounded non-negative Ridge anchor & high-wind tail.
    For valley/ASOS/RWIS stations (`is_extreme=False`), high-altitude 3,850 m crest/wave columns
    are masked to zero so decoupled jets aloft never leak into valley floor linear baselines.
    """
    n = len(df)
    z = np.zeros(n, dtype=float)
    cols = [
        _num_arr(df, "nwp_gust_10m"),
        _num_arr(df, "nwp_gust_nbhd_max"),
        _num_arr(df, "nwp_speed_80m"),
        _num_arr(df, "geo_wspd_mph"),
        _num_arr(df, "snd_max_wspd_3200_4400m") if is_extreme else z,
        _num_arr(df, "kinematic_crest_env_mph") if is_extreme else z,
        _num_arr(df, "snd_crest_nne_mph") if is_extreme else z,
        _num_arr(df, "snd_crest_sw_mph") if is_extreme else z,
        _num_arr(df, "snd_crest_nw_mph") if is_extreme else z,
        _num_arr(df, "snd_bufkit_gust_mph"),
        np.clip(_num_arr(df, "snd_any_wave_amp_idx") / 15.0, 0.0, 45.0) if is_extreme else z,
    ]
    if extra_tail:
        cols.extend([
            np.clip(_num_arr(df, "snd_slab_at_crest_score"), 0.0, 35.0) if is_extreme else z,
            np.clip(_num_arr(df, "post_frontal_wave_idx") / 45.0, 0.0, 40.0) if is_extreme else z,
            np.clip(_num_arr(df, "snd_ne_trapped_wave_idx") / 40.0, 0.0, 45.0) if is_extreme else z,
        ])
    return np.nan_to_num(np.column_stack(cols), nan=0.0, posinf=180.0, neginf=0.0)


def _bin_weights(y: np.ndarray, base_w: np.ndarray, edges: tuple[float, ...], power: float, max_ratio: float) -> np.ndarray:
    bins = np.digitize(y, bins=np.asarray(edges, dtype=float), right=False)
    nb = len(edges) + 1
    mass = np.array([float(np.sum(base_w[bins == b])) if np.any(bins == b) else 0.0 for b in range(nb)])
    pos = mass[mass > 0.0]
    if len(pos) == 0:
        return np.ones(len(y), dtype=float)
    ref = float(np.max(pos))
    mult = np.array([float(np.clip((ref / mass[b]) ** power, 1.0, max_ratio)) if mass[b] > 0.0 else 1.0 for b in range(nb)])
    return mult[bins]


def _sector_balanced_weights(df: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
    y = df["obs_gust_mph"].to_numpy(dtype=float)
    nne = _num_arr(df, "snd_crest_nne_mph")
    non_nne = np.maximum(_num_arr(df, "snd_crest_sw_mph"), _num_arr(df, "snd_crest_nw_mph"))
    hi = y >= 35.0
    m_nne = hi & (nne >= non_nne)
    m_other = hi & (non_nne > nne)
    w_nne = float(np.sum(weights[m_nne]))
    w_other = float(np.sum(weights[m_other]))
    if w_nne <= 0.0 or w_other <= 0.0:
        return weights
    out = weights.copy()
    if w_other < w_nne:
        out[m_other] *= float(np.clip(math.sqrt(w_nne / w_other), 1.0, 2.5))
    else:
        out[m_nne] *= float(np.clip(math.sqrt(w_other / w_nne), 1.0, 2.5))
    return out


def _fit_bounded_nonneg_ridge(
    X: np.ndarray,
    y: np.ndarray,
    sw: np.ndarray,
    alpha: float,
    bounds: tuple[float, float],
    asym_boost: tuple[float, float] | None = None,
) -> tuple[float, list[float]]:
    lo_a, hi_a = float(bounds[0]), float(bounds[1])

    def _solve_once(weights: np.ndarray) -> tuple[float, np.ndarray]:
        reg = Ridge(alpha=alpha, positive=True, fit_intercept=True).fit(X, y, sample_weight=weights)
        a_val = float(reg.intercept_)
        if lo_a <= a_val <= hi_a:
            return a_val, np.maximum(0.0, reg.coef_)
        a_clamped = float(np.clip(a_val, lo_a, hi_a))
        reg_sl = Ridge(alpha=alpha, positive=True, fit_intercept=False).fit(
            X, np.maximum(0.0, y - a_clamped), sample_weight=weights
        )
        return a_clamped, np.maximum(0.0, reg_sl.coef_)

    a1, c1 = _solve_once(sw)
    if asym_boost is not None:
        pred1 = a1 + X @ c1
        up_b, dn_b = float(asym_boost[0]), float(asym_boost[1])
        sw2 = sw * np.where(y > pred1, up_b, dn_b)
        a1, c1 = _solve_once(sw2)

    return round(a1, 4), [round(float(c), 4) for c in c1]


def _w_quantile(vals: np.ndarray, q: float, w: np.ndarray) -> float:
    ok = np.isfinite(vals) & np.isfinite(w) & (w > 0.0)
    if not np.any(ok):
        return 0.0
    v, wt = vals[ok], w[ok]
    o = np.argsort(v)
    v, wt = v[o], wt[o]
    cw = np.cumsum(wt)
    return float(np.interp(float(np.clip(q, 0.0, 1.0)), (cw - 0.5 * wt) / float(cw[-1]), v))


def _embargoed_split(
    df: pd.DataFrame,
    model_key: str,
    canon_inits: np.ndarray | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """
    Chronological 85/15 holdout + 12-block embargoed calibration split anchored to `canon_inits`
    so adding or removing stations never shifts `test_start_utc` or calibration block boundaries.
    """
    emb_h = 48.0 if model_key == "hrrr" else 120.0
    emb_td = pd.Timedelta(hours=emb_h)
    guard = pd.Timedelta(hours=6)

    inits = np.sort(canon_inits) if (canon_inits is not None and len(canon_inits) >= 10) else np.sort(df["init_time_utc"].unique())
    i_test = max(6, int(len(inits) * 0.85))
    test_start = pd.Timestamp(inits[i_test])
    test_df = df[df["init_time_utc"] >= test_start].copy()

    pool_raw = df[df["init_time_utc"] < test_start]
    pool_emb = pool_raw[pool_raw["valid_time_utc"] < test_start]
    pool = pool_emb.copy() if len(pool_emb) >= max(500, int(0.5 * len(pool_raw))) else pool_raw.copy()

    pool_inits = inits[:i_test]
    pmin = pd.Timestamp(pool_inits[0]) if len(pool_inits) > 0 else pd.Timestamp(pool["init_time_utc"].min())
    pmax = pd.Timestamp(pool_inits[-1]) if len(pool_inits) > 0 else pd.Timestamp(pool["init_time_utc"].max())
    span_d = max(1.0, (pmax - pmin).total_seconds() / 86400.0)
    n_blocks = max(3, min(12, int(round((span_d * 0.165) / 6.0))))
    stride_td = (pmax - pmin) / n_blocks
    b_td = pd.Timedelta(days=6.0)

    cal_m = np.zeros(len(pool), dtype=bool)
    excl_m = np.zeros(len(pool), dtype=bool)
    is_s, vs_s = pool["init_time_utc"], pool["valid_time_utc"]

    for k in range(n_blocks):
        mid = pmin + stride_td * (k + 0.5)
        bs = max(pmin + pd.Timedelta(days=2), mid - b_td / 2)
        be = min(pmax - pd.Timedelta(hours=12), bs + b_td)
        if be <= bs + pd.Timedelta(days=2):
            continue
        in_b = ((is_s >= bs) & (is_s < be)).to_numpy()
        cal_m |= in_b
        excl_m |= in_b | ((is_s >= bs) & (is_s < be + emb_td)).to_numpy() | ((vs_s >= bs - guard) & (vs_s < be + emb_td)).to_numpy()

    return pool.loc[~excl_m].copy(), pool.loc[cal_m].copy(), test_df, {
        "embargo_hours": emb_h,
        "n_cal_blocks": n_blocks,
        "test_start_utc": test_start.isoformat(),
    }


def _apply_high_regime_hinge(
    hinge_cfg: dict | None,
    q50: np.ndarray,
    q10: np.ndarray,
    q90: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not hinge_cfg or float(hinge_cfg.get("lift_mph", 0.0)) <= 0.0:
        return q50, q10, q90
    h_lo = float(hinge_cfg["hinge_lo"])
    h_hi = max(h_lo + 1.0, float(hinge_cfg["hinge_hi"]))
    max_lift = float(hinge_cfg["lift_mph"])
    ramp = np.clip((q50 - h_lo) / (h_hi - h_lo), 0.0, 1.0)
    delta = ramp * max_lift
    q50_n = np.clip(q50 + delta, 0.0, 120.0)
    q10_n = np.clip(q10 + 0.60 * delta, 0.0, q50_n)
    q90_n = np.maximum(q50_n, q90 + 0.90 * delta)
    return q50_n, q10_n, q90_n


def _fit_station_target(
    tr: pd.DataFrame,
    cal: pd.DataFrame,
    station: dict,
    model_key: str,
    target_key: str,
) -> tuple[dict, dict]:
    if len(cal) < 25 and len(tr) >= 100:
        cal = tr.iloc[int(len(tr) * 0.85) :].copy()

    is_extreme = float(station.get("elevation_m", 2137.0)) >= float(TUNING["extreme_elev_m"])
    is_rolling = int(TARGET_SPECS[target_key]["window_hours"]) > 0
    if is_extreme:
        spec_alpha = float(TUNING["specialist_alpha_rolling"] if is_rolling else TUNING["specialist_alpha_subhourly"])
    else:
        spec_alpha = float(TUNING["valley_specialist_alpha_rolling"] if is_rolling else TUNING["valley_specialist_alpha_subhourly"])

    y_tr = tr["obs_gust_mph"].to_numpy(dtype=float)
    base_w = (1.0 / np.maximum(1.0, tr["hour_obs_count"].to_numpy(dtype=float))) * (
        1.0 / np.maximum(1.0, tr["init_lead_density"].to_numpy(dtype=float))
    )

    # 1. Bounded-intercept non-negative Ridge wind anchor (all-sector crest+sfc on ridges; sfc/PBL-only in valleys)
    Xa_tr = _anchor_matrix(tr, extra_tail=False, is_extreme=is_extreme)
    if is_extreme:
        sw_anc = _sector_balanced_weights(tr, base_w * _bin_weights(y_tr, base_w, (15.0, 30.0, 45.0, 60.0), 1.0, 26.0))
    else:
        sw_anc = base_w * _bin_weights(y_tr, base_w, (12.0, 22.0, 32.0, 42.0), 0.65, 14.0)

    anc_a, anc_coefs = _fit_bounded_nonneg_ridge(
        Xa_tr,
        y_tr,
        sw_anc,
        alpha=float(TUNING["anchor_ridge_alpha"]),
        bounds=TUNING["anchor_intercept_bounds"],
    )
    anc_cfg = {"a": anc_a, "coefs": anc_coefs}

    tr = tr.copy()
    cal = cal.copy()
    tr["wind_anchor_mph"] = np.clip(anc_a + Xa_tr @ np.asarray(anc_coefs), 0.0, None)
    cal["wind_anchor_mph"] = np.clip(anc_a + _anchor_matrix(cal, False, is_extreme=is_extreme) @ np.asarray(anc_coefs), 0.0, None)

    cols = active_feature_cols(tr)
    y_res = y_tr - tr["wind_anchor_mph"].to_numpy(dtype=float)
    lead_b = np.where(
        tr["lead_hours"].to_numpy(dtype=float) < 6.0,
        0.65,
        1.0 + 0.40 * np.clip((tr["lead_hours"].to_numpy(dtype=float) - 6.0) / 36.0, 0.0, 1.0),
    )

    if is_extreme:
        w_gen = base_w * lead_b * _bin_weights(y_tr, base_w * lead_b, (25.0, 40.0, 55.0, 70.0), 0.45, 12.0)
    else:
        w_gen = base_w * lead_b * _bin_weights(y_tr, base_w * lead_b, (18.0, 28.0, 38.0), 0.32, 6.0)

    q50_m = _make_lgbm(0.50, False, is_extreme).fit(tr[cols], y_res, sample_weight=w_gen)
    q10_m = _make_lgbm(0.10, False, is_extreme).fit(tr[cols], y_res, sample_weight=w_gen)
    q90_m = _make_lgbm(0.90, False, is_extreme).fit(tr[cols], y_res, sample_weight=w_gen)

    # 2. High-Wind Specialist (crest+surface-gated on extreme ridges; surface/PBL-gated on valley/ASOS/RWIS sites)
    sig_tr = tr["wind_gate_signal_mph"].to_numpy(dtype=float)
    gate_q = float(TUNING["specialist_gate_quantile"] if is_extreme else TUNING["valley_specialist_gate_quantile"])
    hw_cfg = {
        "thresh": float(np.clip(np.quantile(sig_tr, gate_q), 10.0, 38.0)),
        "center": float(np.clip(np.quantile(sig_tr, min(0.95, gate_q + 0.05)), 11.0, 40.0)),
        "scale": float(np.clip((np.quantile(sig_tr, 0.88) - np.quantile(sig_tr, 0.48)) / 3.0, 2.0, 6.0)),
    }
    hw_m = sig_tr >= hw_cfg["thresh"]
    hw_tr = tr.loc[hw_m]
    hw50 = hw10 = hw90 = None
    if len(hw_tr) >= 250:
        yh = hw_tr["obs_gust_mph"].to_numpy(dtype=float)
        yr_h = yh - hw_tr["wind_anchor_mph"].to_numpy(dtype=float)
        bw_h = (base_w * lead_b)[hw_m]
        if is_extreme:
            edges = TUNING["specialist_bin_edges"]
            pwr = float(TUNING["specialist_bin_power"])
            mx_r = float(TUNING["specialist_max_weight_ratio"])
            w_hm = _sector_balanced_weights(hw_tr, bw_h * _bin_weights(yh, bw_h, edges, pwr, mx_r))
            w_hh = _sector_balanced_weights(hw_tr, bw_h * _bin_weights(yh, bw_h, edges, pwr + 0.06, mx_r + 4.0))
        else:
            v_edges = TUNING["valley_specialist_bin_edges"]
            v_pwr = float(TUNING["valley_specialist_bin_power"])
            v_mx = float(TUNING["valley_specialist_max_weight_ratio"])
            w_hm = bw_h * _bin_weights(yh, bw_h, v_edges, v_pwr, v_mx)
            w_hh = bw_h * _bin_weights(yh, bw_h, v_edges, v_pwr + 0.05, v_mx + 4.0)
        hw50 = _make_lgbm(spec_alpha, True, is_extreme).fit(hw_tr[cols], yr_h, sample_weight=w_hm)
        hw10 = _make_lgbm(0.10, True, is_extreme).fit(hw_tr[cols], yr_h, sample_weight=w_hm)
        hw90 = _make_lgbm(0.90, True, is_extreme).fit(hw_tr[cols], yr_h, sample_weight=w_hh)

    # 3. Bounded non-negative high-wind tail lift:
    #    - Extreme summit ridges: all-sector crest + wave tail (top 16%)
    #    - Valley / ASOS / RWIS: surface/PBL-only mixed-boundary-layer storm tail (top 12%, zero calm-night impact)
    tail_cfg = None
    if len(sig_tr) >= 800:
        tq = float(TUNING["tail_gate_quantile"] if is_extreme else TUNING["valley_tail_gate_quantile"])
        g_lo = float(np.quantile(sig_tr, tq))
        g_mid = float(np.quantile(sig_tr, min(0.975, tq + (0.07 if is_extreme else 0.06))))
        tm = sig_tr >= g_lo
        if int(np.sum(tm)) >= 120:
            sub_t = tr.loc[tm]
            yt = sub_t["obs_gust_mph"].to_numpy(dtype=float)
            bwt = base_w[tm]
            if is_extreme:
                swt = _sector_balanced_weights(sub_t, bwt * _bin_weights(yt, bwt, (32.0, 46.0, 60.0, 74.0), 0.90, 26.0))
                asym = (float(TUNING["tail_underpred_irls_boost"]), float(TUNING["tail_overpred_irls_damp"]))
                max_w_tail = float(TUNING["tail_max_blend"])
            else:
                swt = bwt * _bin_weights(yt, bwt, (22.0, 30.0, 38.0, 45.0), 0.78, 18.0)
                asym = (1.35, 0.90)
                max_w_tail = float(TUNING["valley_tail_max_blend"])
            Xt = _anchor_matrix(sub_t, extra_tail=True, is_extreme=is_extreme)
            ta, tcoefs = _fit_bounded_nonneg_ridge(
                Xt,
                yt,
                swt,
                alpha=float(TUNING["tail_ridge_alpha"]),
                bounds=TUNING["tail_intercept_bounds"],
                asym_boost=asym,
            )
            tail_cfg = {
                "gate": round(g_lo, 2),
                "center": round(g_mid, 2),
                "scale": round(max(2.0 if not is_extreme else 2.5, (g_mid - g_lo) * 0.85), 2),
                "max_w": max_w_tail,
                "a": ta,
                "coefs": tcoefs,
            }

    cqr_edges = tuple(float(x) for x in (TUNING["cqr_edges_extreme"] if is_extreme else TUNING["cqr_edges_valley"]))
    cqr_min_spread = float(TUNING["cqr_min_spread_extreme"] if is_extreme else TUNING["cqr_min_spread_valley"])

    sb = {
        "model_key": model_key,
        "target_key": target_key,
        "is_extreme": is_extreme,
        "cols": cols,
        "anchor": anc_cfg,
        "hw_gate": hw_cfg,
        "tail": tail_cfg,
        "bias_off": None,
        "high_regime_hinge": None,
        "cqr_edges": list(cqr_edges),
        "cqr_min_spread": cqr_min_spread,
        "q50": q50_m, "q10": q10_m, "q90": q90_m,
        "hw50": hw50, "hw10": hw10, "hw90": hw90,
        "cqr": {},
    }

    # 4. Closed-loop calibration (ordered identically to `_raw_quantiles`: bias_off -> high_regime_hinge)
    q50_c, q10_c, q90_c = _raw_quantiles(sb, cal)
    yc = cal["obs_gust_mph"].to_numpy(dtype=float)
    wc = (1.0 / np.maximum(1.0, cal["hour_obs_count"].to_numpy(dtype=float))) * (
        1.0 / np.maximum(1.0, cal["init_lead_density"].to_numpy(dtype=float))
    )

    if not is_extreme:
        err = yc - q50_c
        m_calm = q50_c < 8.0
        m_mid = (q50_c >= 8.0) & (q50_c < 20.0)
        m_hi = q50_c >= 20.0
        calm_off = float(np.clip(_w_quantile(err[m_calm], 0.50, wc[m_calm]), -1.5, 1.5)) if int(np.sum(m_calm)) >= 60 else 0.0
        mid_off = float(np.clip(_w_quantile(err[m_mid], 0.50, wc[m_mid]), -1.2, 2.0)) if int(np.sum(m_mid)) >= 60 else calm_off
        hi_off = float(np.clip(_w_quantile(err[m_hi], 0.50, wc[m_hi]), 0.0, 3.5)) if int(np.sum(m_hi)) >= 40 else max(0.0, mid_off)
        sb["bias_off"] = {
            "calm": round(calm_off, 3),
            "mid": round(mid_off, 3),
            "hi": round(hi_off, 3),
            "taper_mph": float(TUNING["valley_bias_taper_mph"]),
        }
        q50_c, q10_c, q90_c = _raw_quantiles(sb, cal)

    min_q = float(TUNING["high_regime_cal_min_q50"] if is_extreme else TUNING["valley_cal_min_q50"])
    hi_m = q50_c >= min_q
    n_hi_cal = int(np.sum(hi_m))
    lift_mph = 0.0
    min_cal_n = 35 if is_extreme else 25
    if n_hi_cal >= min_cal_n:
        q_map = TUNING["high_regime_cal_quantile"] if is_extreme else TUNING["valley_cal_quantile"]
        l_map = TUNING["high_regime_cal_max_lift_mph"] if is_extreme else TUNING["valley_cal_max_lift_mph"]
        q_cal_target = float(q_map["rolling" if is_rolling else "subhourly"])
        max_lift = float(l_map.get(model_key, 6.0))
        raw_lift = _w_quantile((yc - q50_c)[hi_m], q_cal_target, wc[hi_m])
        lift_mph = round(float(np.clip(raw_lift, 0.0, max_lift)), 3)
    h_lo, h_hi = TUNING["high_regime_cal_hinge_mph"] if is_extreme else TUNING["valley_cal_hinge_mph"]
    sb["high_regime_hinge"] = {
        "n_cal_high": n_hi_cal,
        "hinge_lo": float(h_lo),
        "hinge_hi": float(h_hi),
        "lift_mph": lift_mph,
    }
    q50_c, q10_c, q90_c = _raw_quantiles(sb, cal)

    # 5. Regime-adaptive 4-bin CQR (20/32/45 mph on extreme ridges; 10/20/32 mph on valley/ASOS/RWIS sites)
    mo = pd.to_datetime(cal["valid_time_utc"], utc=True).dt.month.to_numpy(dtype=int)
    cal_w = wc * np.where(np.isin(mo, [11, 12, 1, 2, 3, 4]), 1.5, np.where(np.isin(mo, [7, 8, 9]), 0.75, 1.0))
    spread = np.maximum(q90_c - q10_c, np.maximum(cqr_min_spread, (0.18 if is_extreme else 0.10) * q50_c))

    s_lo = (q10_c - yc) / spread
    s_hi = (yc - q90_c) / spread
    cap = float(TUNING["cqr_max_mult"].get(model_key, 1.0))
    e0, e1, e2 = cqr_edges

    masks = {
        "low": q50_c < e0,
        "high": (q50_c >= e0) & (q50_c < e1),
        "storm": (q50_c >= e1) & (q50_c < e2),
        "extreme": q50_c >= e2,
    }
    parent = {"low": None, "high": "low", "storm": "high", "extreme": "storm"}
    cqr: dict[str, dict] = {}
    for rname in ("low", "high", "storm", "extreme"):
        m = masks[rname]
        nr = int(np.sum(m))
        ql = float(TUNING["cqr_quantile_storm_extreme"] if rname in {"storm", "extreme"} else TUNING["cqr_quantile_low_high"])
        if nr >= 25:
            aq = min(0.975, ql * (1.0 + 1.0 / max(15, nr)))
            klo = _w_quantile(s_lo[m], aq, cal_w[m])
            khi = _w_quantile(s_hi[m], aq, cal_w[m])
        elif parent[rname] and parent[rname] in cqr:
            klo, khi = cqr[parent[rname]]["k_lo"], cqr[parent[rname]]["k_hi"]
        else:
            klo, khi = _w_quantile(s_lo, ql, cal_w), _w_quantile(s_hi, ql, cal_w)

        min_khi = -0.25 if rname == "low" else 0.0
        min_klo = -0.30 if rname in {"low", "high"} else -0.10
        cqr[rname] = {
            "n_cal": nr,
            "k_lo": round(float(np.clip(klo, min_klo, cap)), 4),
            "k_hi": round(float(np.clip(khi, min_khi, cap)), 4),
        }
    sb["cqr"] = cqr

    top_feats = sorted(zip(cols, [int(v) for v in (hw50 or q50_m).feature_importances_]), key=lambda x: x[1], reverse=True)[:12]
    anc_named = {"a": anc_cfg["a"], **{k: v for k, v in zip(ANCHOR_BASE_NAMES, anc_cfg["coefs"]) if v > 0.0}}
    tail_named = (
        {
            "a": tail_cfg["a"],
            "gate": tail_cfg["gate"],
            "max_w": tail_cfg["max_w"],
            **{k: v for k, v in zip(ANCHOR_BASE_NAMES + TAIL_EXTRA_NAMES, tail_cfg["coefs"]) if v > 0.0},
        }
        if tail_cfg
        else None
    )
    summary = {
        "is_extreme": is_extreme,
        "spec_alpha": spec_alpha,
        "n_features": len(cols),
        "n_train": int(len(tr)),
        "n_cal": int(len(cal)),
        "cqr_edges": list(cqr_edges),
        "cqr_min_spread": cqr_min_spread,
        "anchor_active_weights": anc_named,
        "tail_active_weights": tail_named,
        "bias_off": sb["bias_off"],
        "high_regime_hinge": sb["high_regime_hinge"],
        "cqr": cqr,
        "top_12_features": [{"feature": f, "splits": c} for f, c in top_feats],
    }
    return sb, summary


def _raw_quantiles(sb: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    work = feat_df.copy()
    is_ext = bool(sb.get("is_extreme", True))
    anc = np.clip(float(sb["anchor"]["a"]) + _anchor_matrix(work, False, is_extreme=is_ext) @ np.asarray(sb["anchor"]["coefs"]), 0.0, None)
    work["wind_anchor_mph"] = anc

    miss = {c: 0.0 for c in sb["cols"] if c not in work.columns}
    if miss:
        work = pd.concat([work, pd.DataFrame(miss, index=work.index)], axis=1)
    X = work[sb["cols"]]

    q50 = np.clip(anc + sb["q50"].predict(X), 0.0, None)
    q10 = np.clip(anc + sb["q10"].predict(X), 0.0, None)
    q90 = np.clip(anc + sb["q90"].predict(X), 0.0, None)

    if sb.get("hw50") is not None:
        g = sb["hw_gate"]
        w = 1.0 / (
            1.0 + np.exp(-np.clip((work["wind_gate_signal_mph"].to_numpy(dtype=float) - g["center"]) / max(0.5, g["scale"]), -20.0, 20.0))
        )
        q50 = (1.0 - w) * q50 + w * np.clip(anc + sb["hw50"].predict(X), 0.0, None)
        q10 = (1.0 - w) * q10 + w * np.clip(anc + sb["hw10"].predict(X), 0.0, None)
        q90 = (1.0 - w) * q90 + w * np.clip(anc + sb["hw90"].predict(X), 0.0, None)

    if sb.get("tail") is not None:
        tc = sb["tail"]
        sig = work["wind_gate_signal_mph"].to_numpy(dtype=float)
        wt = np.where(
            sig >= tc["gate"],
            tc["max_w"] / (1.0 + np.exp(-np.clip((sig - tc["center"]) / max(1.0, tc["scale"]), -20.0, 20.0))),
            0.0,
        )
        lin = np.clip(float(tc["a"]) + _anchor_matrix(work, True, is_extreme=is_ext) @ np.asarray(tc["coefs"]), 0.0, 120.0)
        q50_n = np.clip((1.0 - wt) * q50 + wt * np.maximum(q50, lin), 0.0, 120.0)
        lift = np.maximum(0.0, q50_n - q50)
        q50, q10, q90 = q50_n, np.clip(q10 + 0.55 * lift, 0.0, q50_n), np.maximum(q50_n, q90 + 0.95 * lift)

    # Order strictly matches `_fit_station_target`: calm-safe `bias_off` first, `high_regime_hinge` second
    if sb.get("bias_off") is not None:
        bo = sb["bias_off"]
        if "mid" in bo:
            raw_off = np.where(q50 < 8.0, float(bo["calm"]), np.where(q50 < 20.0, float(bo["mid"]), float(bo["hi"])))
            taper = np.clip(q50 / max(1.0, float(bo.get("taper_mph", 5.0))), 0.0, 1.0)
            off = np.where(raw_off > 0.0, raw_off * taper, raw_off)
        else:
            off = np.where(q50 < 20.0, float(bo["lo"]), float(bo["hi"]))
        q50 = np.clip(q50 + off, 0.0, 120.0)
        q10 = np.clip(q10 + off, 0.0, q50)
        q90 = np.maximum(q50, q90 + off)

    if sb.get("high_regime_hinge") is not None:
        q50, q10, q90 = _apply_high_regime_hinge(sb["high_regime_hinge"], q50, q10, q90)

    return q50, np.minimum(q10, q50), np.maximum(q90, q50)


def _predict_station_target(sb: dict, feat_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    q50, q10_r, q90_r = _raw_quantiles(sb, feat_df)
    min_sp = float(sb.get("cqr_min_spread", 2.5 if sb["is_extreme"] else 1.5))
    e0, e1, e2 = [float(x) for x in sb.get("cqr_edges", (20.0, 32.0, 45.0) if sb["is_extreme"] else (10.0, 20.0, 32.0))]
    spread = np.maximum(q90_r - q10_r, np.maximum(min_sp, (0.18 if sb["is_extreme"] else 0.10) * q50))
    cqr = sb["cqr"]

    is_ext = q50 >= e2
    is_stm = (q50 >= e1) & (~is_ext)
    is_hi = (q50 >= e0) & (~is_stm) & (~is_ext)

    klo = np.where(is_ext, cqr["extreme"]["k_lo"], np.where(is_stm, cqr["storm"]["k_lo"], np.where(is_hi, cqr["high"]["k_lo"], cqr["low"]["k_lo"])))
    khi = np.where(is_ext, cqr["extreme"]["k_hi"], np.where(is_stm, cqr["storm"]["k_hi"], np.where(is_hi, cqr["high"]["k_hi"], cqr["low"]["k_hi"])))

    q10 = np.clip(q10_r - klo * spread, 0.0, q50)
    q90 = np.maximum(q50, q90_r + khi * spread)

    mk = sb.get("model_key", "hrrr")
    max_up = np.maximum(14.0, float(TUNING["max_upper_halfwidth_frac"].get(mk, 0.37)) * q50)
    max_dn = np.maximum(12.0, float(TUNING["max_lower_halfwidth_frac"].get(mk, 0.33)) * q50)
    q90 = np.minimum(q90, q50 + max_up)
    q10 = np.maximum(q10, np.maximum(0.0, q50 - max_dn))

    return np.round(q50, 2), np.round(q10, 2), np.round(q90, 2)


def predict_multi_target(bundle: dict, feat_df: pd.DataFrame) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Predict `(q50, q10, q90)` arrays for every trained target window in `bundle`."""
    n = len(feat_df)
    sids = feat_df["station_id"].astype(str).to_numpy()
    out: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    for t_key, st_map in (bundle.get("targets") or {}).items():
        if not st_map:
            continue
        p50, p10, p90 = np.zeros(n), np.zeros(n), np.zeros(n)
        for sid in np.unique(sids):
            m = sids == sid
            sb = st_map.get(sid) or next(iter(st_map.values()))
            a50, a10, a90 = _predict_station_target(sb, feat_df.loc[m])
            p50[m], p10[m], p90[m] = a50, a10, a90
        out[t_key] = (p50, p10, p90)
    return out


def _metrics_slice(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {"n": 0, "raw_mae": None, "mos_mae": None, "mos_bias": None, "mos_rmse": None, "pi80_cov": None, "pi80_width": None}
    y = sub["obs_gust_mph"].to_numpy(dtype=float)
    raw = sub["nwp_gust_10m"].to_numpy(dtype=float)
    p50, p10, p90 = sub["p50"].to_numpy(dtype=float), sub["p10"].to_numpy(dtype=float), sub["p90"].to_numpy(dtype=float)
    return {
        "n": int(len(sub)),
        "raw_mae": round(float(mean_absolute_error(y, raw)), 2),
        "mos_mae": round(float(mean_absolute_error(y, p50)), 2),
        "mos_bias": round(float(np.mean(p50 - y)), 2),
        "mos_rmse": round(float(root_mean_squared_error(y, p50)), 2),
        "pi80_cov": round(float(np.mean((y >= p10) & (y <= p90))), 3),
        "pi80_width": round(float(np.mean(p90 - p10)), 2),
    }


def _event_metrics(sub: pd.DataFrame, thr: float) -> dict:
    if sub.empty:
        return {
            "n_obs": 0, "n_fc": 0,
            "q50_pod": None, "q50_far": None, "q50_csi": None, "q50_freq_bias": None,
            "q90_pod": None, "q90_far": None, "q90_csi": None,
        }
    y = sub["obs_gust_mph"].to_numpy(dtype=float)
    oe = y >= thr
    no = int(np.sum(oe))

    fe50 = sub["p50"].to_numpy(dtype=float) >= thr
    h50, m50, fa50 = int(np.sum(oe & fe50)), int(np.sum(oe & (~fe50))), int(np.sum((~oe) & fe50))
    nfc50 = h50 + fa50

    fe90 = sub["p90"].to_numpy(dtype=float) >= thr
    h90, m90, fa90 = int(np.sum(oe & fe90)), int(np.sum(oe & (~fe90))), int(np.sum((~oe) & fe90))
    nfc90 = h90 + fa90

    return {
        "n_obs": no,
        "n_fc": nfc50,
        "q50_pod": round(h50 / no, 3) if no > 0 else None,
        "q50_far": round(fa50 / nfc50, 3) if nfc50 > 0 else (0.0 if no > 0 else None),
        "q50_csi": round(h50 / (h50 + m50 + fa50), 3) if (h50 + m50 + fa50) > 0 else None,
        "q50_freq_bias": round(nfc50 / no, 3) if no > 0 else None,
        "q90_pod": round(h90 / no, 3) if no > 0 else None,
        "q90_far": round(fa90 / nfc90, 3) if nfc90 > 0 else (0.0 if no > 0 else None),
        "q90_csi": round(h90 / (h90 + m90 + fa90), 3) if (h90 + m90 + fa90) > 0 else None,
    }


def _eval_full_block(sub_eval: pd.DataFrame) -> dict:
    bk_cov = (
        round(float(pd.to_numeric(sub_eval["has_bufkit_sounding"], errors="coerce").fillna(0.0).mean()) * 100.0, 1)
        if (not sub_eval.empty and "has_bufkit_sounding" in sub_eval.columns)
        else 0.0
    )
    return {
        "n_test": int(len(sub_eval)),
        "bufkit_coverage_test_pct": bk_cov,
        "overall": _metrics_slice(sub_eval),
        "gust_ge_25": _metrics_slice(sub_eval[sub_eval["obs_gust_mph"] >= 25.0]) if not sub_eval.empty else _metrics_slice(sub_eval),
        "gust_ge_40": _metrics_slice(sub_eval[sub_eval["obs_gust_mph"] >= 40.0]) if not sub_eval.empty else _metrics_slice(sub_eval),
        "gust_ge_60": _metrics_slice(sub_eval[sub_eval["obs_gust_mph"] >= 60.0]) if not sub_eval.empty else _metrics_slice(sub_eval),
        "events_ge_25": _event_metrics(sub_eval, 25.0),
        "events_ge_40": _event_metrics(sub_eval, 40.0),
        "events_ge_60": _event_metrics(sub_eval, 60.0),
        "by_lead_bucket": {
            b: _metrics_slice(sub_eval[(sub_eval["lead_hours"] >= lo) & (sub_eval["lead_hours"] <= hi)]) if not sub_eval.empty else _metrics_slice(sub_eval)
            for b, lo, hi in LEAD_BUCKETS
        },
    }


def train_multi_target_mos(
    obs_df: pd.DataFrame,
    nwp_hist_df: pd.DataFrame,
    stations: list[dict],
    model_key: str,
    target_keys: list[str],
    model_dir: str = "models",
) -> tuple[dict, dict]:
    """
    Build physics features ONCE for `model_key`, fit & evaluate all requested `target_keys`
    (`subhourly`, `roll3h`) on the station-invariant NWP holdout timeline, and persist compact
    per-station `.joblib` bundles (`models/gust_mos_{model_key}_{station_id}.joblib`).
    """
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    key = model_key.lower()
    tag = f"{key.upper()}_TRAIN"
    t0 = time.monotonic()

    print(f"[{tag}] Building shared physics feature table across {len(nwp_hist_df):,} NWP rows...", flush=True)
    nwp_feat = build_features(nwp_hist_df, stations, obs_df=obs_df, is_live=False)
    canon_inits = np.sort(nwp_feat["init_time_utc"].dropna().unique())
    lc = nwp_feat.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("count")
    ls = np.maximum(6.0, nwp_feat.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("max"))
    nwp_feat = pd.concat([nwp_feat, pd.DataFrame({"init_lead_density": lc / (ls / 24.0)}, index=nwp_feat.index)], axis=1)

    targets_bundle: dict[str, dict] = {}
    targets_metrics: dict[str, dict] = {}

    for idx_t, t_key in enumerate(target_keys, start=1):
        obs_t = build_target_obs_table(obs_df, t_key)
        df = pd.merge(obs_t, nwp_feat, left_on=["station_id", "hour_utc"], right_on=["station_id", "valid_time_utc"], how="inner")

        aloft_low = df["snd_max_wspd_3200_4400m"] < 45.0 if "snd_max_wspd_3200_4400m" in df.columns else (df["nwp_speed_80m"] < 40.0)
        bad = ((df["obs_gust_mph"] <= 1.0) & (df["nwp_gust_10m"] >= 22.0)) | ((df["obs_gust_mph"] >= 98.0) & (df["nwp_gust_10m"] < 35.0) & aloft_low)
        df = df.loc[~bad].sort_values(["init_time_utc", "valid_time_utc"]).reset_index(drop=True)

        tr_df, cal_df, te_df, split_meta = _embargoed_split(df, key, canon_inits=canon_inits)
        st_bundles: dict[str, dict] = {}
        st_summaries: dict[str, dict] = {}

        for st in stations:
            sid = st["id"]
            sb, s_info = _fit_station_target(
                tr_df[tr_df["station_id"] == sid],
                cal_df[cal_df["station_id"] == sid],
                station=st,
                model_key=key,
                target_key=t_key,
            )
            st_bundles[sid] = sb
            st_summaries[sid] = s_info

        targets_bundle[t_key] = st_bundles
        preds = predict_multi_target({"targets": {t_key: st_bundles}}, te_df)[t_key]
        te_eval = pd.concat([te_df, pd.DataFrame({"p50": preds[0], "p10": preds[1], "p90": preds[2]}, index=te_df.index)], axis=1)

        pooled_eval = _eval_full_block(te_eval)
        st_log_parts = []
        for st in stations:
            sid = st["id"]
            st_m = _eval_full_block(te_eval[te_eval["station_id"] == sid])
            st_summaries[sid]["metrics"] = st_m
            st_ov = st_m["overall"]
            st_log_parts.append(f"{sid}={st_ov['mos_mae']}mph(PI80={st_ov['pi80_cov']})")

        ov = pooled_eval["overall"]
        g60 = pooled_eval["gust_ge_60"]
        ev60 = pooled_eval["events_ge_60"]

        targets_metrics[t_key] = {
            "label": TARGET_SPECS[t_key]["label"],
            "window_hours": TARGET_SPECS[t_key]["window_hours"],
            "n_train": int(len(tr_df)),
            "n_cal": int(len(cal_df)),
            "n_test": pooled_eval["n_test"],
            "bufkit_coverage_test_pct": pooled_eval["bufkit_coverage_test_pct"],
            "split_meta": split_meta,
            "overall": pooled_eval["overall"],
            "gust_ge_25": pooled_eval["gust_ge_25"],
            "gust_ge_40": pooled_eval["gust_ge_40"],
            "gust_ge_60": pooled_eval["gust_ge_60"],
            "events_ge_25": pooled_eval["events_ge_25"],
            "events_ge_40": pooled_eval["events_ge_40"],
            "events_ge_60": pooled_eval["events_ge_60"],
            "by_lead_bucket": pooled_eval["by_lead_bucket"],
            "stations": st_summaries,
        }

        log_progress(
            tag,
            idx_t,
            len(target_keys),
            t0,
            detail=(
                f"{t_key} (BUFKIT {pooled_eval['bufkit_coverage_test_pct']}%): "
                f"Stations[{', '.join(st_log_parts)}] | Pooled MAE={ov['mos_mae']} | "
                f">=60 MAE={g60['mos_mae']}/POD={ev60['q50_pod']}/CSI={ev60['q50_csi']}"
            ),
        )

    # Save individual per-station compressed bundles & remove legacy monolithic file
    legacy_path = Path(model_dir) / f"gust_mos_{key}.joblib"
    if legacy_path.exists():
        legacy_path.unlink()

    st_sizes_mb: dict[str, float] = {}
    total_mb = 0.0
    comp_lvl = int(TUNING["joblib_compress"])
    for st in stations:
        sid = st["id"]
        st_doc = {
            "model_key": key,
            "station_id": sid,
            "version": BUNDLE_VERSION,
            "target_keys": target_keys,
            "targets": {tk: targets_bundle[tk][sid] for tk in target_keys if sid in targets_bundle.get(tk, {})},
        }
        st_path = station_bundle_path(model_dir, key, sid)
        joblib.dump(st_doc, st_path, compress=comp_lvl)
        sz = st_path.stat().st_size / (1024 * 1024)
        st_sizes_mb[sid] = round(sz, 2)
        total_mb += sz

    print(f"[{tag}] Saved {len(stations)} per-station bundles ({total_mb:.2f} MB total): {st_sizes_mb}", flush=True)

    bundle = {
        "model_key": key,
        "version": BUNDLE_VERSION,
        "target_keys": target_keys,
        "targets": targets_bundle,
    }
    model_report = {
        "model_key": key,
        "version": BUNDLE_VERSION,
        "n_inits_total": int(len(canon_inits)),
        "bundle_size_mb": round(total_mb, 2),
        "station_bundle_sizes_mb": st_sizes_mb,
        "targets": targets_metrics,
    }
    rep_path = Path(model_dir) / "eval_report.json"
    existing = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    models_map = existing.get("models") if isinstance(existing.get("models"), dict) else {}
    models_map[key] = model_report
    rep_path.write_text(json.dumps({"updated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "models": models_map}, indent=2), encoding="utf-8")

    return bundle, model_report