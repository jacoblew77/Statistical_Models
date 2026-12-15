import numpy as np
import pandas as pd

NETWORK_GROUPS = ("ASOS_AWOS", "RWIS", "MOUNTAIN_MESONET", "OTHER")

BASE_CORE_FEATURES = [
    # Surface, 80m, & local neighborhood NWP wind and trajectory kinematics
    "nwp_speed_10m",
    "nwp_gust_10m",
    "nwp_speed_80m",
    "nwp_gust_nbhd_max",
    "nwp_gust_nbhd_spread",
    "nwp_spd80_nbhd_max",
    "nwp_gust_prev_3h",
    "nwp_gust_next_3h",
    "nwp_gust_ramp_rate",
    "nwp_gust_delta_3h",
    "nwp_gust_win6_max",
    "nwp_gust_win6_spread",
    "gust_factor_nwp",
    "wind_shear_80_10",
    "ratio_80_10",
    "dir_sin",
    "dir_cos",
    "dir_shift_rate_abs",
    "ne_flow_alignment",
    "ne_lee_mask",
    "ne_lee_gust_potential",
    "ne_lee_ridge_interaction",
    "canyon_channel_cos",
    # Regional synoptic geostrophic wind & horizontal thermal gradient forcing
    "geo_wspd_mph",
    "geo_wdir_sin",
    "geo_wdir_cos",
    "geo_ne_flow_mph",
    "geo_cross_barrier_abs",
    "geo_wspd_win6_max",
    "geo_wspd_delta_6h",
    "geo_to_sfc_ratio",
    "geo_grad_t2m_f_per_100km",
    # Anchor & specialist gate signal
    "wind_anchor_mph",
    "wind_gate_signal_mph",
    # Surface thermodynamics, moisture, clouds, radiation, & pressure tendencies
    "nwp_temp_2m",
    "nwp_rh_2m",
    "dewpoint_depression_2m",
    "nwp_tcc",
    "has_cloud_ceiling",
    "nwp_cloud_ceiling_m",
    "ceiling_above_station_m",
    "nwp_swrad",
    "nwp_dlwrf",
    "dlwrf_tendency_3h",
    "temp_tendency_3h",
    "cooling_3h_proxy_f",
    "nwp_mslp",
    "mslp_tendency_3h",
    "mslp_tendency_6h",
    # Frozen pre-init obs residuals, true lead time, diurnal/seasonal, & station metadata
    "decayed_obs_residual_mph",
    "decayed_obs_p90_residual_mph",
    "lead_hours",
    "init_hour_sin",
    "init_hour_cos",
    "valid_hour_sin",
    "valid_hour_cos",
    "month_sin",
    "month_cos",
    "nocturnal_flag",
    "elev_m",
    "lat",
    "lon",
    "is_high_ridge",
    "elev_diff_from_flg_m",
    "station_code",
    "network_group_code",
]

BUFKIT_SOUNDING_FEATURES = [
    "has_bufkit_sounding",
    "snd_bufkit_gust_mph",
    "snd_inv_base_msl_m",
    "snd_inv_top_msl_m",
    "snd_inv_rel_crest_m",
    "snd_inv_rel_station_m",
    "snd_inv_strength_dtheta_k",
    "snd_inv_max_dtdz_k_km",
    "snd_inv_max_n2",
    "snd_inv_at_crest_score",
    "snd_wspd_3500m",
    "snd_wspd_3850m",
    "snd_wspd_4200m",
    "snd_wspd_5500m",
    "snd_wspd_3850m_win6_max",
    "snd_wspd_3850m_delta_6h",
    "snd_wdir_3850m_sin",
    "snd_wdir_3850m_cos",
    "snd_u_ne_3500m",
    "snd_u_ne_3850m",
    "snd_u_ne_3850m_pos",
    "snd_u_ne_3850m_delta_6h",
    "snd_u_ne_4200m",
    "snd_ne_flow_max_3200_4500m",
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
]

GFS_EXTRA_FEATURES = [
    "nwp_temp_80m",
    "nwp_lapse_80m_2m",
    "nwp_pres_80m",
    "nwp_speed_100m",
    "nwp_shear_100_10",
    "nwp_pwat",
]

UPPER_AIR_FEATURES = [
    "nwp_wspd_850",
    "nwp_wspd_700",
    "nwp_wspd_600",
    "nwp_wspd_500",
    "nwp_wspd_700_win6_max",
    "max_wind_envelope_mph",
    "wdir_700_sin",
    "wdir_700_cos",
    "wdir_600_sin",
    "wdir_600_cos",
    "ne_flow_700_mph",
    "ne_flow_600_mph",
    "cross_barrier_700_abs",
    "shear_700_10_mph",
    "shear_600_10_mph",
    "shear_500_700_mph",
    "veer_700_10_deg",
    "nwp_temp_850",
    "nwp_temp_700",
    "nwp_temp_600",
    "nwp_temp_500",
    "lapse_850_700_f",
    "lapse_700_600_f",
    "lapse_700_500_f",
    "stab_sfc_700_f",
    "crest_stability_600_700_f",
    "wave_break_ne_700_idx",
    "wave_break_600_idx",
    "nwp_rh_700",
    "nwp_gph_700",
    "nwp_gph_500",
    "gph_700_tendency_6h",
    "gph_500_tendency_6h",
]

ALL_CANDIDATE_FEATURES = (
    BASE_CORE_FEATURES + BUFKIT_SOUNDING_FEATURES + GFS_EXTRA_FEATURES + UPPER_AIR_FEATURES
)


def _circ_diff_deg(a: np.ndarray, b: float | np.ndarray) -> np.ndarray:
    return ((a - b + 180.0) % 360.0) - 180.0


def _has_real_col(df: pd.DataFrame, col: str, min_valid_frac: float = 0.05) -> bool:
    if col not in df.columns:
        return False
    s = pd.to_numeric(df[col], errors="coerce")
    return bool(float(s.notna().mean()) >= min_valid_frac)


def _num_col(df: pd.DataFrame, col: str, default: float | pd.Series) -> pd.Series:
    if col in df.columns:
        s = pd.to_numeric(df[col], errors="coerce")
        return s.fillna(default)
    if isinstance(default, pd.Series):
        return default.copy()
    return pd.Series(float(default), index=df.index, dtype=float)


def _lookup_lead_offset(
    df: pd.DataFrame,
    cols: list[str],
    offset_hours: int,
) -> pd.DataFrame:
    """
    Lookup values at `lead_int + offset_hours` strictly within the same (station_id, init_time_utc)
    forecast trajectory. Stride-invariant across 1h and 3h lead grids.
    """
    ref = df[["station_id", "init_time_utc", "_lead_int"] + cols].copy()
    ref["_lead_int"] = ref["_lead_int"] - int(offset_hours)
    ref = ref.drop_duplicates(subset=["station_id", "init_time_utc", "_lead_int"], keep="last")
    rename_map = {c: f"{c}_off{offset_hours:+d}" for c in cols}
    ref = ref.rename(columns=rename_map)

    merged = pd.merge(
        df[["station_id", "init_time_utc", "_lead_int"]],
        ref,
        on=["station_id", "init_time_utc", "_lead_int"],
        how="left",
    )
    merged.index = df.index
    return merged[list(rename_map.values())]


def _compute_frozen_obs_residuals(
    out: pd.DataFrame,
    obs_df: pd.DataFrame | None,
    is_live: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute strictly leak-free pre-init 3-hour median & p90 observation residuals (`obs - nwp_gust_10m`)
    and decay them exponentially over forecast lead time (`tau = 12h`).
    """
    n = len(out)
    if obs_df is None or obs_df.empty or n == 0:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    obs_clean = obs_df.dropna(subset=["obs_time_utc", "obs_gust_mph"]).copy()
    if obs_clean.empty:
        return np.zeros(n, dtype=float), np.zeros(n, dtype=float)

    obs_clean["hour_utc"] = pd.to_datetime(obs_clean["obs_time_utc"], utc=True).dt.floor("h")
    hr_stats = (
        obs_clean.groupby(["station_id", "hour_utc"], as_index=False)["obs_gust_mph"]
        .agg(
            _hr_med="median",
            _hr_p90=lambda s: float(np.quantile(s, 0.90)),
        )
        .sort_values(["station_id", "hour_utc"])
    )

    min_h = min(hr_stats["hour_utc"].min(), out["init_time_utc"].min()) - pd.Timedelta(hours=4)
    max_h = max(hr_stats["hour_utc"].max(), out["init_time_utc"].max()) + pd.Timedelta(hours=2)
    full_hours = pd.date_range(min_h.floor("h"), max_h.floor("h"), freq="1h", tz="UTC")

    prior_frames = []
    for sid, grp in hr_stats.groupby("station_id"):
        g = grp.set_index("hour_utc")[["_hr_med", "_hr_p90"]].reindex(full_hours)
        pre3_med = g["_hr_med"].shift(1).rolling(3, min_periods=1).mean()
        pre3_p90 = g["_hr_p90"].shift(1).rolling(3, min_periods=1).mean()
        prior_frames.append(
            pd.DataFrame(
                {
                    "station_id": sid,
                    "init_time_utc": full_hours,
                    "_pre3_obs_med": pre3_med.to_numpy(dtype=float),
                    "_pre3_obs_p90": pre3_p90.to_numpy(dtype=float),
                }
            )
        )
    prior_lookup = pd.concat(prior_frames, ignore_index=True)

    f0_nwp = (
        out.sort_values(["station_id", "init_time_utc", "lead_hours"])
        .groupby(["station_id", "init_time_utc"], as_index=False)
        .first()[["station_id", "init_time_utc", "nwp_gust_10m"]]
        .rename(columns={"nwp_gust_10m": "_f0_nwp_gust"})
    )
    init_err = pd.merge(f0_nwp, prior_lookup, on=["station_id", "init_time_utc"], how="left")
    init_err["_init_med_res"] = (init_err["_pre3_obs_med"] - init_err["_f0_nwp_gust"]).fillna(0.0).clip(-15.0, 45.0)
    init_err["_init_p90_res"] = (init_err["_pre3_obs_p90"] - init_err["_f0_nwp_gust"]).fillna(0.0).clip(-10.0, 50.0)

    joined = pd.merge(
        out[["station_id", "init_time_utc", "valid_time_utc", "lead_hours", "nwp_gust_10m"]],
        init_err[["station_id", "init_time_utc", "_init_med_res", "_init_p90_res"]],
        on=["station_id", "init_time_utc"],
        how="left",
    )

    lead_arr = np.maximum(0.0, joined["lead_hours"].to_numpy(dtype=float))
    decay = np.exp(-lead_arr / 12.0)
    dec_med = joined["_init_med_res"].fillna(0.0).to_numpy(dtype=float) * decay
    dec_p90 = joined["_init_p90_res"].fillna(0.0).to_numpy(dtype=float) * decay

    # In operational live mode, anchor future valid hours (`valid_time_utc > latest_obs_time`) to the
    # freshest 3h anemometer window while keeping past overlap hours strictly on pre-init residuals.
    if is_live:
        for sid, s_obs in obs_clean.groupby("station_id"):
            latest_t = s_obs["obs_time_utc"].max()
            tail_obs = s_obs[s_obs["obs_time_utc"] >= (latest_t - pd.Timedelta(hours=3))]["obs_gust_mph"]
            if tail_obs.empty:
                continue

            st_mask = (out["station_id"] == sid).to_numpy()
            if not np.any(st_mask):
                continue
            st_rows = out.loc[st_mask]
            idx_near = int((st_rows["valid_time_utc"] - latest_t).abs().idxmin())
            ref_nwp = float(out.loc[idx_near, "nwp_gust_10m"])

            live_med_res = float(np.clip(float(tail_obs.median()) - ref_nwp, -15.0, 45.0))
            live_p90_res = float(np.clip(float(np.quantile(tail_obs, 0.90)) - ref_nwp, -10.0, 50.0))

            fut_mask = st_mask & (out["valid_time_utc"] > latest_t).to_numpy()
            if np.any(fut_mask):
                hrs_ahead = (
                    (out.loc[fut_mask, "valid_time_utc"] - latest_t).dt.total_seconds().to_numpy(dtype=float) / 3600.0
                )
                fut_decay = np.exp(-np.maximum(0.0, hrs_ahead) / 12.0)
                dec_med[fut_mask] = live_med_res * fut_decay
                dec_p90[fut_mask] = live_p90_res * fut_decay

    return dec_med, dec_p90


def select_active_feature_cols(feat_df: pd.DataFrame) -> list[str]:
    """
    Return the ordered list of genuinely available, non-constant candidate features present in `feat_df`.
    Automatically omits constant station-ID columns in per-station models while keeping them in pooled models.
    """
    active: list[str] = []
    for col in ALL_CANDIDATE_FEATURES:
        if col not in feat_df.columns:
            continue
        s = pd.to_numeric(feat_df[col], errors="coerce")
        if s.isna().all():
            continue
        if col not in {"wind_anchor_mph", "wind_gate_signal_mph"}:
            if int(s.nunique(dropna=True)) <= 1:
                continue
        active.append(col)
    return active


def build_features(
    nwp_df: pd.DataFrame,
    stations: list[dict],
    obs_df: pd.DataFrame | None = None,
    is_live: bool = False,
) -> pd.DataFrame:
    """
    Build clean, stride-invariant `(station_id, init_time_utc, lead_hours)` physics features from
    NOAA core Zarr fields, local spatial neighborhoods, 4-point regional geostrophic forcing, and
    native-level `KFLG` BUFKIT vertical soundings.
    """
    meta = {s["id"]: s for s in stations}
    sorted_sids = sorted(meta.keys())
    sid_to_code = {sid: i for i, sid in enumerate(sorted_sids)}
    grp_to_code = {g: i for i, g in enumerate(NETWORK_GROUPS)}

    out = nwp_df.copy()
    out["init_time_utc"] = pd.to_datetime(out["init_time_utc"], utc=True, errors="coerce")
    out["lead_hours"] = pd.to_numeric(out["lead_hours"], errors="coerce").fillna(0.0)
    out["valid_time_utc"] = out["init_time_utc"] + pd.to_timedelta(out["lead_hours"], unit="h")
    out = out.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)
    out["_lead_int"] = np.rint(out["lead_hours"]).astype(int)

    # Station & terrain metadata
    out["elev_m"] = out["station_id"].map(lambda s: float(meta.get(s, {}).get("elevation_m", 2137.0)))
    out["lat"] = out["station_id"].map(lambda s: float(meta.get(s, {}).get("lat", 35.19)))
    out["lon"] = out["station_id"].map(lambda s: float(meta.get(s, {}).get("lon", -111.65)))
    out["station_code"] = out["station_id"].map(sid_to_code).fillna(-1).astype(int)
    out["network_group_code"] = (
        out["station_id"]
        .map(lambda s: grp_to_code.get(str(meta.get(s, {}).get("network_group", "OTHER")), len(NETWORK_GROUPS) - 1))
        .astype(int)
    )
    out["is_high_ridge"] = (out["elev_m"] >= 2800.0).astype(float)
    out["elev_diff_from_flg_m"] = out["elev_m"] - 2137.0

    # Core surface, 80m, & local neighborhood variables
    spd10 = _num_col(out, "nwp_speed_10m", 0.0)
    gust_col = "nwp_gust_surface" if "nwp_gust_surface" in out.columns else "nwp_gust_10m"
    gust_zarr = np.maximum(_num_col(out, gust_col, spd10), spd10)
    spd80 = _num_col(out, "nwp_speed_80m", spd10 * 1.15)

    has_raw_gust_arr = (
        pd.to_numeric(out["nwp_has_raw_gust"], errors="coerce").fillna(1).to_numpy(dtype=float) > 0.5
        if "nwp_has_raw_gust" in out.columns
        else np.ones(len(out), dtype=bool)
    )

    # Detect whether BUFKIT native soundings were matched
    has_bufkit_dataset = _has_real_col(out, "snd_wspd_3850m", min_valid_frac=0.05)
    bk_gust_raw = (
        pd.to_numeric(out["snd_bufkit_gust_mph"], errors="coerce")
        if "snd_bufkit_gust_mph" in out.columns
        else pd.Series(np.nan, index=out.index, dtype=float)
    )
    use_bufkit_as_gust = (~has_raw_gust_arr) & bk_gust_raw.notna().to_numpy()

    # On HRRR: real Zarr wind_gust_surface. On GFS core: upgrade to BUFKIT momentum-transfer gust when available.
    gust10 = pd.Series(
        np.where(use_bufkit_as_gust, np.maximum(bk_gust_raw.fillna(0.0).to_numpy(dtype=float), spd10.to_numpy(dtype=float)), gust_zarr.to_numpy(dtype=float)),
        index=out.index,
        dtype=float,
    )
    out["raw_gust_source"] = np.where(
        has_raw_gust_arr,
        "zarr_gust",
        np.where(use_bufkit_as_gust, "bufkit_gust", "zarr_10m_wind"),
    )

    gust_nbhd_raw = _num_col(out, "nwp_gust_nbhd_max", gust_zarr)
    gust_nbhd_max = np.maximum(gust_nbhd_raw, gust_zarr)
    gust_nbhd_spread = np.maximum(0.0, _num_col(out, "nwp_gust_nbhd_spread", gust_nbhd_max - gust_zarr))
    spd80_nbhd_max = np.maximum(_num_col(out, "nwp_spd80_nbhd_max", spd80), spd80)

    t2m = _num_col(out, "nwp_temp_2m", 45.0)
    rh2m = _num_col(out, "nwp_rh_2m", 45.0).clip(0.0, 100.0)
    td2m = _num_col(out, "nwp_dewpoint_2m", t2m - 12.0)
    mslp = _num_col(out, "nwp_mslp", 1013.25)
    swrad = _num_col(out, "nwp_swrad", 0.0).clip(0.0, 1365.0)
    tcc = _num_col(out, "nwp_tcc", 0.0).clip(0.0, 100.0)
    dir_deg = _num_col(out, "nwp_dir_10m", 240.0).to_numpy(dtype=float)

    out["nwp_speed_10m"] = spd10
    out["nwp_gust_10m"] = gust10
    out["nwp_speed_80m"] = spd80
    out["nwp_gust_nbhd_max"] = gust_nbhd_max
    out["nwp_gust_nbhd_spread"] = gust_nbhd_spread
    out["nwp_spd80_nbhd_max"] = spd80_nbhd_max
    out["nwp_temp_2m"] = t2m
    out["nwp_rh_2m"] = rh2m
    out["dewpoint_depression_2m"] = np.clip(t2m - td2m, 0.0, 80.0)
    out["nwp_tcc"] = tcc
    out["nwp_swrad"] = swrad
    out["nwp_mslp"] = mslp

    # Regional synoptic geostrophic wind & horizontal thermal gradient
    geo_wspd = _num_col(out, "geo_wspd_mph", spd80).clip(0.0, 180.0)
    geo_wdir = _num_col(out, "geo_wdir_deg", pd.Series(dir_deg, index=out.index)).to_numpy(dtype=float)
    geo_grad_t = _num_col(out, "geo_grad_t2m_f_per_100km", 0.0).clip(0.0, 40.0)

    out["geo_wspd_mph"] = geo_wspd
    out["geo_wdir_sin"] = np.sin(np.deg2rad(geo_wdir))
    out["geo_wdir_cos"] = np.cos(np.deg2rad(geo_wdir))
    geo_ne_cos = np.cos(np.deg2rad(_circ_diff_deg(geo_wdir, 35.0)))
    out["geo_ne_flow_mph"] = geo_ne_cos * geo_wspd
    out["geo_cross_barrier_abs"] = np.abs(geo_ne_cos) * geo_wspd
    out["geo_to_sfc_ratio"] = geo_wspd / (spd10 + 2.0)
    out["geo_grad_t2m_f_per_100km"] = geo_grad_t

    # Cloud ceiling presence & height above station (clear sky filled cleanly at 15,000 m)
    if "nwp_cloud_ceiling_m" in out.columns:
        ceil_raw = pd.to_numeric(out["nwp_cloud_ceiling_m"], errors="coerce")
        out["has_cloud_ceiling"] = ceil_raw.notna().astype(float)
        ceil_filled = ceil_raw.fillna(15000.0).clip(0.0, 15000.0)
        out["nwp_cloud_ceiling_m"] = ceil_filled
        out["ceiling_above_station_m"] = np.clip(ceil_filled - out["elev_m"], -500.0, 13000.0)
    else:
        out["has_cloud_ceiling"] = 0.0
        out["nwp_cloud_ceiling_m"] = 15000.0
        out["ceiling_above_station_m"] = 15000.0 - out["elev_m"]

    # Downward longwave radiation (now pulled on both HRRR and GFS core)
    has_dlwrf = _has_real_col(out, "nwp_dlwrf")
    if has_dlwrf:
        out["nwp_dlwrf"] = _num_col(out, "nwp_dlwrf", 280.0)

    # GFS-specific real extra core fields
    has_t80 = _has_real_col(out, "nwp_temp_80m")
    if has_t80:
        t80 = _num_col(out, "nwp_temp_80m", t2m)
        out["nwp_temp_80m"] = t80
        out["nwp_lapse_80m_2m"] = t2m - t80

    if _has_real_col(out, "nwp_pres_80m"):
        out["nwp_pres_80m"] = _num_col(out, "nwp_pres_80m", 780.0)

    has_spd100 = _has_real_col(out, "nwp_speed_100m")
    if has_spd100:
        spd100 = _num_col(out, "nwp_speed_100m", spd80)
        out["nwp_speed_100m"] = spd100
        out["nwp_shear_100_10"] = spd100 - spd10

    if _has_real_col(out, "nwp_pwat"):
        out["nwp_pwat"] = _num_col(out, "nwp_pwat", 10.0)

    # Native-level BUFKIT vertical sounding features (graceful physical fallbacks for any unmatched cycles)
    if has_bufkit_dataset:
        has_bk_row = pd.to_numeric(out["snd_wspd_3850m"], errors="coerce").notna().astype(float)
        out["has_bufkit_sounding"] = has_bk_row
        crest_fallback = np.maximum(spd80, geo_wspd)
        out["snd_bufkit_gust_mph"] = _num_col(out, "snd_bufkit_gust_mph", gust10).clip(0.0, 140.0)
        out["snd_inv_base_msl_m"] = _num_col(out, "snd_inv_base_msl_m", 4500.0).clip(2200.0, 7000.0)
        out["snd_inv_top_msl_m"] = _num_col(out, "snd_inv_top_msl_m", out["snd_inv_base_msl_m"] + 300.0).clip(2200.0, 8000.0)
        out["snd_inv_rel_crest_m"] = _num_col(out, "snd_inv_rel_crest_m", out["snd_inv_base_msl_m"] - 3851.0)
        out["snd_inv_rel_station_m"] = out["snd_inv_base_msl_m"] - out["elev_m"]
        out["snd_inv_strength_dtheta_k"] = _num_col(out, "snd_inv_strength_dtheta_k", 1.5).clip(0.0, 35.0)
        out["snd_inv_max_dtdz_k_km"] = _num_col(out, "snd_inv_max_dtdz_k_km", -5.0).clip(-15.0, 50.0)
        out["snd_inv_max_n2"] = _num_col(out, "snd_inv_max_n2", 1.5e-4).clip(0.0, 0.005)
        out["snd_inv_at_crest_score"] = _num_col(out, "snd_inv_at_crest_score", 0.5).clip(0.0, 35.0)

        out["snd_wspd_3500m"] = _num_col(out, "snd_wspd_3500m", crest_fallback).clip(0.0, 160.0)
        out["snd_wspd_3850m"] = _num_col(out, "snd_wspd_3850m", crest_fallback).clip(0.0, 160.0)
        out["snd_wspd_4200m"] = _num_col(out, "snd_wspd_4200m", out["snd_wspd_3850m"]).clip(0.0, 160.0)
        out["snd_wspd_5500m"] = _num_col(out, "snd_wspd_5500m", out["snd_wspd_4200m"]).clip(0.0, 180.0)
        out["snd_wdir_3850m_sin"] = _num_col(out, "snd_wdir_3850m_sin", out["geo_wdir_sin"]).clip(-1.0, 1.0)
        out["snd_wdir_3850m_cos"] = _num_col(out, "snd_wdir_3850m_cos", out["geo_wdir_cos"]).clip(-1.0, 1.0)

        out["snd_u_ne_3500m"] = _num_col(out, "snd_u_ne_3500m", out["geo_ne_flow_mph"]).clip(-160.0, 160.0)
        out["snd_u_ne_3850m"] = _num_col(out, "snd_u_ne_3850m", out["geo_ne_flow_mph"]).clip(-160.0, 160.0)
        out["snd_u_ne_3850m_pos"] = np.maximum(0.0, out["snd_u_ne_3850m"])
        out["snd_u_ne_4200m"] = _num_col(out, "snd_u_ne_4200m", out["snd_u_ne_3850m"]).clip(-160.0, 160.0)
        out["snd_ne_flow_max_3200_4500m"] = _num_col(out, "snd_ne_flow_max_3200_4500m", out["snd_u_ne_3850m"]).clip(-160.0, 160.0)

        out["snd_vosper_fi"] = _num_col(out, "snd_vosper_fi", 0.5).clip(0.0, 5.0)
        out["snd_nd_mtn_height"] = _num_col(out, "snd_nd_mtn_height", 2.0).clip(0.0, 15.0)
        out["snd_scorer_ratio"] = _num_col(out, "snd_scorer_ratio", 1.0).clip(0.0, 10.0)
        out["snd_crit_layer_rel_crest_m"] = _num_col(out, "snd_crit_layer_rel_crest_m", 6000.0).clip(0.0, 6000.0)
        out["snd_reverse_shear_flag"] = _num_col(out, "snd_reverse_shear_flag", 0.0).clip(0.0, 1.0)
        out["snd_ne_shear_5500_3850"] = _num_col(out, "snd_ne_shear_5500_3850", 0.0).clip(-160.0, 160.0)
        out["snd_veer_5500_3500_deg"] = _num_col(out, "snd_veer_5500_3500_deg", 0.0).clip(-180.0, 180.0)
        out["snd_cir"] = _num_col(out, "snd_cir", 1.0).clip(0.0, 10.0)
        out["snd_ne_wave_break_idx"] = _num_col(out, "snd_ne_wave_break_idx", 0.0).clip(0.0, 2000.0)
        out["snd_ne_trapped_wave_idx"] = _num_col(out, "snd_ne_trapped_wave_idx", 0.0).clip(0.0, 5000.0)

    # Step-normalized 1-step ramp rates within each (station_id, init_time_utc) trajectory
    traj_grp = out.groupby(["station_id", "init_time_utc"], sort=False)
    dt_prev = (out["lead_hours"] - traj_grp["lead_hours"].shift(1)).fillna(1.0).clip(lower=1.0)
    prev_gust_step = traj_grp["nwp_gust_10m"].shift(1).fillna(gust10)
    out["nwp_gust_ramp_rate"] = (gust10 - prev_gust_step) / dt_prev

    prev_dir_step = traj_grp["nwp_dir_10m"].shift(1).fillna(out["nwp_dir_10m"]).to_numpy(dtype=float)
    out["dir_shift_rate_abs"] = np.abs(_circ_diff_deg(dir_deg, prev_dir_step)) / dt_prev.to_numpy(dtype=float)

    # Exact -3h, +3h, and -6h trajectory lookups (stride-invariant across 1h and 3h grids)
    has_upper_air = _has_real_col(out, "nwp_wspd_700", min_valid_frac=0.50)

    cols_m3 = ["nwp_gust_10m", "nwp_temp_2m", "nwp_mslp", "geo_wspd_mph"]
    if has_dlwrf:
        cols_m3.append("nwp_dlwrf")
    if has_bufkit_dataset:
        cols_m3.append("snd_wspd_3850m")
    if has_upper_air:
        cols_m3.append("nwp_wspd_700")

    cols_p3 = ["nwp_gust_10m", "geo_wspd_mph"]
    if has_bufkit_dataset:
        cols_p3.append("snd_wspd_3850m")
    if has_upper_air:
        cols_p3.append("nwp_wspd_700")

    cols_m6 = ["nwp_mslp", "geo_wspd_mph"]
    if has_bufkit_dataset:
        cols_m6.extend(["snd_wspd_3850m", "snd_u_ne_3850m"])
    if has_upper_air and _has_real_col(out, "nwp_gph_700", min_valid_frac=0.50):
        cols_m6.append("nwp_gph_700")
    if has_upper_air and _has_real_col(out, "nwp_gph_500", min_valid_frac=0.50):
        cols_m6.append("nwp_gph_500")

    off_m3 = _lookup_lead_offset(out, cols_m3, offset_hours=-3)
    off_p3 = _lookup_lead_offset(out, cols_p3, offset_hours=3)
    off_m6 = _lookup_lead_offset(out, cols_m6, offset_hours=-6)

    g_m3 = off_m3["nwp_gust_10m_off-3"].fillna(gust10)
    g_p3 = off_p3["nwp_gust_10m_off+3"].fillna(gust10)
    out["nwp_gust_prev_3h"] = g_m3
    out["nwp_gust_next_3h"] = g_p3
    out["nwp_gust_delta_3h"] = gust10 - g_m3
    out["nwp_gust_win6_max"] = np.maximum(np.maximum(g_m3, gust10), g_p3)
    out["nwp_gust_win6_spread"] = out["nwp_gust_win6_max"] - np.minimum(np.minimum(g_m3, gust10), g_p3)

    geo_m3 = off_m3["geo_wspd_mph_off-3"].fillna(geo_wspd)
    geo_p3 = off_p3["geo_wspd_mph_off+3"].fillna(geo_wspd)
    out["geo_wspd_win6_max"] = np.maximum(np.maximum(geo_m3, geo_wspd), geo_p3)
    out["geo_wspd_delta_6h"] = geo_wspd - off_m6["geo_wspd_mph_off-6"].fillna(geo_wspd)

    out["temp_tendency_3h"] = t2m - off_m3["nwp_temp_2m_off-3"].fillna(t2m)
    out["mslp_tendency_3h"] = mslp - off_m3["nwp_mslp_off-3"].fillna(mslp)
    out["mslp_tendency_6h"] = mslp - off_m6["nwp_mslp_off-6"].fillna(mslp)
    if has_dlwrf:
        out["dlwrf_tendency_3h"] = out["nwp_dlwrf"] - off_m3["nwp_dlwrf_off-3"].fillna(out["nwp_dlwrf"])

    if has_bufkit_dataset:
        w3850 = out["snd_wspd_3850m"]
        w3850_m3 = off_m3["snd_wspd_3850m_off-3"].fillna(w3850)
        w3850_p3 = off_p3["snd_wspd_3850m_off+3"].fillna(w3850)
        out["snd_wspd_3850m_win6_max"] = np.maximum(np.maximum(w3850_m3, w3850), w3850_p3)
        out["snd_wspd_3850m_delta_6h"] = w3850 - off_m6["snd_wspd_3850m_off-6"].fillna(w3850)
        out["snd_u_ne_3850m_delta_6h"] = out["snd_u_ne_3850m"] - off_m6["snd_u_ne_3850m_off-6"].fillna(out["snd_u_ne_3850m"])

    # Surface shear, direction, & San Francisco Peaks NNE/NE lee-side terrain interactions
    out["gust_factor_nwp"] = gust10 / (spd10 + 1.0)
    out["wind_shear_80_10"] = spd80 - spd10
    out["ratio_80_10"] = spd80 / np.maximum(spd10, 0.5)

    rad10 = np.deg2rad(dir_deg)
    out["dir_sin"] = np.sin(rad10)
    out["dir_cos"] = np.cos(rad10)

    ne_rad = np.deg2rad(_circ_diff_deg(dir_deg, 35.0))
    out["ne_flow_alignment"] = np.cos(ne_rad)
    out["ne_lee_mask"] = np.clip(out["ne_flow_alignment"], 0.0, 1.0)
    out["ne_lee_gust_potential"] = out["ne_lee_mask"] * gust10
    out["ne_lee_ridge_interaction"] = out["ne_lee_mask"] * out["is_high_ridge"] * spd10
    out["canyon_channel_cos"] = np.cos(np.deg2rad(_circ_diff_deg(dir_deg, 315.0)))

    # Time & diurnal encodings
    init_hr = out["init_time_utc"].dt.hour.to_numpy(dtype=float)
    val_hr = out["valid_time_utc"].dt.hour.to_numpy(dtype=float)
    val_mo = out["valid_time_utc"].dt.month.to_numpy(dtype=float)

    out["init_hour_sin"] = np.sin(2.0 * np.pi * init_hr / 24.0)
    out["init_hour_cos"] = np.cos(2.0 * np.pi * init_hr / 24.0)
    out["valid_hour_sin"] = np.sin(2.0 * np.pi * val_hr / 24.0)
    out["valid_hour_cos"] = np.cos(2.0 * np.pi * val_hr / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * val_mo / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * val_mo / 12.0)
    out["nocturnal_flag"] = ((val_hr >= 2) & (val_hr <= 13)).astype(float)
    out["cooling_3h_proxy_f"] = np.maximum(0.0, -out["temp_tendency_3h"]) * (0.5 + 0.5 * out["nocturnal_flag"])

    # Default wind anchor (overwritten by leak-free trained multi-predictor anchor in train.py)
    out["wind_anchor_mph"] = gust10.copy()

    # Upgraded High-Wind Specialist gate signal combining surface, neighborhood, synoptic, & BUFKIT crest forcing
    gate_sig = np.maximum(np.maximum(gust10, gust_nbhd_max), np.maximum(spd80, 0.75 * geo_wspd))
    if has_spd100:
        gate_sig = np.maximum(gate_sig, out["nwp_speed_100m"])
    if has_bufkit_dataset:
        gate_sig = np.maximum(gate_sig, np.maximum(0.90 * out["snd_wspd_3850m"], out["snd_bufkit_gust_mph"]))
    out["wind_gate_signal_mph"] = gate_sig

    # Optional virtual upper-air physics (only built when explicitly opted into --upper-air)
    if has_upper_air:
        w700 = _num_col(out, "nwp_wspd_700", spd80)
        w850 = _num_col(out, "nwp_wspd_850", w700)
        w600 = _num_col(out, "nwp_wspd_600", w700)
        w500 = _num_col(out, "nwp_wspd_500", w600)
        d700 = _num_col(out, "nwp_wdir_700", pd.Series(dir_deg, index=out.index)).to_numpy(dtype=float)
        d600 = _num_col(out, "nwp_wdir_600", pd.Series(d700, index=out.index)).to_numpy(dtype=float)
        t850 = _num_col(out, "nwp_temp_850", t2m)
        t700 = _num_col(out, "nwp_temp_700", t2m)
        t600 = _num_col(out, "nwp_temp_600", t700)
        t500 = _num_col(out, "nwp_temp_500", t600)

        out["nwp_wspd_850"] = w850
        out["nwp_wspd_700"] = w700
        out["nwp_wspd_600"] = w600
        out["nwp_wspd_500"] = w500
        w700_m3 = off_m3["nwp_wspd_700_off-3"].fillna(w700)
        w700_p3 = off_p3["nwp_wspd_700_off+3"].fillna(w700)
        out["nwp_wspd_700_win6_max"] = np.maximum(np.maximum(w700_m3, w700), w700_p3)
        out["max_wind_envelope_mph"] = np.maximum(np.maximum(gust10, w850), w700)
        out["wind_gate_signal_mph"] = np.maximum(out["wind_gate_signal_mph"], 0.70 * w700)

        out["wdir_700_sin"] = np.sin(np.deg2rad(d700))
        out["wdir_700_cos"] = np.cos(np.deg2rad(d700))
        out["wdir_600_sin"] = np.sin(np.deg2rad(d600))
        out["wdir_600_cos"] = np.cos(np.deg2rad(d600))

        ne_cos_700 = np.cos(np.deg2rad(_circ_diff_deg(d700, 35.0)))
        ne_cos_600 = np.cos(np.deg2rad(_circ_diff_deg(d600, 35.0)))
        out["ne_flow_700_mph"] = ne_cos_700 * w700
        out["ne_flow_600_mph"] = ne_cos_600 * w600
        out["cross_barrier_700_abs"] = np.abs(ne_cos_700) * w700

        out["shear_700_10_mph"] = w700 - spd10
        out["shear_600_10_mph"] = w600 - spd10
        out["shear_500_700_mph"] = w500 - w700
        out["veer_700_10_deg"] = _circ_diff_deg(d700, dir_deg)

        out["nwp_temp_850"] = t850
        out["nwp_temp_700"] = t700
        out["nwp_temp_600"] = t600
        out["nwp_temp_500"] = t500
        out["lapse_850_700_f"] = t850 - t700
        out["lapse_700_600_f"] = t700 - t600
        out["lapse_700_500_f"] = t700 - t500
        out["stab_sfc_700_f"] = t2m - t700
        out["crest_stability_600_700_f"] = (t600 - t700) + 12.0
        pos_crest_stab = np.clip(out["crest_stability_600_700_f"], 0.0, 25.0)
        out["wave_break_ne_700_idx"] = pos_crest_stab * np.maximum(0.0, out["ne_flow_700_mph"]) / 10.0
        out["wave_break_600_idx"] = pos_crest_stab * np.abs(out["ne_flow_600_mph"]) / 10.0

        if _has_real_col(out, "nwp_rh_700", min_valid_frac=0.50):
            out["nwp_rh_700"] = _num_col(out, "nwp_rh_700", 50.0)
        if _has_real_col(out, "nwp_gph_700", min_valid_frac=0.50):
            gph700 = _num_col(out, "nwp_gph_700", 3080.0)
            out["nwp_gph_700"] = gph700
            out["gph_700_tendency_6h"] = gph700 - off_m6["nwp_gph_700_off-6"].fillna(gph700)
        if _has_real_col(out, "nwp_gph_500", min_valid_frac=0.50):
            gph500 = _num_col(out, "nwp_gph_500", 5720.0)
            out["nwp_gph_500"] = gph500
            out["gph_500_tendency_6h"] = gph500 - off_m6["nwp_gph_500_off-6"].fillna(gph500)

    dec_med, dec_p90 = _compute_frozen_obs_residuals(out, obs_df=obs_df, is_live=is_live)
    out["decayed_obs_residual_mph"] = dec_med
    out["decayed_obs_p90_residual_mph"] = dec_p90

    return out.drop(columns=["_lead_int"], errors="ignore")