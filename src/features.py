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
    # Elevated thermal inversion & 500 m sliding-slab ridgetop cap
    "snd_inv_base_msl_m",
    "snd_inv_top_msl_m",
    "snd_inv_rel_crest_m",
    "snd_inv_rel_station_m",
    "snd_inv_strength_dtheta_k",
    "snd_inv_max_dtdz_k_km",
    "snd_inv_max_n2",
    "snd_inv_at_crest_score",
    "snd_slab_base_msl_m",
    "snd_slab_rel_crest_m",
    "snd_slab_rel_station_m",
    "snd_slab_dtheta_500m_k",
    "snd_slab_at_crest_score",
    "snd_slab_at_crest_score_win6_max",
    "snd_slab_at_crest_score_delta_6h",
    # Klemp & Lilly (1975) 3-layer stability sandwich
    "snd_n_below_crest",
    "snd_n_at_crest",
    "snd_n_above_crest",
    "snd_stab_crest_to_below",
    "snd_stab_crest_to_above",
    # Crest-level & mid-tropospheric winds + 4-quadrant projections
    "snd_wspd_3500m",
    "snd_wspd_3850m",
    "snd_wspd_4200m",
    "snd_wspd_5500m",
    "snd_max_wspd_3200_4400m",
    "snd_max_wspd_3200_4400m_win6_max",
    "snd_max_wspd_3200_4400m_delta_6h",
    "snd_wspd_3850m_win6_max",
    "snd_wspd_3850m_delta_6h",
    "snd_wdir_3850m_sin",
    "snd_wdir_3850m_cos",
    "snd_crest_nne_mph",
    "snd_crest_se_mph",
    "snd_crest_sw_mph",
    "snd_crest_nw_mph",
    "snd_u_ne_3500m",
    "snd_u_ne_3850m",
    "snd_u_ne_3850m_pos",
    "snd_u_ne_3850m_delta_6h",
    "snd_u_ne_4200m",
    "snd_ne_flow_max_3200_4500m",
    # Nondimensional downslope wave & post-frontal decoupling indices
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
    "crest_to_sfc_gust_ratio",
    "crest_minus_sfc_gust_mph",
    "post_frontal_wave_idx",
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
    key_df: pd.DataFrame,
    val_map: dict[str, pd.Series],
    cols: list[str],
    offset_hours: int,
) -> pd.DataFrame:
    """
    Lookup values at `lead_int + offset_hours` strictly within the same (station_id, init_time_utc)
    forecast trajectory. Stride-invariant across 1h and 3h lead grids.
    """
    ref_dict = {
        "station_id": key_df["station_id"],
        "init_time_utc": key_df["init_time_utc"],
        "_lead_int": key_df["_lead_int"] - int(offset_hours),
    }
    rename_map: dict[str, str] = {}
    for c in cols:
        out_name = f"{c}_off{offset_hours:+d}"
        ref_dict[out_name] = val_map[c]
        rename_map[c] = out_name

    ref = pd.DataFrame(ref_dict, index=key_df.index).drop_duplicates(
        subset=["station_id", "init_time_utc", "_lead_int"], keep="last"
    )
    merged = pd.merge(
        key_df[["station_id", "init_time_utc", "_lead_int"]],
        ref,
        on=["station_id", "init_time_utc", "_lead_int"],
        how="left",
    )
    merged.index = key_df.index
    return merged[list(rename_map.values())]


def _compute_frozen_obs_residuals(
    base_df: pd.DataFrame,
    obs_df: pd.DataFrame | None,
    is_live: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute strictly leak-free pre-init 3-hour median & p90 observation residuals (`obs - nwp_gust_10m`)
    and decay them exponentially over forecast lead time (`tau = 12h`).
    """
    n = len(base_df)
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

    min_h = min(hr_stats["hour_utc"].min(), base_df["init_time_utc"].min()) - pd.Timedelta(hours=4)
    max_h = max(hr_stats["hour_utc"].max(), base_df["init_time_utc"].max()) + pd.Timedelta(hours=2)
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
        base_df.sort_values(["station_id", "init_time_utc", "lead_hours"])
        .groupby(["station_id", "init_time_utc"], as_index=False)["nwp_gust_10m"]
        .first()
        .rename(columns={"nwp_gust_10m": "_f0_nwp_gust"})
    )
    init_err = pd.merge(f0_nwp, prior_lookup, on=["station_id", "init_time_utc"], how="left")
    init_err["_init_med_res"] = (init_err["_pre3_obs_med"] - init_err["_f0_nwp_gust"]).fillna(0.0).clip(-15.0, 45.0)
    init_err["_init_p90_res"] = (init_err["_pre3_obs_p90"] - init_err["_f0_nwp_gust"]).fillna(0.0).clip(-10.0, 50.0)

    joined = pd.merge(
        base_df[["station_id", "init_time_utc", "valid_time_utc", "lead_hours", "nwp_gust_10m"]],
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

            st_mask = (base_df["station_id"] == sid).to_numpy()
            if not np.any(st_mask):
                continue
            st_rows = base_df.loc[st_mask]
            idx_near = int((st_rows["valid_time_utc"] - latest_t).abs().idxmin())
            ref_nwp = float(base_df.loc[idx_near, "nwp_gust_10m"])

            live_med_res = float(np.clip(float(tail_obs.median()) - ref_nwp, -15.0, 45.0))
            live_p90_res = float(np.clip(float(np.quantile(tail_obs, 0.90)) - ref_nwp, -10.0, 50.0))

            fut_mask = st_mask & (base_df["valid_time_utc"] > latest_t).to_numpy()
            if np.any(fut_mask):
                hrs_ahead = (
                    (base_df.loc[fut_mask, "valid_time_utc"] - latest_t).dt.total_seconds().to_numpy(dtype=float)
                    / 3600.0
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
    native-level `KFLG` BUFKIT vertical soundings (de-fragmented via single-pass `pd.concat`).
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

    lead_int = pd.Series(np.rint(out["lead_hours"].to_numpy(dtype=float)).astype(int), index=out.index)
    key_df = pd.DataFrame(
        {
            "station_id": out["station_id"],
            "init_time_utc": out["init_time_utc"],
            "_lead_int": lead_int,
        },
        index=out.index,
    )

    new_cols: dict[str, pd.Series | np.ndarray] = {}

    # Station & terrain metadata
    elev_m = out["station_id"].map(lambda s: float(meta.get(s, {}).get("elevation_m", 2137.0))).astype(float)
    lat = out["station_id"].map(lambda s: float(meta.get(s, {}).get("lat", 35.19))).astype(float)
    lon = out["station_id"].map(lambda s: float(meta.get(s, {}).get("lon", -111.65))).astype(float)
    station_code = out["station_id"].map(sid_to_code).fillna(-1).astype(int)
    network_group_code = (
        out["station_id"]
        .map(lambda s: grp_to_code.get(str(meta.get(s, {}).get("network_group", "OTHER")), len(NETWORK_GROUPS) - 1))
        .astype(int)
    )
    is_high_ridge = (elev_m >= 2800.0).astype(float)
    elev_diff_from_flg_m = elev_m - 2137.0

    new_cols["elev_m"] = elev_m
    new_cols["lat"] = lat
    new_cols["lon"] = lon
    new_cols["station_code"] = station_code
    new_cols["network_group_code"] = network_group_code
    new_cols["is_high_ridge"] = is_high_ridge
    new_cols["elev_diff_from_flg_m"] = elev_diff_from_flg_m

    # Core surface, 80m, & local neighborhood variables
    spd10 = _num_col(out, "nwp_speed_10m", 0.0)
    gust_col = "nwp_gust_surface" if "nwp_gust_surface" in out.columns else "nwp_gust_10m"
    gust_zarr = pd.Series(
        np.maximum(_num_col(out, gust_col, spd10).to_numpy(dtype=float), spd10.to_numpy(dtype=float)),
        index=out.index,
        dtype=float,
    )
    spd80 = _num_col(out, "nwp_speed_80m", spd10 * 1.15)

    has_raw_gust_arr = (
        pd.to_numeric(out["nwp_has_raw_gust"], errors="coerce").fillna(1).to_numpy(dtype=float) > 0.5
        if "nwp_has_raw_gust" in out.columns
        else np.ones(len(out), dtype=bool)
    )

    has_bufkit_dataset = _has_real_col(out, "snd_wspd_3850m", min_valid_frac=0.05)
    bk_gust_raw = (
        pd.to_numeric(out["snd_bufkit_gust_mph"], errors="coerce")
        if "snd_bufkit_gust_mph" in out.columns
        else pd.Series(np.nan, index=out.index, dtype=float)
    )
    use_bufkit_as_gust = (~has_raw_gust_arr) & bk_gust_raw.notna().to_numpy()

    gust10 = pd.Series(
        np.where(
            use_bufkit_as_gust,
            np.maximum(bk_gust_raw.fillna(0.0).to_numpy(dtype=float), spd10.to_numpy(dtype=float)),
            gust_zarr.to_numpy(dtype=float),
        ),
        index=out.index,
        dtype=float,
    )
    new_cols["raw_gust_source"] = np.where(
        has_raw_gust_arr,
        "zarr_gust",
        np.where(use_bufkit_as_gust, "bufkit_gust", "zarr_10m_wind"),
    )

    gust_nbhd_raw = _num_col(out, "nwp_gust_nbhd_max", gust_zarr)
    gust_nbhd_max = pd.Series(
        np.maximum(gust_nbhd_raw.to_numpy(dtype=float), gust_zarr.to_numpy(dtype=float)),
        index=out.index,
        dtype=float,
    )
    gust_nbhd_spread = pd.Series(
        np.maximum(0.0, _num_col(out, "nwp_gust_nbhd_spread", gust_nbhd_max - gust_zarr).to_numpy(dtype=float)),
        index=out.index,
        dtype=float,
    )
    spd80_nbhd_max = pd.Series(
        np.maximum(_num_col(out, "nwp_spd80_nbhd_max", spd80).to_numpy(dtype=float), spd80.to_numpy(dtype=float)),
        index=out.index,
        dtype=float,
    )

    t2m = _num_col(out, "nwp_temp_2m", 45.0)
    rh2m = _num_col(out, "nwp_rh_2m", 45.0).clip(0.0, 100.0)
    td2m = _num_col(out, "nwp_dewpoint_2m", t2m - 12.0)
    mslp = _num_col(out, "nwp_mslp", 1013.25)
    swrad = _num_col(out, "nwp_swrad", 0.0).clip(0.0, 1365.0)
    tcc = _num_col(out, "nwp_tcc", 0.0).clip(0.0, 100.0)
    dir_series = _num_col(out, "nwp_dir_10m", 240.0)
    dir_deg = dir_series.to_numpy(dtype=float)

    new_cols["nwp_speed_10m"] = spd10
    new_cols["nwp_gust_10m"] = gust10
    new_cols["nwp_speed_80m"] = spd80
    new_cols["nwp_gust_nbhd_max"] = gust_nbhd_max
    new_cols["nwp_gust_nbhd_spread"] = gust_nbhd_spread
    new_cols["nwp_spd80_nbhd_max"] = spd80_nbhd_max
    new_cols["nwp_temp_2m"] = t2m
    new_cols["nwp_rh_2m"] = rh2m
    new_cols["dewpoint_depression_2m"] = np.clip((t2m - td2m).to_numpy(dtype=float), 0.0, 80.0)
    new_cols["nwp_tcc"] = tcc
    new_cols["nwp_swrad"] = swrad
    new_cols["nwp_mslp"] = mslp

    # Regional synoptic geostrophic wind & horizontal thermal gradient
    geo_wspd = _num_col(out, "geo_wspd_mph", spd80).clip(0.0, 180.0)
    geo_wdir = _num_col(out, "geo_wdir_deg", dir_series).to_numpy(dtype=float)
    geo_grad_t = _num_col(out, "geo_grad_t2m_f_per_100km", 0.0).clip(0.0, 40.0)

    geo_wdir_sin = np.sin(np.deg2rad(geo_wdir))
    geo_wdir_cos = np.cos(np.deg2rad(geo_wdir))
    geo_ne_cos = np.cos(np.deg2rad(_circ_diff_deg(geo_wdir, 35.0)))
    geo_ne_flow = pd.Series(geo_ne_cos * geo_wspd.to_numpy(dtype=float), index=out.index, dtype=float)

    new_cols["geo_wspd_mph"] = geo_wspd
    new_cols["geo_wdir_sin"] = geo_wdir_sin
    new_cols["geo_wdir_cos"] = geo_wdir_cos
    new_cols["geo_ne_flow_mph"] = geo_ne_flow
    new_cols["geo_cross_barrier_abs"] = np.abs(geo_ne_cos) * geo_wspd.to_numpy(dtype=float)
    new_cols["geo_to_sfc_ratio"] = geo_wspd.to_numpy(dtype=float) / (spd10.to_numpy(dtype=float) + 2.0)
    new_cols["geo_grad_t2m_f_per_100km"] = geo_grad_t

    # Cloud ceiling presence & height above station
    if "nwp_cloud_ceiling_m" in out.columns:
        ceil_raw = pd.to_numeric(out["nwp_cloud_ceiling_m"], errors="coerce")
        new_cols["has_cloud_ceiling"] = ceil_raw.notna().astype(float)
        ceil_filled = ceil_raw.fillna(15000.0).clip(0.0, 15000.0)
        new_cols["nwp_cloud_ceiling_m"] = ceil_filled
        new_cols["ceiling_above_station_m"] = np.clip((ceil_filled - elev_m).to_numpy(dtype=float), -500.0, 13000.0)
    else:
        new_cols["has_cloud_ceiling"] = np.zeros(len(out), dtype=float)
        new_cols["nwp_cloud_ceiling_m"] = np.full(len(out), 15000.0, dtype=float)
        new_cols["ceiling_above_station_m"] = 15000.0 - elev_m.to_numpy(dtype=float)

    # Downward longwave radiation
    has_dlwrf = _has_real_col(out, "nwp_dlwrf")
    dlwrf = _num_col(out, "nwp_dlwrf", 280.0) if has_dlwrf else None
    if has_dlwrf and dlwrf is not None:
        new_cols["nwp_dlwrf"] = dlwrf

    # GFS-specific real extra core fields
    if _has_real_col(out, "nwp_temp_80m"):
        t80 = _num_col(out, "nwp_temp_80m", t2m)
        new_cols["nwp_temp_80m"] = t80
        new_cols["nwp_lapse_80m_2m"] = t2m - t80

    if _has_real_col(out, "nwp_pres_80m"):
        new_cols["nwp_pres_80m"] = _num_col(out, "nwp_pres_80m", 780.0)

    has_spd100 = _has_real_col(out, "nwp_speed_100m")
    spd100 = _num_col(out, "nwp_speed_100m", spd80) if has_spd100 else None
    if has_spd100 and spd100 is not None:
        new_cols["nwp_speed_100m"] = spd100
        new_cols["nwp_shear_100_10"] = spd100 - spd10

    if _has_real_col(out, "nwp_pwat"):
        new_cols["nwp_pwat"] = _num_col(out, "nwp_pwat", 10.0)

    # Native-level BUFKIT vertical sounding features
    snd_wspd_3850m = None
    snd_max_crest = None
    snd_u_ne_3850m = None
    snd_slab_at_crest = None
    snd_bufkit_gust = None

    if has_bufkit_dataset:
        has_bk_row = pd.to_numeric(out["snd_wspd_3850m"], errors="coerce").notna().astype(float)
        crest_fallback = pd.Series(
            np.maximum(spd80.to_numpy(dtype=float), geo_wspd.to_numpy(dtype=float)),
            index=out.index,
            dtype=float,
        )
        snd_bufkit_gust = _num_col(out, "snd_bufkit_gust_mph", gust10).clip(0.0, 140.0)
        inv_base = _num_col(out, "snd_inv_base_msl_m", 4500.0).clip(2200.0, 7000.0)
        inv_top = _num_col(out, "snd_inv_top_msl_m", inv_base + 300.0).clip(2200.0, 8000.0)
        slab_base = _num_col(out, "snd_slab_base_msl_m", inv_base).clip(2200.0, 7000.0)
        snd_slab_at_crest = _num_col(out, "snd_slab_at_crest_score", 0.5).clip(0.0, 35.0)

        snd_wspd_3500m = _num_col(out, "snd_wspd_3500m", crest_fallback).clip(0.0, 160.0)
        snd_wspd_3850m = _num_col(out, "snd_wspd_3850m", crest_fallback).clip(0.0, 160.0)
        snd_wspd_4200m = _num_col(out, "snd_wspd_4200m", snd_wspd_3850m).clip(0.0, 160.0)
        snd_wspd_5500m = _num_col(out, "snd_wspd_5500m", snd_wspd_4200m).clip(0.0, 180.0)
        snd_max_crest = _num_col(out, "snd_max_wspd_3200_4400m", snd_wspd_3850m).clip(0.0, 175.0)

        snd_u_ne_3850m = _num_col(out, "snd_u_ne_3850m", geo_ne_flow).clip(-160.0, 160.0)
        snd_u_ne_pos = np.maximum(0.0, snd_u_ne_3850m.to_numpy(dtype=float))

        new_cols["has_bufkit_sounding"] = has_bk_row
        new_cols["snd_bufkit_gust_mph"] = snd_bufkit_gust
        new_cols["snd_inv_base_msl_m"] = inv_base
        new_cols["snd_inv_top_msl_m"] = inv_top
        new_cols["snd_inv_rel_crest_m"] = _num_col(out, "snd_inv_rel_crest_m", inv_base - 3851.0)
        new_cols["snd_inv_rel_station_m"] = inv_base - elev_m
        new_cols["snd_inv_strength_dtheta_k"] = _num_col(out, "snd_inv_strength_dtheta_k", 1.5).clip(0.0, 35.0)
        new_cols["snd_inv_max_dtdz_k_km"] = _num_col(out, "snd_inv_max_dtdz_k_km", -5.0).clip(-15.0, 50.0)
        new_cols["snd_inv_max_n2"] = _num_col(out, "snd_inv_max_n2", 1.5e-4).clip(0.0, 0.005)
        new_cols["snd_inv_at_crest_score"] = _num_col(out, "snd_inv_at_crest_score", 0.5).clip(0.0, 35.0)

        new_cols["snd_slab_base_msl_m"] = slab_base
        new_cols["snd_slab_rel_crest_m"] = _num_col(out, "snd_slab_rel_crest_m", slab_base - 3851.0)
        new_cols["snd_slab_rel_station_m"] = slab_base - elev_m
        new_cols["snd_slab_dtheta_500m_k"] = _num_col(out, "snd_slab_dtheta_500m_k", 1.5).clip(0.0, 35.0)
        new_cols["snd_slab_at_crest_score"] = snd_slab_at_crest

        new_cols["snd_n_below_crest"] = _num_col(out, "snd_n_below_crest", 0.01).clip(0.002, 0.05)
        new_cols["snd_n_at_crest"] = _num_col(out, "snd_n_at_crest", 0.01).clip(0.002, 0.05)
        new_cols["snd_n_above_crest"] = _num_col(out, "snd_n_above_crest", 0.01).clip(0.002, 0.05)
        new_cols["snd_stab_crest_to_below"] = _num_col(out, "snd_stab_crest_to_below", 1.0).clip(0.1, 8.0)
        new_cols["snd_stab_crest_to_above"] = _num_col(out, "snd_stab_crest_to_above", 1.0).clip(0.1, 8.0)

        new_cols["snd_wspd_3500m"] = snd_wspd_3500m
        new_cols["snd_wspd_3850m"] = snd_wspd_3850m
        new_cols["snd_wspd_4200m"] = snd_wspd_4200m
        new_cols["snd_wspd_5500m"] = snd_wspd_5500m
        new_cols["snd_max_wspd_3200_4400m"] = snd_max_crest
        new_cols["snd_wdir_3850m_sin"] = _num_col(out, "snd_wdir_3850m_sin", pd.Series(geo_wdir_sin, index=out.index)).clip(-1.0, 1.0)
        new_cols["snd_wdir_3850m_cos"] = _num_col(out, "snd_wdir_3850m_cos", pd.Series(geo_wdir_cos, index=out.index)).clip(-1.0, 1.0)

        new_cols["snd_crest_nne_mph"] = _num_col(out, "snd_crest_nne_mph", pd.Series(snd_u_ne_pos, index=out.index)).clip(0.0, 160.0)
        new_cols["snd_crest_se_mph"] = _num_col(out, "snd_crest_se_mph", 0.0).clip(0.0, 160.0)
        new_cols["snd_crest_sw_mph"] = _num_col(out, "snd_crest_sw_mph", 0.0).clip(0.0, 160.0)
        new_cols["snd_crest_nw_mph"] = _num_col(out, "snd_crest_nw_mph", 0.0).clip(0.0, 160.0)

        new_cols["snd_u_ne_3500m"] = _num_col(out, "snd_u_ne_3500m", geo_ne_flow).clip(-160.0, 160.0)
        new_cols["snd_u_ne_3850m"] = snd_u_ne_3850m
        new_cols["snd_u_ne_3850m_pos"] = snd_u_ne_pos
        new_cols["snd_u_ne_4200m"] = _num_col(out, "snd_u_ne_4200m", snd_u_ne_3850m).clip(-160.0, 160.0)
        new_cols["snd_ne_flow_max_3200_4500m"] = _num_col(out, "snd_ne_flow_max_3200_4500m", snd_u_ne_3850m).clip(-160.0, 160.0)

        new_cols["snd_vosper_fi"] = _num_col(out, "snd_vosper_fi", 0.5).clip(0.0, 5.0)
        new_cols["snd_nd_mtn_height"] = _num_col(out, "snd_nd_mtn_height", 2.0).clip(0.0, 15.0)
        new_cols["snd_scorer_ratio"] = _num_col(out, "snd_scorer_ratio", 1.0).clip(0.0, 10.0)
        new_cols["snd_crit_layer_rel_crest_m"] = _num_col(out, "snd_crit_layer_rel_crest_m", 6000.0).clip(0.0, 6000.0)
        new_cols["snd_reverse_shear_flag"] = _num_col(out, "snd_reverse_shear_flag", 0.0).clip(0.0, 1.0)
        new_cols["snd_ne_shear_5500_3850"] = _num_col(out, "snd_ne_shear_5500_3850", 0.0).clip(-160.0, 160.0)
        new_cols["snd_veer_5500_3500_deg"] = _num_col(out, "snd_veer_5500_3500_deg", 0.0).clip(-180.0, 180.0)
        new_cols["snd_cir"] = _num_col(out, "snd_cir", 1.0).clip(0.0, 10.0)
        new_cols["snd_ne_wave_break_idx"] = _num_col(out, "snd_ne_wave_break_idx", 0.0).clip(0.0, 2000.0)
        new_cols["snd_ne_trapped_wave_idx"] = _num_col(out, "snd_ne_trapped_wave_idx", 0.0).clip(0.0, 5000.0)
        new_cols["snd_any_wave_amp_idx"] = _num_col(out, "snd_any_wave_amp_idx", 0.0).clip(0.0, 4000.0)

        # Crest-to-surface decoupling features (flags post-frontal waves where surface NWP drops while crest roars)
        new_cols["crest_to_sfc_gust_ratio"] = np.clip(
            snd_max_crest.to_numpy(dtype=float) / (gust10.to_numpy(dtype=float) + 3.0),
            0.0,
            15.0,
        )
        new_cols["crest_minus_sfc_gust_mph"] = snd_max_crest.to_numpy(dtype=float) - gust10.to_numpy(dtype=float)

    # Step-normalized 1-step ramp rates within each (station_id, init_time_utc) trajectory
    step_df = pd.DataFrame(
        {
            "station_id": out["station_id"],
            "init_time_utc": out["init_time_utc"],
            "lead_hours": out["lead_hours"],
            "gust10": gust10,
            "dir10": dir_series,
        },
        index=out.index,
    )
    traj_grp = step_df.groupby(["station_id", "init_time_utc"], sort=False)
    dt_prev = (step_df["lead_hours"] - traj_grp["lead_hours"].shift(1)).fillna(1.0).clip(lower=1.0).to_numpy(dtype=float)
    prev_gust_step = traj_grp["gust10"].shift(1).fillna(gust10).to_numpy(dtype=float)
    new_cols["nwp_gust_ramp_rate"] = (gust10.to_numpy(dtype=float) - prev_gust_step) / dt_prev

    prev_dir_step = traj_grp["dir10"].shift(1).fillna(dir_series).to_numpy(dtype=float)
    new_cols["dir_shift_rate_abs"] = np.abs(_circ_diff_deg(dir_deg, prev_dir_step)) / dt_prev

    # Exact -3h, +3h, and -6h trajectory lookups (stride-invariant across 1h and 3h grids)
    has_upper_air = _has_real_col(out, "nwp_wspd_700", min_valid_frac=0.50)
    val_map: dict[str, pd.Series] = {
        "nwp_gust_10m": gust10,
        "nwp_temp_2m": t2m,
        "nwp_mslp": mslp,
        "geo_wspd_mph": geo_wspd,
    }
    cols_m3 = ["nwp_gust_10m", "nwp_temp_2m", "nwp_mslp", "geo_wspd_mph"]
    cols_p3 = ["nwp_gust_10m", "geo_wspd_mph"]
    cols_m6 = ["nwp_mslp", "geo_wspd_mph"]

    if has_dlwrf and dlwrf is not None:
        val_map["nwp_dlwrf"] = dlwrf
        cols_m3.append("nwp_dlwrf")

    if has_bufkit_dataset and snd_wspd_3850m is not None and snd_max_crest is not None and snd_u_ne_3850m is not None and snd_slab_at_crest is not None:
        val_map["snd_wspd_3850m"] = snd_wspd_3850m
        val_map["snd_max_wspd_3200_4400m"] = snd_max_crest
        val_map["snd_u_ne_3850m"] = snd_u_ne_3850m
        val_map["snd_slab_at_crest_score"] = snd_slab_at_crest
        cols_m3.extend(["snd_wspd_3850m", "snd_max_wspd_3200_4400m", "snd_slab_at_crest_score"])
        cols_p3.extend(["snd_wspd_3850m", "snd_max_wspd_3200_4400m", "snd_slab_at_crest_score"])
        cols_m6.extend(["snd_wspd_3850m", "snd_max_wspd_3200_4400m", "snd_u_ne_3850m", "snd_slab_at_crest_score"])

    if has_upper_air:
        w700_s = _num_col(out, "nwp_wspd_700", spd80)
        val_map["nwp_wspd_700"] = w700_s
        cols_m3.append("nwp_wspd_700")
        cols_p3.append("nwp_wspd_700")
        if _has_real_col(out, "nwp_gph_700", min_valid_frac=0.50):
            val_map["nwp_gph_700"] = _num_col(out, "nwp_gph_700", 3080.0)
            cols_m6.append("nwp_gph_700")
        if _has_real_col(out, "nwp_gph_500", min_valid_frac=0.50):
            val_map["nwp_gph_500"] = _num_col(out, "nwp_gph_500", 5720.0)
            cols_m6.append("nwp_gph_500")

    off_m3 = _lookup_lead_offset(key_df, val_map, cols_m3, offset_hours=-3)
    off_p3 = _lookup_lead_offset(key_df, val_map, cols_p3, offset_hours=3)
    off_m6 = _lookup_lead_offset(key_df, val_map, cols_m6, offset_hours=-6)

    g_m3 = off_m3["nwp_gust_10m_off-3"].fillna(gust10)
    g_p3 = off_p3["nwp_gust_10m_off+3"].fillna(gust10)
    g_win6_max = np.maximum(np.maximum(g_m3.to_numpy(dtype=float), gust10.to_numpy(dtype=float)), g_p3.to_numpy(dtype=float))
    g_win6_min = np.minimum(np.minimum(g_m3.to_numpy(dtype=float), gust10.to_numpy(dtype=float)), g_p3.to_numpy(dtype=float))

    new_cols["nwp_gust_prev_3h"] = g_m3
    new_cols["nwp_gust_next_3h"] = g_p3
    new_cols["nwp_gust_delta_3h"] = gust10 - g_m3
    new_cols["nwp_gust_win6_max"] = g_win6_max
    new_cols["nwp_gust_win6_spread"] = g_win6_max - g_win6_min

    geo_m3 = off_m3["geo_wspd_mph_off-3"].fillna(geo_wspd)
    geo_p3 = off_p3["geo_wspd_mph_off+3"].fillna(geo_wspd)
    new_cols["geo_wspd_win6_max"] = np.maximum(
        np.maximum(geo_m3.to_numpy(dtype=float), geo_wspd.to_numpy(dtype=float)),
        geo_p3.to_numpy(dtype=float),
    )
    new_cols["geo_wspd_delta_6h"] = geo_wspd - off_m6["geo_wspd_mph_off-6"].fillna(geo_wspd)

    temp_tend_3h = t2m - off_m3["nwp_temp_2m_off-3"].fillna(t2m)
    mslp_tend_3h = mslp - off_m3["nwp_mslp_off-3"].fillna(mslp)
    mslp_tend_6h = mslp - off_m6["nwp_mslp_off-6"].fillna(mslp)
    new_cols["temp_tendency_3h"] = temp_tend_3h
    new_cols["mslp_tendency_3h"] = mslp_tend_3h
    new_cols["mslp_tendency_6h"] = mslp_tend_6h

    if has_dlwrf and dlwrf is not None:
        new_cols["dlwrf_tendency_3h"] = dlwrf - off_m3["nwp_dlwrf_off-3"].fillna(dlwrf)

    if has_bufkit_dataset and snd_wspd_3850m is not None and snd_max_crest is not None and snd_u_ne_3850m is not None and snd_slab_at_crest is not None:
        w3850_m3 = off_m3["snd_wspd_3850m_off-3"].fillna(snd_wspd_3850m)
        w3850_p3 = off_p3["snd_wspd_3850m_off+3"].fillna(snd_wspd_3850m)
        new_cols["snd_wspd_3850m_win6_max"] = np.maximum(
            np.maximum(w3850_m3.to_numpy(dtype=float), snd_wspd_3850m.to_numpy(dtype=float)),
            w3850_p3.to_numpy(dtype=float),
        )
        new_cols["snd_wspd_3850m_delta_6h"] = snd_wspd_3850m - off_m6["snd_wspd_3850m_off-6"].fillna(snd_wspd_3850m)
        new_cols["snd_u_ne_3850m_delta_6h"] = snd_u_ne_3850m - off_m6["snd_u_ne_3850m_off-6"].fillna(snd_u_ne_3850m)

        mc_m3 = off_m3["snd_max_wspd_3200_4400m_off-3"].fillna(snd_max_crest)
        mc_p3 = off_p3["snd_max_wspd_3200_4400m_off+3"].fillna(snd_max_crest)
        new_cols["snd_max_wspd_3200_4400m_win6_max"] = np.maximum(
            np.maximum(mc_m3.to_numpy(dtype=float), snd_max_crest.to_numpy(dtype=float)),
            mc_p3.to_numpy(dtype=float),
        )
        new_cols["snd_max_wspd_3200_4400m_delta_6h"] = snd_max_crest - off_m6["snd_max_wspd_3200_4400m_off-6"].fillna(snd_max_crest)

        sl_m3 = off_m3["snd_slab_at_crest_score_off-3"].fillna(snd_slab_at_crest)
        sl_p3 = off_p3["snd_slab_at_crest_score_off+3"].fillna(snd_slab_at_crest)
        new_cols["snd_slab_at_crest_score_win6_max"] = np.maximum(
            np.maximum(sl_m3.to_numpy(dtype=float), snd_slab_at_crest.to_numpy(dtype=float)),
            sl_p3.to_numpy(dtype=float),
        )
        new_cols["snd_slab_at_crest_score_delta_6h"] = snd_slab_at_crest - off_m6["snd_slab_at_crest_score_off-6"].fillna(snd_slab_at_crest)

        # Post-frontal downslope mountain-wave index: rising pressure + cold advection + ridgetop slab cap
        new_cols["post_frontal_wave_idx"] = np.clip(
            np.maximum(0.0, mslp_tend_6h.to_numpy(dtype=float))
            * np.maximum(0.0, -temp_tend_3h.to_numpy(dtype=float) + 1.0)
            * snd_slab_at_crest.to_numpy(dtype=float),
            0.0,
            2000.0,
        )

    # Surface shear, direction, & San Francisco Peaks NNE/NE lee-side terrain interactions
    new_cols["gust_factor_nwp"] = gust10.to_numpy(dtype=float) / (spd10.to_numpy(dtype=float) + 1.0)
    new_cols["wind_shear_80_10"] = spd80 - spd10
    new_cols["ratio_80_10"] = spd80.to_numpy(dtype=float) / np.maximum(spd10.to_numpy(dtype=float), 0.5)

    rad10 = np.deg2rad(dir_deg)
    new_cols["dir_sin"] = np.sin(rad10)
    new_cols["dir_cos"] = np.cos(rad10)

    ne_flow_align = np.cos(np.deg2rad(_circ_diff_deg(dir_deg, 35.0)))
    ne_lee_mask = np.clip(ne_flow_align, 0.0, 1.0)
    new_cols["ne_flow_alignment"] = ne_flow_align
    new_cols["ne_lee_mask"] = ne_lee_mask
    new_cols["ne_lee_gust_potential"] = ne_lee_mask * gust10.to_numpy(dtype=float)
    new_cols["ne_lee_ridge_interaction"] = ne_lee_mask * is_high_ridge.to_numpy(dtype=float) * spd10.to_numpy(dtype=float)
    new_cols["canyon_channel_cos"] = np.cos(np.deg2rad(_circ_diff_deg(dir_deg, 315.0)))

    # Time & diurnal encodings
    init_hr = out["init_time_utc"].dt.hour.to_numpy(dtype=float)
    val_hr = out["valid_time_utc"].dt.hour.to_numpy(dtype=float)
    val_mo = out["valid_time_utc"].dt.month.to_numpy(dtype=float)
    nocturnal = ((val_hr >= 2) & (val_hr <= 13)).astype(float)

    new_cols["init_hour_sin"] = np.sin(2.0 * np.pi * init_hr / 24.0)
    new_cols["init_hour_cos"] = np.cos(2.0 * np.pi * init_hr / 24.0)
    new_cols["valid_hour_sin"] = np.sin(2.0 * np.pi * val_hr / 24.0)
    new_cols["valid_hour_cos"] = np.cos(2.0 * np.pi * val_hr / 24.0)
    new_cols["month_sin"] = np.sin(2.0 * np.pi * val_mo / 12.0)
    new_cols["month_cos"] = np.cos(2.0 * np.pi * val_mo / 12.0)
    new_cols["nocturnal_flag"] = nocturnal
    new_cols["cooling_3h_proxy_f"] = np.maximum(0.0, -temp_tend_3h.to_numpy(dtype=float)) * (0.5 + 0.5 * nocturnal)

    # Default wind anchor (overwritten by leak-free trained multi-predictor anchor in train.py)
    new_cols["wind_anchor_mph"] = gust10.to_numpy(dtype=float).copy()

    # Upgraded High-Wind Specialist gate signal combining surface, neighborhood, synoptic, & BUFKIT crest forcing
    gate_sig = np.maximum(
        np.maximum(gust10.to_numpy(dtype=float), gust_nbhd_max.to_numpy(dtype=float)),
        np.maximum(spd80.to_numpy(dtype=float), 0.75 * geo_wspd.to_numpy(dtype=float)),
    )
    if has_spd100 and spd100 is not None:
        gate_sig = np.maximum(gate_sig, spd100.to_numpy(dtype=float))
    if has_bufkit_dataset and snd_wspd_3850m is not None and snd_max_crest is not None and snd_bufkit_gust is not None:
        gate_sig = np.maximum(
            gate_sig,
            np.maximum(
                np.maximum(0.90 * snd_wspd_3850m.to_numpy(dtype=float), 0.95 * snd_max_crest.to_numpy(dtype=float)),
                snd_bufkit_gust.to_numpy(dtype=float),
            ),
        )

    # Optional virtual upper-air physics (only built when explicitly opted into --upper-air)
    if has_upper_air:
        w700 = val_map["nwp_wspd_700"]
        w850 = _num_col(out, "nwp_wspd_850", w700)
        w600 = _num_col(out, "nwp_wspd_600", w700)
        w500 = _num_col(out, "nwp_wspd_500", w600)
        d700 = _num_col(out, "nwp_wdir_700", dir_series).to_numpy(dtype=float)
        d600 = _num_col(out, "nwp_wdir_600", pd.Series(d700, index=out.index)).to_numpy(dtype=float)
        t850 = _num_col(out, "nwp_temp_850", t2m)
        t700 = _num_col(out, "nwp_temp_700", t2m)
        t600 = _num_col(out, "nwp_temp_600", t700)
        t500 = _num_col(out, "nwp_temp_500", t600)

        w700_m3 = off_m3["nwp_wspd_700_off-3"].fillna(w700)
        w700_p3 = off_p3["nwp_wspd_700_off+3"].fillna(w700)
        ne_cos_700 = np.cos(np.deg2rad(_circ_diff_deg(d700, 35.0)))
        ne_cos_600 = np.cos(np.deg2rad(_circ_diff_deg(d600, 35.0)))
        ne_flow_700 = ne_cos_700 * w700.to_numpy(dtype=float)
        ne_flow_600 = ne_cos_600 * w600.to_numpy(dtype=float)
        crest_stab_600_700 = (t600 - t700).to_numpy(dtype=float) + 12.0
        pos_crest_stab = np.clip(crest_stab_600_700, 0.0, 25.0)

        new_cols["nwp_wspd_850"] = w850
        new_cols["nwp_wspd_700"] = w700
        new_cols["nwp_wspd_600"] = w600
        new_cols["nwp_wspd_500"] = w500
        new_cols["nwp_wspd_700_win6_max"] = np.maximum(
            np.maximum(w700_m3.to_numpy(dtype=float), w700.to_numpy(dtype=float)),
            w700_p3.to_numpy(dtype=float),
        )
        new_cols["max_wind_envelope_mph"] = np.maximum(
            np.maximum(gust10.to_numpy(dtype=float), w850.to_numpy(dtype=float)),
            w700.to_numpy(dtype=float),
        )
        gate_sig = np.maximum(gate_sig, 0.70 * w700.to_numpy(dtype=float))

        new_cols["wdir_700_sin"] = np.sin(np.deg2rad(d700))
        new_cols["wdir_700_cos"] = np.cos(np.deg2rad(d700))
        new_cols["wdir_600_sin"] = np.sin(np.deg2rad(d600))
        new_cols["wdir_600_cos"] = np.cos(np.deg2rad(d600))
        new_cols["ne_flow_700_mph"] = ne_flow_700
        new_cols["ne_flow_600_mph"] = ne_flow_600
        new_cols["cross_barrier_700_abs"] = np.abs(ne_cos_700) * w700.to_numpy(dtype=float)
        new_cols["shear_700_10_mph"] = w700 - spd10
        new_cols["shear_600_10_mph"] = w600 - spd10
        new_cols["shear_500_700_mph"] = w500 - w700
        new_cols["veer_700_10_deg"] = _circ_diff_deg(d700, dir_deg)

        new_cols["nwp_temp_850"] = t850
        new_cols["nwp_temp_700"] = t700
        new_cols["nwp_temp_600"] = t600
        new_cols["nwp_temp_500"] = t500
        new_cols["lapse_850_700_f"] = t850 - t700
        new_cols["lapse_700_600_f"] = t700 - t600
        new_cols["lapse_700_500_f"] = t700 - t500
        new_cols["stab_sfc_700_f"] = t2m - t700
        new_cols["crest_stability_600_700_f"] = crest_stab_600_700
        new_cols["wave_break_ne_700_idx"] = pos_crest_stab * np.maximum(0.0, ne_flow_700) / 10.0
        new_cols["wave_break_600_idx"] = pos_crest_stab * np.abs(ne_flow_600) / 10.0

        if _has_real_col(out, "nwp_rh_700", min_valid_frac=0.50):
            new_cols["nwp_rh_700"] = _num_col(out, "nwp_rh_700", 50.0)
        if "nwp_gph_700" in val_map:
            gph700 = val_map["nwp_gph_700"]
            new_cols["nwp_gph_700"] = gph700
            new_cols["gph_700_tendency_6h"] = gph700 - off_m6["nwp_gph_700_off-6"].fillna(gph700)
        if "nwp_gph_500" in val_map:
            gph500 = val_map["nwp_gph_500"]
            new_cols["nwp_gph_500"] = gph500
            new_cols["gph_500_tendency_6h"] = gph500 - off_m6["nwp_gph_500_off-6"].fillna(gph500)

    new_cols["wind_gate_signal_mph"] = gate_sig

    # Frozen pre-init observation residuals computed on a tiny 5-column slice (zero fragmentation)
    res_base = pd.DataFrame(
        {
            "station_id": out["station_id"],
            "init_time_utc": out["init_time_utc"],
            "valid_time_utc": out["valid_time_utc"],
            "lead_hours": out["lead_hours"],
            "nwp_gust_10m": gust10,
        },
        index=out.index,
    )
    dec_med, dec_p90 = _compute_frozen_obs_residuals(res_base, obs_df=obs_df, is_live=is_live)
    new_cols["decayed_obs_residual_mph"] = dec_med
    new_cols["decayed_obs_p90_residual_mph"] = dec_p90

    # Single-pass de-fragmented concat (dropping overwritten source columns first)
    keep_base_cols = [c for c in out.columns if c not in new_cols]
    feat_df = pd.concat([out[keep_base_cols], pd.DataFrame(new_cols, index=out.index)], axis=1)
    return feat_df.copy()