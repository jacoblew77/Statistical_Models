import numpy as np
import pandas as pd

NETWORK_GROUPS = ("ASOS_AWOS", "RWIS", "MOUNTAIN_MESONET", "OTHER")

FEATURE_COLS = [
    # Surface NWP wind & trajectory kinematics
    "nwp_speed_10m",
    "nwp_gust_10m",
    "nwp_speed_80m",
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
    # Surface thermodynamics, moisture, radiation, & pressure tendencies
    "nwp_temp_2m",
    "dewpoint_depression_2m",
    "nwp_swrad",
    "temp_tendency_3h",
    "cooling_3h_proxy_f",
    "nwp_mslp",
    "mslp_tendency_3h",
    "mslp_tendency_6h",
    # Upper-air winds, momentum envelope, & ridge-crest flow (850 / 700 / 600 / 500 hPa)
    "nwp_wspd_850",
    "nwp_wspd_700",
    "nwp_wspd_600",
    "nwp_wspd_500",
    "nwp_wspd_700_win6_max",
    "max_wind_envelope_mph",
    "wind_anchor_mph",
    "wind_gate_signal_mph",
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
    # Mountain-wave / downslope stability-flow interactions
    "crest_stability_600_700_f",
    "wave_break_ne_700_idx",
    "wave_break_600_idx",
    # Upper-air thermal stability, height falls, PBL mixing, & CAPE
    "nwp_temp_850",
    "nwp_temp_700",
    "nwp_temp_600",
    "nwp_temp_500",
    "lapse_850_700_f",
    "lapse_700_600_f",
    "lapse_700_500_f",
    "stab_sfc_700_f",
    "nwp_rh_700",
    "nwp_gph_700",
    "nwp_gph_500",
    "gph_700_tendency_6h",
    "gph_500_tendency_6h",
    "nwp_pbl_h_m",
    "pbl_to_summit_gap_m",
    "pbl_to_700gph_gap_m",
    "pbl_reaches_700_flag",
    "pbl_x_wspd_700",
    "nwp_cape",
    # Frozen pre-init obs residuals, true lead time, & station metadata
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


def _circ_diff_deg(a: np.ndarray, b: float | np.ndarray) -> np.ndarray:
    return ((a - b + 180.0) % 360.0) - 180.0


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

    # Reindex each station onto a continuous hourly timeline so shift(1).rolling(3) is strictly [t-3h, t)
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

    # Pair pre-init 3h obs against each run's earliest (f00) NWP gust
    f0_nwp = (
        out.sort_values(["station_id", "init_time_utc", "lead_hours"])
        .groupby(["station_id", "init_time_utc"], as_index=False)
        .first()[["station_id", "init_time_utc", "nwp_gust_10m"]]
        .rename(columns={"nwp_gust_10m": "_f0_nwp_gust"})
    )
    init_err = pd.merge(f0_nwp, prior_lookup, on=["station_id", "init_time_utc"], how="left")
    init_err["_init_med_res"] = (init_err["_pre3_obs_med"] - init_err["_f0_nwp_gust"]).fillna(0.0).clip(-15.0, 40.0)
    init_err["_init_p90_res"] = (init_err["_pre3_obs_p90"] - init_err["_f0_nwp_gust"]).fillna(0.0).clip(-10.0, 45.0)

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
    # freshest 3h anemometer window while leaving past overlap hours (`valid_time_utc <= latest_obs_time`)
    # strictly on pre-init residuals so there is zero retrospective lookahead on the live chart.
    if is_live:
        for sid, s_obs in obs_clean.groupby("station_id"):
            latest_t = s_obs["obs_time_utc"].max()
            tail_obs = s_obs[s_obs["obs_time_utc"] >= (latest_t - pd.Timedelta(hours=3))]["obs_gust_mph"]
            if tail_obs.empty:
                continue

            st_mask = (out["station_id"] == sid).to_numpy()
            st_rows = out.loc[st_mask]
            idx_near = int((st_rows["valid_time_utc"] - latest_t).abs().idxmin())
            ref_nwp = float(out.loc[idx_near, "nwp_gust_10m"])

            live_med_res = float(np.clip(float(tail_obs.median()) - ref_nwp, -15.0, 40.0))
            live_p90_res = float(np.clip(float(np.quantile(tail_obs, 0.90)) - ref_nwp, -10.0, 45.0))

            fut_mask = st_mask & (out["valid_time_utc"] > latest_t).to_numpy()
            if np.any(fut_mask):
                hrs_ahead = (
                    (out.loc[fut_mask, "valid_time_utc"] - latest_t).dt.total_seconds().to_numpy(dtype=float) / 3600.0
                )
                fut_decay = np.exp(-np.maximum(0.0, hrs_ahead) / 12.0)
                dec_med[fut_mask] = live_med_res * fut_decay
                dec_p90[fut_mask] = live_p90_res * fut_decay

    return dec_med, dec_p90


def build_features(
    nwp_df: pd.DataFrame,
    stations: list[dict],
    obs_df: pd.DataFrame | None = None,
    is_live: bool = False,
) -> pd.DataFrame:
    """
    Build all 86 true-(init_time, lead_time) surface, upper-air, mountain-wave, and frozen pre-init
    observation residual features with graceful fallbacks if any virtual pressure-level field is absent.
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

    # Core surface & 80m variables
    spd10 = _num_col(out, "nwp_speed_10m", 0.0)
    gust_col = "nwp_gust_surface" if "nwp_gust_surface" in out.columns else "nwp_gust_10m"
    gust10 = np.maximum(_num_col(out, gust_col, spd10), spd10)
    spd80 = _num_col(out, "nwp_speed_80m", spd10 * 1.15)
    t2m = _num_col(out, "nwp_temp_2m", 45.0)
    td2m = _num_col(out, "nwp_dewpoint_2m", t2m - 12.0)
    mslp = _num_col(out, "nwp_mslp", 1013.25)
    swrad = _num_col(out, "nwp_swrad", 0.0)
    dir_deg = _num_col(out, "nwp_dir_10m", 240.0).to_numpy(dtype=float)

    out["nwp_speed_10m"] = spd10
    out["nwp_gust_10m"] = gust10
    out["nwp_speed_80m"] = spd80
    out["nwp_temp_2m"] = t2m
    out["dewpoint_depression_2m"] = np.clip(t2m - td2m, 0.0, 80.0)
    out["nwp_swrad"] = swrad
    out["nwp_mslp"] = mslp

    # Upper-air fields with graceful physical fallbacks if virtual group is omitted/partial
    w850 = _num_col(out, "nwp_wspd_850", spd80 * 1.05)
    w700 = _num_col(out, "nwp_wspd_700", spd80 * 1.15)
    w600 = _num_col(out, "nwp_wspd_600", w700 * 1.10)
    w500 = _num_col(out, "nwp_wspd_500", w600 * 1.12)
    d700 = _num_col(out, "nwp_wdir_700", pd.Series(dir_deg, index=out.index)).to_numpy(dtype=float)
    d600 = _num_col(out, "nwp_wdir_600", pd.Series(d700, index=out.index)).to_numpy(dtype=float)

    t850 = _num_col(out, "nwp_temp_850", t2m + 4.0)
    t700 = _num_col(out, "nwp_temp_700", t2m - 11.0)
    t600 = _num_col(out, "nwp_temp_600", t700 - 12.0)
    t500 = _num_col(out, "nwp_temp_500", t600 - 15.0)
    gph700 = _num_col(out, "nwp_gph_700", 3080.0)
    gph500 = _num_col(out, "nwp_gph_500", 5720.0)
    rh700 = _num_col(out, "nwp_rh_700", np.clip(80.0 - 1.5 * out["dewpoint_depression_2m"], 5.0, 100.0))

    # PBL fallback uses solar radiation + dewpoint depression + wind mixing proxy when absent
    pbl_fallback = np.clip(250.0 + 1.8 * swrad + 18.0 * out["dewpoint_depression_2m"] + 25.0 * spd10, 150.0, 3800.0)
    pbl_m = _num_col(out, "nwp_pbl_h_m", pbl_fallback)
    cape = _num_col(out, "nwp_cape", 0.0)

    out["nwp_wspd_850"] = w850
    out["nwp_wspd_700"] = w700
    out["nwp_wspd_600"] = w600
    out["nwp_wspd_500"] = w500
    out["nwp_temp_850"] = t850
    out["nwp_temp_700"] = t700
    out["nwp_temp_600"] = t600
    out["nwp_temp_500"] = t500
    out["nwp_gph_700"] = gph700
    out["nwp_gph_500"] = gph500
    out["nwp_rh_700"] = rh700
    out["nwp_pbl_h_m"] = pbl_m
    out["nwp_cape"] = cape

    # Step-normalized 1-step ramp rates within each (station_id, init_time_utc) trajectory
    traj_grp = out.groupby(["station_id", "init_time_utc"], sort=False)
    dt_prev = (out["lead_hours"] - traj_grp["lead_hours"].shift(1)).fillna(1.0).clip(lower=1.0)
    prev_gust_step = traj_grp["nwp_gust_10m"].shift(1).fillna(gust10)
    out["nwp_gust_ramp_rate"] = (gust10 - prev_gust_step) / dt_prev

    prev_dir_step = traj_grp["nwp_dir_10m"].shift(1).fillna(out["nwp_dir_10m"]).to_numpy(dtype=float)
    out["dir_shift_rate_abs"] = np.abs(_circ_diff_deg(dir_deg, prev_dir_step)) / dt_prev.to_numpy(dtype=float)

    # Exact -3h, +3h, and -6h trajectory lookups (identical across 1h and 3h lead strides)
    off_m3 = _lookup_lead_offset(out, ["nwp_gust_10m", "nwp_temp_2m", "nwp_mslp", "nwp_wspd_700"], offset_hours=-3)
    off_p3 = _lookup_lead_offset(out, ["nwp_gust_10m", "nwp_wspd_700"], offset_hours=3)
    off_m6 = _lookup_lead_offset(out, ["nwp_mslp", "nwp_gph_700", "nwp_gph_500"], offset_hours=-6)

    g_m3 = off_m3["nwp_gust_10m_off-3"].fillna(gust10)
    g_p3 = off_p3["nwp_gust_10m_off+3"].fillna(gust10)
    out["nwp_gust_prev_3h"] = g_m3
    out["nwp_gust_next_3h"] = g_p3
    out["nwp_gust_delta_3h"] = gust10 - g_m3
    out["nwp_gust_win6_max"] = np.maximum(np.maximum(g_m3, gust10), g_p3)
    out["nwp_gust_win6_spread"] = out["nwp_gust_win6_max"] - np.minimum(np.minimum(g_m3, gust10), g_p3)

    w700_m3 = off_m3["nwp_wspd_700_off-3"].fillna(w700)
    w700_p3 = off_p3["nwp_wspd_700_off+3"].fillna(w700)
    out["nwp_wspd_700_win6_max"] = np.maximum(np.maximum(w700_m3, w700), w700_p3)

    out["temp_tendency_3h"] = t2m - off_m3["nwp_temp_2m_off-3"].fillna(t2m)
    out["mslp_tendency_3h"] = mslp - off_m3["nwp_mslp_off-3"].fillna(mslp)
    out["mslp_tendency_6h"] = mslp - off_m6["nwp_mslp_off-6"].fillna(mslp)
    out["gph_700_tendency_6h"] = gph700 - off_m6["nwp_gph_700_off-6"].fillna(gph700)
    out["gph_500_tendency_6h"] = gph500 - off_m6["nwp_gph_500_off-6"].fillna(gph500)

    # Surface shear, direction, & San Francisco Peaks NE lee-side terrain interactions
    out["gust_factor_nwp"] = gust10 / (spd10 + 1.0)
    out["wind_shear_80_10"] = spd80 - spd10
    out["ratio_80_10"] = spd80 / np.maximum(spd10, 0.5)

    rad10 = np.deg2rad(dir_deg)
    out["dir_sin"] = np.sin(rad10)
    out["dir_cos"] = np.cos(rad10)

    ne_rad = np.deg2rad(_circ_diff_deg(dir_deg, 45.0))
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

    # Upper-air momentum envelope, leak-free anchor, & mountain-wave breaking proxies
    out["max_wind_envelope_mph"] = np.maximum(np.maximum(gust10, w850), w700)
    out["wind_anchor_mph"] = np.where(
        out["is_high_ridge"] > 0.5,
        np.maximum(gust10, 0.65 * w700),
        gust10,
    )
    out["wind_gate_signal_mph"] = np.maximum(gust10, 0.70 * w700)

    out["wdir_700_sin"] = np.sin(np.deg2rad(d700))
    out["wdir_700_cos"] = np.cos(np.deg2rad(d700))
    out["wdir_600_sin"] = np.sin(np.deg2rad(d600))
    out["wdir_600_cos"] = np.cos(np.deg2rad(d600))

    ne_cos_700 = np.cos(np.deg2rad(_circ_diff_deg(d700, 45.0)))
    ne_cos_600 = np.cos(np.deg2rad(_circ_diff_deg(d600, 45.0)))
    out["ne_flow_700_mph"] = ne_cos_700 * w700
    out["ne_flow_600_mph"] = ne_cos_600 * w600
    out["cross_barrier_700_abs"] = np.abs(ne_cos_700) * w700

    out["shear_700_10_mph"] = w700 - spd10
    out["shear_600_10_mph"] = w600 - spd10
    out["shear_500_700_mph"] = w500 - w700
    out["veer_700_10_deg"] = _circ_diff_deg(d700, dir_deg)

    out["lapse_850_700_f"] = t850 - t700
    out["lapse_700_600_f"] = t700 - t600
    out["lapse_700_500_f"] = t700 - t500
    out["stab_sfc_700_f"] = t2m - t700

    out["crest_stability_600_700_f"] = (t600 - t700) + 12.0
    pos_crest_stab = np.clip(out["crest_stability_600_700_f"], 0.0, 25.0)
    out["wave_break_ne_700_idx"] = pos_crest_stab * np.maximum(0.0, out["ne_flow_700_mph"]) / 10.0
    out["wave_break_600_idx"] = pos_crest_stab * np.abs(out["ne_flow_600_mph"]) / 10.0

    out["pbl_to_summit_gap_m"] = (out["elev_m"] + pbl_m) - 3522.0
    out["pbl_to_700gph_gap_m"] = (out["elev_m"] + pbl_m) - gph700
    out["pbl_reaches_700_flag"] = (out["pbl_to_700gph_gap_m"] >= -150.0).astype(float)
    out["pbl_x_wspd_700"] = np.clip(pbl_m / 1000.0, 0.0, 4.0) * w700

    dec_med, dec_p90 = _compute_frozen_obs_residuals(out, obs_df=obs_df, is_live=is_live)
    out["decayed_obs_residual_mph"] = dec_med
    out["decayed_obs_p90_residual_mph"] = dec_p90

    return out.drop(columns=["_lead_int"], errors="ignore")