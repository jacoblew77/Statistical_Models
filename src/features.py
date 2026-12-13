import numpy as np
import pandas as pd

NETWORK_GROUPS = ("ASOS_AWOS", "RWIS", "MOUNTAIN_MESONET", "OTHER")

FEATURE_COLS = [
    # Surface NWP wind & kinematics
    "nwp_speed_10m",
    "nwp_gust_10m",
    "nwp_gust_prev_1h",
    "nwp_gust_next_1h",
    "nwp_gust_ramp_1h",
    "nwp_gust_roll3_max",
    "nwp_gust_roll3_std",
    "nwp_gust_win7_max",
    "gust_factor_nwp",
    "wind_shear_80_10",
    "ratio_80_10",
    "dir_sin",
    "dir_cos",
    "dir_shift_1h_abs",
    "ne_flow_alignment",
    "ne_lee_mask",
    "ne_lee_gust_potential",
    "ne_lee_ridge_interaction",
    "canyon_channel_cos",
    # Surface thermo & pressure
    "nwp_temp_2m",
    "temp_tendency_1h",
    "temp_tendency_3h",
    "inversion_strength_proxy_f",
    "nwp_mslp",
    "mslp_tendency_1h",
    "mslp_tendency_3h",
    "mslp_tendency_6h",
    # Upper-air winds, shear, & ridge-crest flow (850 / 700 / 600 / 500 hPa)
    "nwp_wspd_850",
    "nwp_wspd_700",
    "nwp_wspd_600",
    "nwp_wspd_500",
    "nwp_wspd_700_win7_max",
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
    # Upper-air thermal stability, lapse rates, height falls, PBL height, & convection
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
    # Live / lagged obs residuals & metadata
    "decayed_obs_residual_mph",
    "decayed_obs_p90_residual_mph",
    "forecast_lead_hours",
    "elev_m",
    "lat",
    "lon",
    "is_high_ridge",
    "elev_diff_from_flg_m",
    "hour_sin",
    "hour_cos",
    "month_sin",
    "month_cos",
    "nocturnal_flag",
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


def build_nwp_features(
    nwp_df: pd.DataFrame,
    stations: list[dict],
    obs_subhourly_df: pd.DataFrame | None = None,
    is_live: bool = False,
    cycle_hours: int | None = None,
) -> pd.DataFrame:
    """Build surface + upper-air NWP, mountain-wave, phase-window, and live/lagged residual features."""
    meta = {s["id"]: s for s in stations}
    sorted_sids = sorted(meta.keys())
    sid_to_code = {sid: i for i, sid in enumerate(sorted_sids)}
    grp_to_code = {g: i for i, g in enumerate(NETWORK_GROUPS)}

    out = nwp_df.sort_values(["station_id", "hour_utc"]).copy()
    out["hour_utc"] = pd.to_datetime(out["hour_utc"], utc=True, errors="coerce")

    out["elev_m"] = out["station_id"].map(lambda s: float(meta.get(s, {}).get("elevation_m", 1500.0)))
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

    spd10 = _num_col(out, "nwp_speed_10m", 0.0)
    gust10 = _num_col(out, "nwp_gust_10m", spd10)
    spd80 = _num_col(out, "nwp_speed_80m", spd10)
    t2m = _num_col(out, "nwp_temp_2m", 50.0)
    mslp = _num_col(out, "nwp_mslp", 1013.0)
    dir_deg = _num_col(out, "nwp_dir_10m", 0.0).to_numpy(dtype=float)

    out["nwp_speed_10m"] = spd10
    out["nwp_gust_10m"] = gust10
    out["nwp_temp_2m"] = t2m
    out["nwp_mslp"] = mslp

    grp_g = out.groupby("station_id")["nwp_gust_10m"]
    out["nwp_gust_prev_1h"] = grp_g.shift(1).fillna(gust10)
    out["nwp_gust_next_1h"] = grp_g.shift(-1).fillna(gust10)
    out["nwp_gust_ramp_1h"] = gust10 - out["nwp_gust_prev_1h"]
    out["nwp_gust_roll3_max"] = grp_g.transform(lambda s: s.rolling(3, min_periods=1).max()).fillna(gust10)
    out["nwp_gust_roll3_std"] = grp_g.transform(lambda s: s.rolling(3, min_periods=1).std()).fillna(0.0)
    out["nwp_gust_win7_max"] = grp_g.transform(lambda s: s.rolling(7, center=True, min_periods=1).max()).fillna(gust10)

    out["gust_factor_nwp"] = gust10 / (spd10 + 1.0)
    out["wind_shear_80_10"] = spd80 - spd10
    out["ratio_80_10"] = spd80 / np.maximum(spd10, 0.5)

    rad = np.deg2rad(dir_deg)
    out["dir_sin"] = np.sin(rad)
    out["dir_cos"] = np.cos(rad)
    prev_dir = out.groupby("station_id")["nwp_dir_10m"].shift(1).fillna(out["nwp_dir_10m"]).to_numpy(dtype=float)
    out["dir_shift_1h_abs"] = np.abs(_circ_diff_deg(dir_deg, prev_dir))

    ne_rad = np.deg2rad(_circ_diff_deg(dir_deg, 45.0))
    out["ne_flow_alignment"] = np.cos(ne_rad)
    out["ne_lee_mask"] = np.clip(out["ne_flow_alignment"], 0.0, 1.0)
    out["ne_lee_gust_potential"] = out["ne_lee_mask"] * gust10
    out["ne_lee_ridge_interaction"] = out["ne_lee_mask"] * out["is_high_ridge"] * spd10
    out["canyon_channel_cos"] = np.cos(np.deg2rad(_circ_diff_deg(dir_deg, 315.0)))

    hr = out["hour_utc"].dt.hour.to_numpy(dtype=float)
    mo = out["hour_utc"].dt.month.to_numpy(dtype=float)
    out["hour_sin"] = np.sin(2.0 * np.pi * hr / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * hr / 24.0)
    out["month_sin"] = np.sin(2.0 * np.pi * mo / 12.0)
    out["month_cos"] = np.cos(2.0 * np.pi * mo / 12.0)
    out["nocturnal_flag"] = ((hr >= 2) & (hr <= 13)).astype(float)

    grp_t = out.groupby("station_id")["nwp_temp_2m"]
    out["temp_tendency_1h"] = t2m - grp_t.shift(1).fillna(t2m)
    out["temp_tendency_3h"] = t2m - grp_t.shift(3).fillna(t2m)
    roll12_t = grp_t.transform(lambda s: s.rolling(12, min_periods=1).max()).fillna(t2m)
    out["inversion_strength_proxy_f"] = (
        np.maximum(0.0, roll12_t - t2m) * (0.5 + 0.5 * out["nocturnal_flag"])
        + np.maximum(0.0, -out["temp_tendency_3h"]) * 0.4
    )

    grp_p = out.groupby("station_id")["nwp_mslp"]
    out["mslp_tendency_1h"] = mslp - grp_p.shift(1).fillna(mslp)
    out["mslp_tendency_3h"] = mslp - grp_p.shift(3).fillna(mslp)
    out["mslp_tendency_6h"] = mslp - grp_p.shift(6).fillna(mslp)

    # --- Upper-air kinematics, momentum envelope, & ridge-crest flow ---
    w850 = _num_col(out, "nwp_wspd_850", spd80)
    w700 = _num_col(out, "nwp_wspd_700", spd80)
    w600 = _num_col(out, "nwp_wspd_600", w700)
    w500 = _num_col(out, "nwp_wspd_500", w600)
    d700 = _num_col(out, "nwp_wdir_700", pd.Series(dir_deg, index=out.index)).to_numpy(dtype=float)
    d600 = _num_col(out, "nwp_wdir_600", pd.Series(d700, index=out.index)).to_numpy(dtype=float)

    out["nwp_wspd_850"] = w850
    out["nwp_wspd_700"] = w700
    out["nwp_wspd_600"] = w600
    out["nwp_wspd_500"] = w500

    out["nwp_wspd_700_win7_max"] = (
        out.groupby("station_id")["nwp_wspd_700"]
        .transform(lambda s: s.rolling(7, center=True, min_periods=1).max())
        .fillna(w700)
    )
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

    # --- Upper-air thermal stability, mountain-wave breaking proxies, height falls, PBL, & CAPE ---
    t850 = _num_col(out, "nwp_temp_850", t2m)
    t700 = _num_col(out, "nwp_temp_700", t2m - 10.0)
    t600 = _num_col(out, "nwp_temp_600", t700 - 12.0)
    t500 = _num_col(out, "nwp_temp_500", t600 - 15.0)
    gph700 = _num_col(out, "nwp_gph_700", 3100.0)
    gph500 = _num_col(out, "nwp_gph_500", 5750.0)
    pbl_m = _num_col(out, "nwp_pbl_h_m", 600.0)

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

    out["nwp_rh_700"] = _num_col(out, "nwp_rh_700", 50.0)
    out["nwp_gph_700"] = gph700
    out["nwp_gph_500"] = gph500
    out["gph_700_tendency_6h"] = gph700 - out.groupby("station_id")["nwp_gph_700"].shift(6).fillna(gph700)
    out["gph_500_tendency_6h"] = gph500 - out.groupby("station_id")["nwp_gph_500"].shift(6).fillna(gph500)

    out["nwp_pbl_h_m"] = pbl_m
    out["pbl_to_summit_gap_m"] = (out["elev_m"] + pbl_m) - 3522.0
    out["pbl_to_700gph_gap_m"] = (out["elev_m"] + pbl_m) - gph700
    out["pbl_reaches_700_flag"] = (out["pbl_to_700gph_gap_m"] >= -150.0).astype(float)
    out["pbl_x_wspd_700"] = np.clip(pbl_m / 1000.0, 0.0, 4.0) * w700
    out["nwp_cape"] = _num_col(out, "nwp_cape", 0.0)

    epoch_h = ((out["hour_utc"] - pd.Timestamp("1970-01-01", tz="UTC")).dt.total_seconds() // 3600).astype("int64")
    if cycle_hours is not None and not is_live:
        cyc_h = max(1, int(cycle_hours))
        out["forecast_lead_hours"] = ((epoch_h % cyc_h) + 1).astype(float)
    elif "forecast_lead_hours" not in out.columns:
        out["forecast_lead_hours"] = ((out["hour_utc"].dt.hour % 24) + 1.0).astype(float)

    lead_h = pd.to_numeric(out["forecast_lead_hours"], errors="coerce").fillna(12.0)
    out["forecast_lead_hours"] = lead_h

    # Sub-hourly median & p90 residual features
    out["decayed_obs_residual_mph"] = 0.0
    out["decayed_obs_p90_residual_mph"] = 0.0
    if obs_subhourly_df is not None and not obs_subhourly_df.empty:
        hr_stats = (
            obs_subhourly_df.groupby(["station_id", "hour_utc"], as_index=False)["obs_gust_mph"]
            .agg(
                _hr_med_obs="median",
                _hr_p90_obs=lambda s: float(np.quantile(s, 0.90)),
            )
        )
        merged_tmp = pd.merge(
            out[["station_id", "hour_utc", "nwp_gust_10m"]],
            hr_stats,
            on=["station_id", "hour_utc"],
            how="left",
        )
        merged_tmp["_raw_med_err"] = merged_tmp["_hr_med_obs"] - merged_tmp["nwp_gust_10m"]
        merged_tmp["_raw_p90_err"] = merged_tmp["_hr_p90_obs"] - merged_tmp["nwp_gust_10m"]
        decay = np.exp(-np.maximum(0.0, lead_h.to_numpy(dtype=float)) / 12.0)

        if is_live:
            med_map, p90_map = {}, {}
            for sid, grp in merged_tmp.dropna(subset=["_raw_med_err"]).groupby("station_id"):
                tail3 = grp.tail(3)
                med_map[sid] = float(np.clip(tail3["_raw_med_err"].mean(), -15.0, 40.0))
                p90_map[sid] = float(np.clip(tail3["_raw_p90_err"].mean(), -10.0, 45.0))
            out["decayed_obs_residual_mph"] = out["station_id"].map(med_map).fillna(0.0).to_numpy(dtype=float) * decay
            out["decayed_obs_p90_residual_mph"] = out["station_id"].map(p90_map).fillna(0.0).to_numpy(dtype=float) * decay
        else:
            prior_med_s = (
                merged_tmp.groupby("station_id")["_raw_med_err"]
                .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
                .fillna(0.0)
                .clip(-15.0, 40.0)
            )
            prior_p90_s = (
                merged_tmp.groupby("station_id")["_raw_p90_err"]
                .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
                .fillna(0.0)
                .clip(-10.0, 45.0)
            )
            if cycle_hours is not None:
                # Freeze pre-init residual across the entire cycle so later lead hours never peek at newer obs
                cyc_h = max(1, int(cycle_hours))
                merged_tmp["_cycle_id"] = (epoch_h // cyc_h).to_numpy()
                merged_tmp["_pm"] = prior_med_s
                merged_tmp["_pp"] = prior_p90_s
                prior_med = merged_tmp.groupby(["station_id", "_cycle_id"])["_pm"].transform("first").to_numpy(dtype=float)
                prior_p90 = merged_tmp.groupby(["station_id", "_cycle_id"])["_pp"].transform("first").to_numpy(dtype=float)
            else:
                prior_med = prior_med_s.to_numpy(dtype=float)
                prior_p90 = prior_p90_s.to_numpy(dtype=float)

            out["decayed_obs_residual_mph"] = prior_med * decay
            out["decayed_obs_p90_residual_mph"] = prior_p90 * decay

    return out
