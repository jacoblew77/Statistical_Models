import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from features import build_nwp_features
from train_model import apply_bundle_predict

HISTORY_CYCLE_HOURS = (6, 12, 24, 48)
REPLAY_STEP_HOURS = 6
REPLAY_HORIZON_HOURS = {"hrrr": 48, "gfs": 120}


def _score_live_model(
    live_nwp_df: pd.DataFrame,
    stations: list[dict],
    bundle: dict,
    recent_obs_df: pd.DataFrame,
) -> dict[str, list[dict]]:
    feat_df = build_nwp_features(live_nwp_df, stations, obs_subhourly_df=recent_obs_df, is_live=True)
    q50, q10, q90 = apply_bundle_predict(bundle, feat_df)

    feat_df["mos_gust_mph"] = q50
    feat_df["pred_q10_mph"] = q10
    feat_df["pred_q90_mph"] = q90
    feat_df["raw_nwp_gust_mph"] = feat_df["nwp_gust_10m"].round(2)

    out_by_sid: dict[str, list[dict]] = {}
    for st in stations:
        sid = st["id"]
        sub = feat_df[(feat_df["station_id"] == sid) & (feat_df["forecast_lead_hours"] >= -12.0)].sort_values("hour_utc")
        out_by_sid[sid] = [
            {
                "hour_utc": pd.Timestamp(r.hour_utc).isoformat(),
                "mos_gust_mph": float(r.mos_gust_mph),
                "pred_q10_mph": float(r.pred_q10_mph),
                "pred_q90_mph": float(r.pred_q90_mph),
                "raw_nwp_gust_mph": float(r.raw_nwp_gust_mph),
            }
            for r in sub.itertuples(index=False)
        ]
    return out_by_sid


def _combine_nwp_for_history(
    hist_nwp_df: pd.DataFrame,
    live_nwp_df: pd.DataFrame | None,
    warm_start: pd.Timestamp,
    include_future: bool = False,
) -> pd.DataFrame:
    parts = [hist_nwp_df]
    if live_nwp_df is not None and not live_nwp_df.empty:
        recent_nwp = live_nwp_df.drop(columns=["forecast_lead_hours"], errors="ignore")
        if not include_future:
            now_hr = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
            recent_nwp = recent_nwp[recent_nwp["hour_utc"] <= now_hr]
        if not recent_nwp.empty:
            parts.append(recent_nwp)

    combined = (
        pd.concat(parts, ignore_index=True)
        .dropna(subset=["hour_utc"])
        .drop_duplicates(subset=["station_id", "hour_utc"], keep="last")
        .sort_values(["station_id", "hour_utc"])
    )
    return combined[combined["hour_utc"] >= warm_start].copy()


def _score_history_model(
    hist_nwp_df: pd.DataFrame,
    live_nwp_df: pd.DataFrame | None,
    stations: list[dict],
    bundle: dict,
    hist_obs_df: pd.DataFrame,
    cutoff_utc: pd.Timestamp,
) -> dict[str, dict[str, list[list]]]:
    """Score the past 30 days across 6h, 12h, 24h, and 48h stitched cycles."""
    combined = _combine_nwp_for_history(hist_nwp_df, live_nwp_df, cutoff_utc - pd.Timedelta(days=3), include_future=False)
    if combined.empty:
        return {}

    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    out_by_sid: dict[str, dict[str, list[list]]] = {st["id"]: {} for st in stations}

    for ch in HISTORY_CYCLE_HOURS:
        feat_df = build_nwp_features(
            combined,
            stations,
            obs_subhourly_df=hist_obs_df,
            is_live=False,
            cycle_hours=ch,
        )
        q50, q10, q90 = apply_bundle_predict(bundle, feat_df)
        feat_df["mos"] = q50
        feat_df["q10"] = q10
        feat_df["q90"] = q90
        feat_df["raw"] = feat_df["nwp_gust_10m"].round(2)

        win_df = feat_df[(feat_df["hour_utc"] >= cutoff_utc) & (feat_df["hour_utc"] <= now_utc)]
        for st in stations:
            sid = st["id"]
            sub = win_df[win_df["station_id"] == sid].sort_values("hour_utc")
            out_by_sid[sid][str(ch)] = [
                [
                    int(pd.Timestamp(r.hour_utc).timestamp() * 1000),
                    round(float(r.mos), 1),
                    round(float(r.q10), 1),
                    round(float(r.q90), 1),
                    round(float(r.raw), 1),
                ]
                for r in sub.itertuples(index=False)
            ]

    return out_by_sid


def _score_replay_runs(
    hist_nwp_df: pd.DataFrame,
    live_nwp_df: pd.DataFrame | None,
    stations: list[dict],
    bundle: dict,
    hist_obs_df: pd.DataFrame,
    cutoff_utc: pd.Timestamp,
    model_key: str,
) -> dict[str, dict[str, list[list]]]:
    """Score genuine v6.1 forecasts for every 6-hourly init over the past 30 days (48h HRRR / 120h GFS)."""
    horizon_h = int(REPLAY_HORIZON_HOURS.get(model_key, 48))
    combined = _combine_nwp_for_history(hist_nwp_df, live_nwp_df, cutoff_utc - pd.Timedelta(days=3), include_future=True)
    if combined.empty:
        return {}

    # Build all 83 base features once
    base_feat = build_nwp_features(combined, stations, obs_subhourly_df=hist_obs_df, is_live=False)

    # Precompute strictly lagged pre-init 3-hour rolling median & p90 residuals for every station-hour
    hr_stats = (
        hist_obs_df.groupby(["station_id", "hour_utc"], as_index=False)["obs_gust_mph"]
        .agg(_hr_med="median", _hr_p90=lambda s: float(np.quantile(s, 0.90)))
    )
    err_df = pd.merge(
        base_feat[["station_id", "hour_utc", "nwp_gust_10m"]],
        hr_stats,
        on=["station_id", "hour_utc"],
        how="left",
    )
    err_df["_med_err"] = err_df["_hr_med"] - err_df["nwp_gust_10m"]
    err_df["_p90_err"] = err_df["_hr_p90"] - err_df["nwp_gust_10m"]
    base_feat["_init_med_err"] = (
        err_df.groupby("station_id")["_med_err"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .fillna(0.0)
        .clip(-15.0, 40.0)
        .to_numpy(dtype=float)
    )
    base_feat["_init_p90_err"] = (
        err_df.groupby("station_id")["_p90_err"]
        .transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean())
        .fillna(0.0)
        .clip(-10.0, 45.0)
        .to_numpy(dtype=float)
    )

    now_hr = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
    first_init = cutoff_utc.ceil(f"{REPLAY_STEP_HOURS}h")
    last_init = (now_hr - pd.Timedelta(hours=REPLAY_STEP_HOURS)).floor(f"{REPLAY_STEP_HOURS}h")
    if first_init > last_init:
        return {}
    init_times = pd.date_range(first_init, last_init, freq=f"{REPLAY_STEP_HOURS}h", tz="UTC")

    slices = []
    for st in stations:
        sid = st["id"]
        st_df = base_feat[base_feat["station_id"] == sid].sort_values("hour_utc").reset_index(drop=True)
        if st_df.empty:
            continue
        t_ns = st_df["hour_utc"].astype("int64").to_numpy()
        for init_t in init_times:
            start_ns = int(init_t.value)
            end_ns = int((init_t + pd.Timedelta(hours=horizon_h)).value)
            lo = int(np.searchsorted(t_ns, start_ns, side="left"))
            hi = int(np.searchsorted(t_ns, end_ns, side="right"))
            if hi - lo < 6:
                continue

            sub = st_df.iloc[lo:hi].copy()
            lead_h = ((sub["hour_utc"] - init_t).dt.total_seconds() / 3600.0).to_numpy(dtype=float)
            decay = np.exp(-np.maximum(0.0, lead_h) / 12.0)

            init_med = float(sub["_init_med_err"].iloc[0])
            init_p90 = float(sub["_init_p90_err"].iloc[0])

            sub["forecast_lead_hours"] = lead_h
            sub["decayed_obs_residual_mph"] = init_med * decay
            sub["decayed_obs_p90_residual_mph"] = init_p90 * decay
            sub["_init_ms"] = int(init_t.timestamp() * 1000)
            sub["_lead_int"] = np.rint(lead_h).astype(int)
            slices.append(sub)

    if not slices:
        return {}

    stacked = pd.concat(slices, ignore_index=True)
    q50, q10, q90 = apply_bundle_predict(bundle, stacked)
    stacked["mos"] = np.round(q50, 1)
    stacked["q10"] = np.round(q10, 1)
    stacked["q90"] = np.round(q90, 1)
    stacked["raw"] = np.round(stacked["nwp_gust_10m"].to_numpy(dtype=float), 1)

    out_by_sid: dict[str, dict[str, list[list]]] = {st["id"]: {} for st in stations}
    for (sid, init_ms), grp in stacked.groupby(["station_id", "_init_ms"], sort=False):
        out_by_sid[str(sid)][str(int(init_ms))] = [
            [int(r._lead_int), float(r.mos), float(r.q10), float(r.q90), float(r.raw)]
            for r in grp.itertuples(index=False)
        ]

    print(
        f"[REPLAY] Scored {len(stacked)} {model_key.upper()} replay rows across {len(init_times)} inits (horizon={horizon_h}h).",
        flush=True,
    )
    return out_by_sid


def export_dashboard_json(
    stations: list[dict],
    live_forecasts: dict[str, pd.DataFrame],
    recent_obs_df: pd.DataFrame,
    run_metadata: dict[str, dict] | None = None,
    hist_obs_df: pd.DataFrame | None = None,
    hist_nwp_by_model: dict[str, pd.DataFrame] | None = None,
    history_days: int = 30,
    model_dir: str = "models",
    out_dir: str = "docs/data",
) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for old in out_root.glob("*.json"):
        old.unlink()

    now_utc = datetime.now(timezone.utc)
    updated_iso = now_utc.isoformat()
    run_meta = run_metadata or {}
    cutoff_utc = pd.Timestamp(now_utc - timedelta(days=int(history_days)))

    scored_live: dict[str, dict[str, list[dict]]] = {}
    scored_hist: dict[str, dict[str, dict[str, list[list]]]] = {}
    scored_replay: dict[str, dict[str, dict[str, list[list]]]] = {}

    obs_parts = []
    if hist_obs_df is not None and not hist_obs_df.empty:
        obs_parts.append(hist_obs_df)
    if recent_obs_df is not None and not recent_obs_df.empty:
        obs_parts.append(recent_obs_df)
    full_hist_obs = pd.DataFrame()
    if obs_parts:
        full_hist_obs = (
            pd.concat(obs_parts, ignore_index=True)
            .dropna(subset=["obs_time_utc"])
            .drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last")
            .sort_values(["station_id", "obs_time_utc"])
        )
        full_hist_obs = full_hist_obs[full_hist_obs["obs_time_utc"] >= (cutoff_utc - pd.Timedelta(days=3))]

    for m_key in ("gfs", "hrrr"):
        m_path = Path(model_dir) / f"gust_mos_{m_key}.joblib"
        fc_df = live_forecasts.get(m_key)
        if m_path.exists():
            bundle = joblib.load(m_path)
            if fc_df is not None and not fc_df.empty:
                scored_live[m_key] = _score_live_model(fc_df, stations, bundle, recent_obs_df)
            else:
                scored_live[m_key] = {}

            h_nwp = (hist_nwp_by_model or {}).get(m_key)
            if h_nwp is not None and not h_nwp.empty and not full_hist_obs.empty:
                scored_hist[m_key] = _score_history_model(h_nwp, fc_df, stations, bundle, full_hist_obs, cutoff_utc)
                scored_replay[m_key] = _score_replay_runs(h_nwp, fc_df, stations, bundle, full_hist_obs, cutoff_utc, m_key)
            else:
                scored_hist[m_key] = {}
                scored_replay[m_key] = {}
        else:
            scored_live[m_key] = {}
            scored_hist[m_key] = {}
            scored_replay[m_key] = {}

    default_key = "hrrr" if scored_live.get("hrrr") else "gfs"
    index_items = []

    for st in stations:
        sid = st["id"]
        sub_pts = []
        if recent_obs_df is not None and not recent_obs_df.empty:
            st_obs = recent_obs_df[recent_obs_df["station_id"] == sid].sort_values("obs_time_utc")
            sub_pts = [
                {
                    "timestamp_utc": pd.Timestamp(r.obs_time_utc).isoformat(),
                    "obs_gust_mph": float(r.obs_gust_mph),
                    "wind_speed_mph": float(r.obs_speed_mph) if pd.notna(r.obs_speed_mph) else None,
                }
                for r in st_obs.itertuples(index=False)
            ]

        gfs_fc = scored_live["gfs"].get(sid, [])
        hrrr_fc = scored_live["hrrr"].get(sid, [])
        active_fc = hrrr_fc if (default_key == "hrrr" and hrrr_fc) else gfs_fc

        latest_obs = sub_pts[-1]["obs_gust_mph"] if sub_pts else None
        peak_fc = max((x["mos_gust_mph"] for x in active_fc), default=None)

        payload = {
            "station_id": sid,
            "name": st["name"],
            "lat": st["lat"],
            "lon": st["lon"],
            "elevation_m": st["elevation_m"],
            "network_group": st["network_group"],
            "station_role": st["station_role"],
            "default_model_key": default_key,
            "model_updated_utc": updated_iso,
            "model_runs": run_meta,
            "subhourly_obs": sub_pts,
            "forecast": active_fc,
            "models": {"gfs": gfs_fc, "hrrr": hrrr_fc},
        }
        (out_root / f"{sid}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        hist_obs_pts = []
        if not full_hist_obs.empty:
            st_h_obs = full_hist_obs[
                (full_hist_obs["station_id"] == sid) & (full_hist_obs["obs_time_utc"] >= cutoff_utc)
            ].sort_values("obs_time_utc")
            hist_obs_pts = [
                [int(pd.Timestamp(r.obs_time_utc).timestamp() * 1000), round(float(r.obs_gust_mph), 1)]
                for r in st_h_obs.itertuples(index=False)
            ]

        hist_payload = {
            "station_id": sid,
            "history_days": int(history_days),
            "cycle_hours": list(HISTORY_CYCLE_HOURS),
            "generated_utc": updated_iso,
            "obs": hist_obs_pts,
            "models": {
                "gfs": scored_hist["gfs"].get(sid, {}),
                "hrrr": scored_hist["hrrr"].get(sid, {}),
            },
        }
        (out_root / f"{sid}_history.json").write_text(json.dumps(hist_payload, separators=(",", ":")), encoding="utf-8")

        replay_payload = {
            "station_id": sid,
            "history_days": int(history_days),
            "cycle_step_hours": REPLAY_STEP_HOURS,
            "generated_utc": updated_iso,
            "models": {
                "hrrr": {
                    "horizon_hours": REPLAY_HORIZON_HOURS["hrrr"],
                    "inits": scored_replay["hrrr"].get(sid, {}),
                },
                "gfs": {
                    "horizon_hours": REPLAY_HORIZON_HOURS["gfs"],
                    "inits": scored_replay["gfs"].get(sid, {}),
                },
            },
        }
        (out_root / f"{sid}_replay.json").write_text(json.dumps(replay_payload, separators=(",", ":")), encoding="utf-8")

        index_items.append(
            {
                "station_id": sid,
                "name": st["name"],
                "elevation_m": st["elevation_m"],
                "network_group": st["network_group"],
                "station_role": st["station_role"],
                "latest_obs_gust_mph": latest_obs,
                "peak_forecast_gust_mph": peak_fc,
                "model_updated_utc": updated_iso,
            }
        )

    index_payload = {
        "model_updated_utc": updated_iso,
        "default_model_key": default_key,
        "model_runs": run_meta,
        "stations": index_items,
    }
    (out_root / "stations_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print(f"[EXPORT] Wrote {len(stations)} live, history, and 30-day replay station files to {out_root}", flush=True)
