import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
import joblib
import pandas as pd

from features import build_nwp_features
from train_model import apply_bundle_predict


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


def _score_history_model(
    hist_nwp_df: pd.DataFrame,
    live_nwp_df: pd.DataFrame | None,
    stations: list[dict],
    bundle: dict,
    hist_obs_df: pd.DataFrame,
    cutoff_utc: pd.Timestamp,
) -> dict[str, list[list]]:
    """Score the past 30 days of 6-hourly stitched NWP + recent past_days=1 overlap into compact arrays."""
    parts = [hist_nwp_df]
    if live_nwp_df is not None and not live_nwp_df.empty:
        now_hr = pd.Timestamp(datetime.now(timezone.utc)).floor("h")
        recent_nwp = live_nwp_df[live_nwp_df["hour_utc"] <= now_hr].drop(columns=["forecast_lead_hours"], errors="ignore")
        if not recent_nwp.empty:
            parts.append(recent_nwp)

    combined = (
        pd.concat(parts, ignore_index=True)
        .dropna(subset=["hour_utc"])
        .drop_duplicates(subset=["station_id", "hour_utc"], keep="last")
        .sort_values(["station_id", "hour_utc"])
    )
    # Keep 2 extra days before cutoff so rolling features have warm history
    warm_start = cutoff_utc - pd.Timedelta(days=2)
    combined = combined[combined["hour_utc"] >= warm_start].copy()
    if combined.empty:
        return {}

    # Emulate 6-hourly synoptic init cycles (00Z, 06Z, 12Z, 18Z) -> lead 1..6h
    combined["forecast_lead_hours"] = ((combined["hour_utc"].dt.hour % 6) + 1.0).astype(float)

    feat_df = build_nwp_features(combined, stations, obs_subhourly_df=hist_obs_df, is_live=False)
    q50, q10, q90 = apply_bundle_predict(bundle, feat_df)
    feat_df["mos"] = q50
    feat_df["q10"] = q10
    feat_df["q90"] = q90
    feat_df["raw"] = feat_df["nwp_gust_10m"].round(2)

    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    feat_df = feat_df[(feat_df["hour_utc"] >= cutoff_utc) & (feat_df["hour_utc"] <= now_utc)]

    out_by_sid: dict[str, list[list]] = {}
    for st in stations:
        sid = st["id"]
        sub = feat_df[feat_df["station_id"] == sid].sort_values("hour_utc")
        out_by_sid[sid] = [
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
    scored_hist: dict[str, dict[str, list[list]]] = {}

    # Merge 30-day cached obs with live 24h obs for complete verification archive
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
        full_hist_obs = full_hist_obs[full_hist_obs["obs_time_utc"] >= (cutoff_utc - pd.Timedelta(days=2))]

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
            else:
                scored_hist[m_key] = {}
        else:
            scored_live[m_key] = {}
            scored_hist[m_key] = {}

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

        # Compact 30-day verification archive: obs=[t_ms, gust], model=[t_ms, mos, q10, q90, raw]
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
            "generated_utc": updated_iso,
            "obs": hist_obs_pts,
            "models": {
                "gfs": scored_hist["gfs"].get(sid, []),
                "hrrr": scored_hist["hrrr"].get(sid, []),
            },
        }
        (out_root / f"{sid}_history.json").write_text(json.dumps(hist_payload, separators=(",", ":")), encoding="utf-8")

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
    print(f"[EXPORT] Wrote {len(stations)} live + 30-day history station files + index to {out_root}", flush=True)
