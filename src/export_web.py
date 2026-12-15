import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from features import build_features
from progress import log_progress
from train import apply_bundle_predict

REPLAY_HORIZON_HOURS = {"hrrr": 48, "gfs": 120}


def _dominant_raw_source(feat_df: pd.DataFrame, model_key: str) -> str:
    if feat_df is not None and not feat_df.empty and "raw_gust_source" in feat_df.columns:
        modes = feat_df["raw_gust_source"].dropna().mode()
        if not modes.empty:
            return str(modes.iloc[0])
    return "zarr_gust" if model_key.lower() == "hrrr" else "zarr_10m_wind"


def _format_raw_gust_label(model_key: str, source: str) -> str:
    m = model_key.upper()
    if source == "zarr_gust":
        return f"Raw {m} Surface Gust"
    if source == "bufkit_gust":
        return f"Raw {m} Gust (BUFKIT)"
    return f"Raw {m} 10m Wind"


def _score_live_forecast(
    live_nwp_df: pd.DataFrame,
    stations: list[dict],
    bundle: dict,
    recent_obs_df: pd.DataFrame,
    model_key: str,
) -> tuple[dict[str, list[dict]], str, str]:
    """Score the active operational HRRR (48h) or GFS (120h) forecast trajectory."""
    feat_df = build_features(live_nwp_df, stations, obs_df=recent_obs_df, is_live=True)
    q50, q10, q90 = apply_bundle_predict(bundle, feat_df)

    raw_src = _dominant_raw_source(feat_df, model_key)
    raw_lbl = _format_raw_gust_label(model_key, raw_src)

    scored = pd.DataFrame(
        {
            "station_id": feat_df["station_id"].to_numpy(),
            "valid_time_utc": feat_df["valid_time_utc"].to_numpy(),
            "lead_hours": feat_df["lead_hours"].to_numpy(dtype=float),
            "mos_gust_mph": np.round(q50, 1),
            "pred_q10_mph": np.round(q10, 1),
            "pred_q90_mph": np.round(q90, 1),
            "raw_nwp_gust_mph": np.round(feat_df["nwp_gust_10m"].to_numpy(dtype=float), 1),
        }
    )

    out_by_sid: dict[str, list[dict]] = {}
    for st in stations:
        sid = st["id"]
        sub = scored[scored["station_id"] == sid].sort_values("valid_time_utc")
        out_by_sid[sid] = [
            {
                "valid_utc": pd.Timestamp(r.valid_time_utc).isoformat(),
                "lead_hours": int(round(float(r.lead_hours))),
                "mos_gust_mph": float(r.mos_gust_mph),
                "pred_q10_mph": float(r.pred_q10_mph),
                "pred_q90_mph": float(r.pred_q90_mph),
                "raw_nwp_gust_mph": float(r.raw_nwp_gust_mph),
            }
            for r in sub.itertuples(index=False)
        ]
    return out_by_sid, raw_src, raw_lbl


def _score_authentic_replays(
    hist_nwp_df: pd.DataFrame,
    stations: list[dict],
    bundle: dict,
    full_obs_df: pd.DataFrame,
    replay_cutoff_utc: pd.Timestamp,
    model_key: str,
) -> tuple[dict[str, dict[str, list[list]]], str, str]:
    """
    Score genuine archived (init_time_utc, lead_hours) runs from NOAA AWS Zarr over the replay window.
    No stitched analysis—each init key stores its true `[lead_int, mos, q10, q90, raw]` trajectory.
    """
    fallback_src = "zarr_gust" if model_key.lower() == "hrrr" else "zarr_10m_wind"
    fallback_lbl = _format_raw_gust_label(model_key, fallback_src)
    if hist_nwp_df is None or hist_nwp_df.empty:
        return {}, fallback_src, fallback_lbl

    t_total = time.monotonic()
    tag = f"{model_key.upper()}_REPLAY"

    sub_nwp = hist_nwp_df[hist_nwp_df["init_time_utc"] >= replay_cutoff_utc].copy()
    if sub_nwp.empty:
        return {}, fallback_src, fallback_lbl

    # Drop trailing incomplete cycles (< 12 valid steps)
    counts = sub_nwp.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("count")
    sub_nwp = sub_nwp[counts >= 12].copy()
    if sub_nwp.empty:
        return {}, fallback_src, fallback_lbl

    feat_df = build_features(sub_nwp, stations, obs_df=full_obs_df, is_live=False)
    q50, q10, q90 = apply_bundle_predict(bundle, feat_df)

    raw_src = _dominant_raw_source(feat_df, model_key)
    raw_lbl = _format_raw_gust_label(model_key, raw_src)

    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    init_ms_arr = ((feat_df["init_time_utc"] - epoch).dt.total_seconds().to_numpy(dtype=np.int64)) * 1000

    scored = pd.DataFrame(
        {
            "station_id": feat_df["station_id"].to_numpy(),
            "init_ms": init_ms_arr,
            "lead_int": np.rint(feat_df["lead_hours"].to_numpy(dtype=float)).astype(int),
            "mos": np.round(q50, 1),
            "q10": np.round(q10, 1),
            "q90": np.round(q90, 1),
            "raw": np.round(feat_df["nwp_gust_10m"].to_numpy(dtype=float), 1),
        }
    ).sort_values(["station_id", "init_ms", "lead_int"])

    out_by_sid: dict[str, dict[str, list[list]]] = {st["id"]: {} for st in stations}
    grouped = scored.groupby(["station_id", "init_ms"], sort=False)
    total_groups = max(1, int(grouped.ngroups))
    log_every = max(1, total_groups // 4)

    t_loop = time.monotonic()
    for g_idx, ((sid, init_ms), grp) in enumerate(grouped, start=1):
        out_by_sid[str(sid)][str(int(init_ms))] = [
            [int(r.lead_int), float(r.mos), float(r.q10), float(r.q90), float(r.raw)]
            for r in grp.itertuples(index=False)
        ]
        if g_idx == 1 or g_idx % log_every == 0 or g_idx == total_groups:
            log_progress(
                tag,
                g_idx,
                total_groups,
                t_loop,
                detail=f"{g_idx}/{total_groups} station-runs | {len(scored):,} rows",
            )

    n_inits = int(scored["init_ms"].nunique())
    print(
        f"[EXPORT_REPLAY] Scored {len(scored):,} authentic {model_key.upper()} rows across "
        f"{n_inits} archived init runs in {time.monotonic() - t_total:.1f}s | raw_series='{raw_lbl}'.",
        flush=True,
    )
    return out_by_sid, raw_src, raw_lbl


def export_web_data(
    stations: list[dict],
    live_forecasts: dict[str, pd.DataFrame],
    run_metadata: dict[str, dict],
    recent_obs_df: pd.DataFrame,
    hist_obs_df: pd.DataFrame | None = None,
    hist_nwp_by_model: dict[str, pd.DataFrame] | None = None,
    replay_days: int = 14,
    model_dir: str = "models",
    out_dir: str = "docs/data",
) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for old_json in out_root.glob("*.json"):
        old_json.unlink()

    now_utc = datetime.now(timezone.utc)
    updated_iso = now_utc.isoformat()
    replay_cutoff = pd.Timestamp(now_utc - timedelta(days=max(2, int(replay_days))))

    obs_parts = []
    if hist_obs_df is not None and not hist_obs_df.empty:
        obs_parts.append(hist_obs_df)
    if recent_obs_df is not None and not recent_obs_df.empty:
        obs_parts.append(recent_obs_df)

    full_obs = pd.DataFrame()
    if obs_parts:
        full_obs = (
            pd.concat(obs_parts, ignore_index=True)
            .dropna(subset=["obs_time_utc", "obs_gust_mph"])
            .drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last")
            .sort_values(["station_id", "obs_time_utc"])
            .reset_index(drop=True)
        )

    enriched_run_meta: dict[str, dict] = {k: dict(v) for k, v in (run_metadata or {}).items()}
    scored_live: dict[str, dict[str, list[dict]]] = {}
    scored_replay: dict[str, dict[str, dict[str, list[list]]]] = {}
    replay_raw_meta: dict[str, dict[str, str]] = {}

    for m_key in ("hrrr", "gfs"):
        m_path = Path(model_dir) / f"gust_mos_{m_key}.joblib"
        if not m_path.exists():
            scored_live[m_key] = {}
            scored_replay[m_key] = {}
            continue

        bundle = joblib.load(m_path)
        fc_df = live_forecasts.get(m_key)
        if fc_df is not None and not fc_df.empty:
            live_by_sid, live_src, live_lbl = _score_live_forecast(
                fc_df, stations, bundle, recent_obs_df, model_key=m_key
            )
            scored_live[m_key] = live_by_sid
            if m_key in enriched_run_meta:
                enriched_run_meta[m_key]["raw_gust_source"] = live_src
                enriched_run_meta[m_key]["raw_gust_label"] = live_lbl
        else:
            scored_live[m_key] = {}

        h_nwp = (hist_nwp_by_model or {}).get(m_key)
        if h_nwp is not None and not h_nwp.empty:
            rep_by_sid, rep_src, rep_lbl = _score_authentic_replays(
                h_nwp, stations, bundle, full_obs, replay_cutoff, model_key=m_key
            )
            scored_replay[m_key] = rep_by_sid
            replay_raw_meta[m_key] = {"raw_gust_source": rep_src, "raw_gust_label": rep_lbl}
        else:
            scored_replay[m_key] = {}
            fb_src = "zarr_gust" if m_key == "hrrr" else "zarr_10m_wind"
            replay_raw_meta[m_key] = {
                "raw_gust_source": fb_src,
                "raw_gust_label": _format_raw_gust_label(m_key, fb_src),
            }

    default_key = "hrrr" if scored_live.get("hrrr") else "gfs"
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    index_items = []

    for st in stations:
        sid = st["id"]

        live_obs_pts = []
        if recent_obs_df is not None and not recent_obs_df.empty:
            st_obs = recent_obs_df[recent_obs_df["station_id"] == sid].sort_values("obs_time_utc")
            live_obs_pts = [
                {
                    "timestamp_utc": pd.Timestamp(r.obs_time_utc).isoformat(),
                    "obs_gust_mph": round(float(r.obs_gust_mph), 1),
                    "wind_speed_mph": round(float(r.obs_speed_mph), 1) if pd.notna(r.obs_speed_mph) else None,
                }
                for r in st_obs.itertuples(index=False)
            ]

        hrrr_fc = scored_live.get("hrrr", {}).get(sid, [])
        gfs_fc = scored_live.get("gfs", {}).get(sid, [])
        active_fc = hrrr_fc if (default_key == "hrrr" and hrrr_fc) else gfs_fc

        latest_obs = live_obs_pts[-1]["obs_gust_mph"] if live_obs_pts else None
        peak_fc = max((pt["mos_gust_mph"] for pt in active_fc), default=None)

        live_payload = {
            "station_id": sid,
            "name": st["name"],
            "lat": st["lat"],
            "lon": st["lon"],
            "elevation_m": st["elevation_m"],
            "network_group": st["network_group"],
            "station_role": st["station_role"],
            "default_model_key": default_key,
            "model_updated_utc": updated_iso,
            "model_runs": enriched_run_meta,
            "subhourly_obs": live_obs_pts,
            "models": {
                "hrrr": hrrr_fc,
                "gfs": gfs_fc,
            },
        }
        (out_root / f"{sid}.json").write_text(json.dumps(live_payload, indent=2), encoding="utf-8")

        replay_obs_pts = []
        if not full_obs.empty:
            obs_cut = replay_cutoff - pd.Timedelta(hours=18)
            st_robs = full_obs[(full_obs["station_id"] == sid) & (full_obs["obs_time_utc"] >= obs_cut)].sort_values(
                "obs_time_utc"
            )
            obs_ms = ((st_robs["obs_time_utc"] - epoch).dt.total_seconds().to_numpy(dtype=np.int64)) * 1000
            obs_g = np.round(st_robs["obs_gust_mph"].to_numpy(dtype=float), 1)
            replay_obs_pts = [[int(t), float(g)] for t, g in zip(obs_ms, obs_g)]

        hrrr_rm = replay_raw_meta.get("hrrr", {})
        gfs_rm = replay_raw_meta.get("gfs", {})

        replay_payload = {
            "station_id": sid,
            "replay_days": int(replay_days),
            "generated_utc": updated_iso,
            "obs": replay_obs_pts,
            "models": {
                "hrrr": {
                    "horizon_hours": REPLAY_HORIZON_HOURS["hrrr"],
                    "raw_gust_source": hrrr_rm.get("raw_gust_source", "zarr_gust"),
                    "raw_gust_label": hrrr_rm.get("raw_gust_label", "Raw HRRR Surface Gust"),
                    "inits": scored_replay.get("hrrr", {}).get(sid, {}),
                },
                "gfs": {
                    "horizon_hours": REPLAY_HORIZON_HOURS["gfs"],
                    "raw_gust_source": gfs_rm.get("raw_gust_source", "zarr_10m_wind"),
                    "raw_gust_label": gfs_rm.get("raw_gust_label", "Raw GFS 10m Wind"),
                    "inits": scored_replay.get("gfs", {}).get(sid, {}),
                },
            },
        }
        (out_root / f"{sid}_replay.json").write_text(
            json.dumps(replay_payload, separators=(",", ":")),
            encoding="utf-8",
        )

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
        "model_runs": enriched_run_meta,
        "stations": index_items,
    }
    (out_root / "stations_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print(f"[EXPORT] Wrote live + authentic replay JSONs for {len(stations)} stations to {out_root}", flush=True)