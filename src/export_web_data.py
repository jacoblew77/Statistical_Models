import json
from datetime import datetime, timezone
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

    # Keep from 12 hours ago forward so forecast overlaps recent sub-hourly obs nicely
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


def export_dashboard_json(
    stations: list[dict],
    live_forecasts: dict[str, pd.DataFrame],
    recent_obs_df: pd.DataFrame,
    model_dir: str = "models",
    out_dir: str = "docs/data",
) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for old in out_root.glob("*.json"):
        old.unlink()

    updated_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    scored: dict[str, dict[str, list[dict]]] = {}

    for m_key in ("gfs", "hrrr"):
        m_path = Path(model_dir) / f"gust_mos_{m_key}.joblib"
        fc_df = live_forecasts.get(m_key)
        if m_path.exists() and fc_df is not None and not fc_df.empty:
            bundle = joblib.load(m_path)
            scored[m_key] = _score_live_model(fc_df, stations, bundle, recent_obs_df)
        else:
            scored[m_key] = {}

    default_key = "hrrr" if scored.get("hrrr") else "gfs"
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

        gfs_fc = scored["gfs"].get(sid, [])
        hrrr_fc = scored["hrrr"].get(sid, [])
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
            "model_updated_utc": updated_utc,
            "subhourly_obs": sub_pts,
            "forecast": active_fc,
            "models": {"gfs": gfs_fc, "hrrr": hrrr_fc},
        }
        (out_root / f"{sid}.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

        index_items.append(
            {
                "station_id": sid,
                "name": st["name"],
                "elevation_m": st["elevation_m"],
                "network_group": st["network_group"],
                "station_role": st["station_role"],
                "latest_obs_gust_mph": latest_obs,
                "peak_forecast_gust_mph": peak_fc,
                "model_updated_utc": updated_utc,
            }
        )

    index_payload = {
        "model_updated_utc": updated_utc,
        "default_model_key": default_key,
        "stations": index_items,
    }
    (out_root / "stations_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print(f"[EXPORT] Wrote {len(stations)} station files + index to {out_root}", flush=True)