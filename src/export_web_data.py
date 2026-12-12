import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import requests

from train_model import add_features

SYNOPTIC_TS_URL = "https://api.synopticdata.com/v2/stations/timeseries"


def _select_feature_cols(df: pd.DataFrame, bundle: dict) -> list[str]:
    if isinstance(bundle, dict) and bundle.get("cols"):
        cols = list(bundle["cols"])
    else:
        cols = [
            c
            for c in df.columns
            if c.startswith(("nwp_", "exp_", "inv_", "ne_", "canyon_", "obs_", "sensor_", "network_"))
        ]
    for c in cols:
        if c not in df.columns:
            df[c] = 0.0
    return cols


def _predict_series(
    bundle: dict, df_feat: pd.DataFrame, cols: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if df_feat.empty:
        return np.empty(0), np.empty(0), np.empty(0)

    weighted = bundle["weighted_model"]
    pooled = bundle["pooled_model"]
    per_station = bundle.get("per_station_models", {})
    strategy = bundle.get("station_strategy", {})

    X = df_feat[cols]
    med = np.clip(weighted.predict(X), 0.0, None)

    pooled_sids = [k for k, v in strategy.items() if v == "pooled"]
    if pooled_sids:
        pmask = df_feat["station_id"].isin(pooled_sids).to_numpy()
        if np.any(pmask):
            med[pmask] = np.clip(pooled.predict(df_feat.loc[pmask, cols]), 0.0, None)

    for sid, sm in per_station.items():
        if strategy.get(sid) == "per_station_blend" and sm is not None:
            smask = (df_feat["station_id"] == sid).to_numpy()
            if np.any(smask):
                sp = np.clip(sm.predict(df_feat.loc[smask, cols]), 0.0, None)
                med[smask] = 0.65 * sp + 0.35 * med[smask]

    q10_m = bundle.get("q10_model")
    q90_m = bundle.get("q90_model")
    if q10_m is not None and q90_m is not None:
        q10 = np.minimum(np.clip(q10_m.predict(X), 0.0, None), med)
        q90 = np.maximum(np.clip(q90_m.predict(X), 0.0, None), med)
        lead_h = (
            pd.to_numeric(df_feat.get("forecast_lead_hours", 24.0), errors="coerce")
            .fillna(24.0)
            .to_numpy(dtype=float)
        )
        gust_scale = 1.0 + 0.12 * np.clip((med - 25.0) / 15.0, 0.0, 1.0)
        lead_scale = 1.0 + 0.05 * np.clip(lead_h / 120.0, 0.0, 1.0)
        scale = gust_scale * lead_scale
        q10 = np.clip(med - (med - q10) * scale, 0.0, None)
        q90 = np.clip(med + (q90 - med) * scale, med, None)
    else:
        spread = np.maximum(2.5, 0.25 * med)
        q10 = np.clip(med - spread, 0.0, None)
        q90 = np.clip(med + spread, med, None)

    return np.round(med, 2), np.round(q10, 2), np.round(q90, 2)


def _fetch_recent_subhourly_gusts(stids: list[str], lookback_hours: int = 24) -> dict[str, list[dict]]:
    """Fetch dense native/10-minute gust observations over `lookback_hours` with local cache reuse."""
    token = (os.environ.get("SYNOPTIC_TOKEN") or "").strip()
    cache_file = Path("data/cache/recent_subhourly_gusts.json")
    cache_file.parent.mkdir(parents=True, exist_ok=True)

    now_utc = datetime.now(timezone.utc)
    if not token:
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, dict):
                    return cached.get("stations") or {}
            except Exception:
                pass
        return {}

    start_dt = now_utc - timedelta(hours=max(1, int(lookback_hours)))
    params = {
        "token": token,
        "stid": ",".join(stids),
        "start": start_dt.strftime("%Y%m%d%H%M"),
        "end": now_utc.strftime("%Y%m%d%H%M"),
        "vars": "wind_gust,wind_speed",
        "units": "mph",
        "output": "json",
    }
    try:
        resp = requests.get(SYNOPTIC_TS_URL, params=params, timeout=60)
        resp.raise_for_status()
        payload = resp.json()
    except Exception:
        if cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                if isinstance(cached, dict):
                    return cached.get("stations") or {}
            except Exception:
                pass
        return {}

    by_sid: dict[str, list[dict]] = {sid: [] for sid in stids}
    for st_obj in payload.get("STATION") or []:
        sid = str(st_obj.get("STID") or "").strip().upper()
        if sid not in by_sid:
            continue
        obs_block = st_obj.get("OBSERVATIONS") or {}
        times = obs_block.get("date_time") or []
        gusts = obs_block.get("wind_gust_set_1") or obs_block.get("wind_gust") or []
        speeds = obs_block.get("wind_speed_set_1") or obs_block.get("wind_speed") or []

        for idx, t_str in enumerate(times):
            g_raw = gusts[idx] if idx < len(gusts) else None
            if g_raw is None:
                continue
            try:
                g_val = float(g_raw)
            except (TypeError, ValueError):
                continue
            if np.isnan(g_val) or g_val < 0.0 or g_val > 160.0:
                continue
            ts = pd.to_datetime(t_str, utc=True, errors="coerce")
            if pd.isna(ts):
                continue

            s_val = None
            if idx < len(speeds) and speeds[idx] is not None:
                try:
                    s_tmp = float(speeds[idx])
                    if not np.isnan(s_tmp) and 0.0 <= s_tmp <= 160.0:
                        s_val = round(s_tmp, 2)
                except (TypeError, ValueError):
                    s_val = None

            by_sid[sid].append(
                {
                    "timestamp_utc": ts.isoformat(),
                    "obs_gust_mph": round(g_val, 2),
                    "wind_speed_mph": s_val,
                }
            )

        by_sid[sid].sort(key=lambda item: item["timestamp_utc"])

    cache_file.write_text(
        json.dumps({"fetched_at_utc": now_utc.isoformat(), "stations": by_sid}),
        encoding="utf-8",
    )
    return by_sid


def _score_model_forecast(
    fc_df: pd.DataFrame,
    stations: list[dict],
    bundle: dict,
    obs_lookup: dict[tuple[str, pd.Timestamp], float],
) -> dict[str, list[dict]]:
    meta = {s["id"]: s for s in stations}
    enable_exp = bool(bundle.get("enable_exp_features", True))

    work_fc = fc_df.copy()
    work_fc["hour_utc"] = pd.to_datetime(work_fc["hour_utc"], utc=True, errors="coerce")
    work_fc = (
        work_fc.dropna(subset=["station_id", "hour_utc"])
        .sort_values(["station_id", "hour_utc"])
        .reset_index(drop=True)
    )

    feat_df = add_features(work_fc, meta, enable_exp_features=enable_exp)
    cols = _select_feature_cols(feat_df, bundle)
    med, q10, q90 = _predict_series(bundle, feat_df, cols)

    feat_df["mos_gust_mph"] = med
    feat_df["pred_q10_mph"] = q10
    feat_df["pred_q90_mph"] = q90
    feat_df["raw_nwp_gust_mph"] = np.round(
        pd.to_numeric(feat_df.get("nwp_gust_10m", 0.0), errors="coerce").fillna(0.0), 2
    )

    out_by_sid: dict[str, list[dict]] = {}
    for st in stations:
        sid = st["id"]
        st_fc = feat_df[feat_df["station_id"] == sid].sort_values("hour_utc")
        records = []
        for r in st_fc.itertuples(index=False):
            ts_utc = pd.Timestamp(r.hour_utc)
            overlap_obs = obs_lookup.get((sid, ts_utc))
            records.append(
                {
                    "hour_utc": ts_utc.isoformat(),
                    "forecast_day": int(getattr(r, "forecast_day", 1)),
                    "mos_gust_mph": float(r.mos_gust_mph),
                    "pred_q10_mph": float(r.pred_q10_mph),
                    "pred_q90_mph": float(r.pred_q90_mph),
                    "raw_nwp_gust_mph": float(r.raw_nwp_gust_mph),
                    "overlap_obs_gust_mph": overlap_obs,
                }
            )
        out_by_sid[sid] = records
    return out_by_sid


def export_for_pages(
    stations: list[dict],
    fc_df: pd.DataFrame,
    obs_path: str = "data/obs_hourly.parquet",
    model_path: str = "models/gust_mos_lgbm.joblib",
    out_dir: str = "docs/data",
    model_key: str = "gfs",
    history_archive_path: str | None = None,
    subhourly_lookback_hours: int = 24,
    hrrr_fc_df: pd.DataFrame | None = None,
    hrrr_model_path: str = "models/gust_mos_hrrr.joblib",
    gfs_fc_df: pd.DataFrame | None = None,
    gfs_model_path: str = "models/gust_mos_gfs.joblib",
) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for old_json in out_root.glob("*.json"):
        old_json.unlink()

    stids = [s["id"] for s in stations]
    updated_at_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    obs_file = Path(obs_path)
    if obs_file.exists():
        obs_df = pd.read_parquet(obs_file)
        obs_df["hour_utc"] = pd.to_datetime(obs_df["hour_utc"], utc=True, errors="coerce")
        obs_df = obs_df.dropna(subset=["station_id", "hour_utc"]).sort_values(["station_id", "hour_utc"])
    else:
        obs_df = pd.DataFrame(columns=["station_id", "hour_utc", "target_gust_mph"])

    obs_lookup: dict[tuple[str, pd.Timestamp], float] = {}
    if not obs_df.empty and "target_gust_mph" in obs_df.columns:
        for row in obs_df.itertuples(index=False):
            g_val = getattr(row, "target_gust_mph", None)
            if pd.notna(g_val):
                obs_lookup[(str(row.station_id), pd.Timestamp(row.hour_utc))] = round(float(g_val), 2)

    subhourly_by_sid = _fetch_recent_subhourly_gusts(stids, lookback_hours=subhourly_lookback_hours)

    # Load GFS bundle & forecast series
    gfs_bundle_file = Path(gfs_model_path if Path(gfs_model_path).exists() else model_path)
    gfs_bundle = joblib.load(gfs_bundle_file)
    gfs_source_df = gfs_fc_df if (gfs_fc_df is not None and not gfs_fc_df.empty) else fc_df
    gfs_series_by_sid = _score_model_forecast(gfs_source_df, stations, gfs_bundle, obs_lookup)

    # Load HRRR bundle & forecast series if available
    hrrr_bundle_file = Path(hrrr_model_path)
    hrrr_series_by_sid: dict[str, list[dict]] = {}
    if hrrr_bundle_file.exists():
        hrrr_bundle = joblib.load(hrrr_bundle_file)
        if hrrr_fc_df is not None and not hrrr_fc_df.empty:
            hrrr_series_by_sid = _score_model_forecast(hrrr_fc_df, stations, hrrr_bundle, obs_lookup)

    default_key = model_key.lower() if model_key.lower() in {"gfs", "hrrr"} and (
        model_key.lower() != "hrrr" or bool(hrrr_series_by_sid)
    ) else "gfs"

    index_items = []
    for st in stations:
        sid = st["id"]
        st_obs = obs_df[obs_df["station_id"] == sid].sort_values("hour_utc")
        recent_obs_records = []
        if not st_obs.empty:
            tail_obs = st_obs.tail(12).copy()
            gust_series = pd.to_numeric(tail_obs.get("target_gust_mph", np.nan), errors="coerce")
            roll3_max = gust_series.rolling(3, min_periods=1).max()
            for r_idx, r in enumerate(tail_obs.itertuples(index=False)):
                ts_utc = pd.Timestamp(r.hour_utc)
                g_raw = gust_series.iloc[r_idx]
                r3_val = roll3_max.iloc[r_idx]
                recent_obs_records.append(
                    {
                        "hour_utc": ts_utc.isoformat(),
                        "obs_gust_mph": round(float(g_raw), 2) if pd.notna(g_raw) else None,
                        "rolling_3h_max_mph": round(float(r3_val), 2) if pd.notna(r3_val) else None,
                    }
                )

        raw_sub = subhourly_by_sid.get(sid) or []
        if not raw_sub and recent_obs_records:
            raw_sub = [
                {
                    "timestamp_utc": rec["hour_utc"],
                    "obs_gust_mph": rec["obs_gust_mph"],
                    "wind_speed_mph": None,
                }
                for rec in recent_obs_records
                if rec["obs_gust_mph"] is not None
            ]

        gfs_fc = gfs_series_by_sid.get(sid, [])
        hrrr_fc = hrrr_series_by_sid.get(sid, [])
        active_fc = hrrr_fc if (default_key == "hrrr" and hrrr_fc) else gfs_fc

        latest_obs_gust = (
            raw_sub[-1]["obs_gust_mph"]
            if raw_sub
            else (recent_obs_records[-1]["obs_gust_mph"] if recent_obs_records else None)
        )
        peak_fc_gust = max((item["mos_gust_mph"] for item in active_fc), default=None)

        station_payload = {
            "station_id": sid,
            "name": st.get("name", sid),
            "lat": st.get("lat"),
            "lon": st.get("lon"),
            "elevation_m": st.get("elevation_m"),
            "network_group": st.get("network_group", "OTHER"),
            "station_role": st.get("station_role", "candidate_station"),
            "default_model_key": default_key,
            "model_updated_utc": updated_at_utc,
            "recent_obs": recent_obs_records,
            "subhourly_obs": raw_sub,
            "forecast": active_fc,
            "models": {
                "gfs": gfs_fc,
                "hrrr": hrrr_fc,
            },
        }
        (out_root / f"{sid}.json").write_text(json.dumps(station_payload, indent=2), encoding="utf-8")

        index_items.append(
            {
                "station_id": sid,
                "name": st.get("name", sid),
                "lat": st.get("lat"),
                "lon": st.get("lon"),
                "elevation_m": st.get("elevation_m"),
                "network_group": st.get("network_group", "OTHER"),
                "station_role": st.get("station_role", "candidate_station"),
                "latest_obs_gust_mph": latest_obs_gust,
                "peak_forecast_gust_mph": peak_fc_gust,
                "model_updated_utc": updated_at_utc,
                "has_hrrr": bool(hrrr_fc),
                "data_file": f"data/{sid}.json",
            }
        )

    index_payload = {
        "model_updated_utc": updated_at_utc,
        "default_model_key": default_key,
        "stations": index_items,
    }
    (out_root / "stations_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
