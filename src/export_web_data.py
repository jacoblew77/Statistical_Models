import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from train_model import add_features


def _select_feature_cols(df: pd.DataFrame, bundle: dict) -> list[str]:
    if isinstance(bundle, dict) and bundle.get("cols"):
        cols = list(bundle["cols"])
    else:
        cols = [c for c in df.columns if c.startswith(("nwp_", "exp_", "inv_", "ne_", "canyon_", "obs_", "sensor_", "network_"))]
    for c in cols:
        if c not in df.columns:
            df[c] = 0.0
    return cols


def _predict_series(bundle: dict, df_feat: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        lead_h = pd.to_numeric(df_feat.get("forecast_lead_hours", 24.0), errors="coerce").fillna(24.0).to_numpy(dtype=float)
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


def export_for_pages(
    stations: list[dict],
    fc_df: pd.DataFrame,
    obs_path: str = "data/obs_hourly.parquet",
    model_path: str = "models/gust_mos_lgbm.joblib",
    out_dir: str = "docs/data",
    model_key: str = "gfs",
    history_archive_path: str | None = None,
) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for old_json in out_root.glob("*.json"):
        old_json.unlink()

    meta = {s["id"]: s for s in stations}
    bundle = joblib.load(model_path)
    enable_exp = bool(bundle.get("enable_exp_features", True))

    work_fc = fc_df.copy()
    work_fc["hour_utc"] = pd.to_datetime(work_fc["hour_utc"], utc=True, errors="coerce")
    work_fc = work_fc.dropna(subset=["station_id", "hour_utc"]).sort_values(["station_id", "hour_utc"]).reset_index(drop=True)

    feat_df = add_features(work_fc, meta, enable_exp_features=enable_exp)
    cols = _select_feature_cols(feat_df, bundle)
    med, q10, q90 = _predict_series(bundle, feat_df, cols)

    feat_df["mos_gust_mph"] = med
    feat_df["pred_q10_mph"] = q10
    feat_df["pred_q90_mph"] = q90
    feat_df["raw_nwp_gust_mph"] = np.round(pd.to_numeric(feat_df.get("nwp_gust_10m", 0.0), errors="coerce").fillna(0.0), 2)

    # Archive forecast snapshots so overlapping/past forecast hours can be inspected against obs
    hist_file = Path(history_archive_path or f"data/cache/forecast_archive_{model_key.lower()}.parquet")
    hist_file.parent.mkdir(parents=True, exist_ok=True)
    snap_cols = ["station_id", "hour_utc", "mos_gust_mph", "pred_q10_mph", "pred_q90_mph", "raw_nwp_gust_mph", "forecast_lead_hours"]
    avail_snap_cols = [c for c in snap_cols if c in feat_df.columns]
    snap_df = feat_df[avail_snap_cols].copy()
    snap_df["model_key"] = model_key.lower()
    if hist_file.exists():
        try:
            prev_snap = pd.read_parquet(hist_file)
            prev_snap["hour_utc"] = pd.to_datetime(prev_snap["hour_utc"], utc=True, errors="coerce")
            combined_snap = (
                pd.concat([prev_snap, snap_df], ignore_index=True)
                .drop_duplicates(subset=["station_id", "hour_utc"], keep="last")
                .sort_values(["station_id", "hour_utc"])
            )
        except Exception:
            combined_snap = snap_df
    else:
        combined_snap = snap_df
    combined_snap.to_parquet(hist_file, index=False)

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
                hist_match = combined_snap[
                    (combined_snap["station_id"] == sid) & (combined_snap["hour_utc"] == ts_utc)
                ]
                prev_fc_gust = (
                    round(float(hist_match.iloc[-1]["mos_gust_mph"]), 2)
                    if not hist_match.empty and pd.notna(hist_match.iloc[-1].get("mos_gust_mph"))
                    else None
                )
                recent_obs_records.append(
                    {
                        "hour_utc": ts_utc.isoformat(),
                        "obs_gust_mph": round(float(g_raw), 2) if pd.notna(g_raw) else None,
                        "rolling_3h_max_mph": round(float(r3_val), 2) if pd.notna(r3_val) else None,
                        "prior_forecast_gust_mph": prev_fc_gust,
                    }
                )

        st_fc = feat_df[feat_df["station_id"] == sid].sort_values("hour_utc")
        forecast_records = []
        for r in st_fc.itertuples(index=False):
            ts_utc = pd.Timestamp(r.hour_utc)
            overlap_obs = obs_lookup.get((sid, ts_utc))
            forecast_records.append(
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

        latest_obs_gust = recent_obs_records[-1]["obs_gust_mph"] if recent_obs_records else None
        peak_fc_gust = max((item["mos_gust_mph"] for item in forecast_records), default=None)

        station_payload = {
            "station_id": sid,
            "name": st.get("name", sid),
            "lat": st.get("lat"),
            "lon": st.get("lon"),
            "elevation_m": st.get("elevation_m"),
            "network_group": st.get("network_group", "OTHER"),
            "station_role": st.get("station_role", "candidate_station"),
            "model_key": model_key.lower(),
            "recent_obs": recent_obs_records,
            "forecast": forecast_records,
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
                "data_file": f"data/{sid}.json",
            }
        )

    (out_root / "stations_index.json").write_text(json.dumps(index_items, indent=2), encoding="utf-8")
