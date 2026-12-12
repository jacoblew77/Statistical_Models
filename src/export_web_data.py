import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from train_model import _predict_with_bundle, add_features


def _generate_mos_predictions(model_or_bundle, featurized_df: pd.DataFrame, feat_cols: list[str]) -> np.ndarray:
    if isinstance(model_or_bundle, dict) and "weighted_model" in model_or_bundle and "pooled_model" in model_or_bundle:
        return np.clip(_predict_with_bundle(model_or_bundle, featurized_df, feat_cols), 0.0, None)
    return np.clip(model_or_bundle.predict(featurized_df[feat_cols]), 0.0, None)


def export_for_pages(
    stations: list[dict],
    forecast_df: pd.DataFrame,
    model_path: str = "models/gust_mos_lgbm.joblib",
    metrics_path: str = "models/metrics.json",
    out_dir: str = "docs/data",
):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    model_obj = joblib.load(model_path)
    metrics = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
    meta = {s["id"]: s for s in stations}
    feat_cols = metrics["features"]
    by_station_metrics = metrics.get("by_station", {})

    fc_prep = forecast_df.copy()
    if "obs_sample_count" not in fc_prep.columns:
        fc_prep["obs_sample_count"] = 1.0
    if "obs_has_gust_flag" not in fc_prep.columns:
        fc_prep["obs_has_gust_flag"] = 1.0

    featurized = add_features(fc_prep, meta).dropna(subset=["nwp_gust_10m"]).copy()
    featurized["mos_gust_mph"] = _generate_mos_predictions(model_obj, featurized, feat_cols).round(1)

    catalog = []
    for st in stations:
        sid = st["id"]
        sub = featurized[featurized["station_id"] == sid].sort_values("hour_utc")
        series = [
            {
                "time_utc": r["hour_utc"].isoformat(),
                "raw_gust_mph": round(float(r["nwp_gust_10m"]), 1),
                "mos_gust_mph": float(r["mos_gust_mph"]),
                "speed_10m_mph": round(float(r["nwp_speed_10m"]), 1) if pd.notna(r.get("nwp_speed_10m")) else None,
            }
            for _, r in sub.iterrows()
        ]
        st_metrics = by_station_metrics.get(sid) or {
            "mos_mae_mph": metrics.get("mos_mae_mph"),
            "raw_nwp_mae_mph": metrics.get("raw_nwp_mae_mph"),
        }
        station_payload = {
            **st,
            "model_metrics": metrics,
            "station_metrics": st_metrics,
            "forecast": series,
        }
        (Path(out_dir) / f"{sid}.json").write_text(json.dumps(station_payload, indent=2), encoding="utf-8")
        catalog.append({
            "id": sid,
            "name": st["name"],
            "network": st["network"],
            "lat": st["lat"],
            "lon": st["lon"],
            "elevation_m": st["elevation_m"],
            "max_mos_gust_mph": max((x["mos_gust_mph"] for x in series), default=None),
        })

    (Path(out_dir) / "stations.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
