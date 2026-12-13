import argparse
import json
from pathlib import Path
import pandas as pd

from fetch_openmeteo import fetch_live_nwp, fetch_model_run_metadata, sync_historical_nwp
from fetch_synoptic import fetch_recent_subhourly, sync_subhourly_obs
from train_model import train_subhourly_mos
from export_web_data import export_dashboard_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Northern Arizona Sub-Hourly Gust MOS Pipeline")
    parser.add_argument("--models", default="both", choices=["both", "gfs", "hrrr"])
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--obs-days", type=int, default=365)
    parser.add_argument("--nwp-days", type=int, default=365)
    parser.add_argument("--history-days", type=int, default=30)
    args = parser.parse_args()

    stations = json.loads(Path("config/stations.json").read_text(encoding="utf-8"))
    stids = [s["id"] for s in stations]
    models_to_run = ["gfs", "hrrr"] if args.models == "both" else [args.models]

    need_train = args.retrain or any(not (Path("models") / f"gust_mos_{m}.joblib").exists() for m in models_to_run)
    print(f"[PIPELINE] Stations={stids} | Models={models_to_run} | Retrain={need_train}", flush=True)

    obs_hist = pd.DataFrame()
    nwp_hist_by_model: dict[str, pd.DataFrame] = {}

    if need_train:
        obs_hist = sync_subhourly_obs(stids, days=args.obs_days, chunk_days=14)
        for m in models_to_run:
            nwp_hist = sync_historical_nwp(stations, model_key=m, days_back=args.nwp_days)
            nwp_hist_by_model[m] = nwp_hist
            train_subhourly_mos(obs_hist, nwp_hist, stations, model_key=m)
    else:
        # Fast cache-safe history load for the 30-day verification viewer (no retraining)
        obs_cache = Path("data/obs_subhourly.parquet")
        if obs_cache.exists():
            obs_hist = pd.read_parquet(obs_cache)
            obs_hist["obs_time_utc"] = pd.to_datetime(obs_hist["obs_time_utc"], utc=True, errors="coerce")
            obs_hist["hour_utc"] = pd.to_datetime(obs_hist["hour_utc"], utc=True, errors="coerce")
        else:
            obs_hist = sync_subhourly_obs(stids, days=args.history_days + 2, chunk_days=14)

        for m in models_to_run:
            nwp_hist_by_model[m] = sync_historical_nwp(stations, model_key=m, days_back=args.history_days + 2)

    recent_obs = fetch_recent_subhourly(stids, lookback_hours=24)
    run_metadata = {m: fetch_model_run_metadata(m) for m in models_to_run}
    live_forecasts = {m: fetch_live_nwp(stations, model_key=m, past_days=1) for m in models_to_run}

    export_dashboard_json(
        stations=stations,
        live_forecasts=live_forecasts,
        recent_obs_df=recent_obs,
        run_metadata=run_metadata,
        hist_obs_df=obs_hist,
        hist_nwp_by_model=nwp_hist_by_model,
        history_days=args.history_days,
    )


if __name__ == "__main__":
    main()
