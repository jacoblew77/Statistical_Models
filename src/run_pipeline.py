import argparse
import json
from pathlib import Path

from fetch_openmeteo import fetch_live_nwp, sync_historical_nwp
from fetch_synoptic import fetch_recent_subhourly, sync_subhourly_obs
from train_model import train_subhourly_mos
from export_web_data import export_dashboard_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Northern Arizona Sub-Hourly Gust MOS Pipeline (v4)")
    parser.add_argument("--models", default="both", choices=["both", "gfs", "hrrr"])
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--obs-days", type=int, default=365)
    parser.add_argument("--nwp-days", type=int, default=365)
    args = parser.parse_args()

    stations = json.loads(Path("config/stations.json").read_text(encoding="utf-8"))
    stids = [s["id"] for s in stations]
    models_to_run = ["gfs", "hrrr"] if args.models == "both" else [args.models]

    need_train = args.retrain or any(not (Path("models") / f"gust_mos_{m}.joblib").exists() for m in models_to_run)
    print(f"[PIPELINE] Stations={stids} | Models={models_to_run} | Retrain={need_train}", flush=True)

    if need_train:
        obs_sub = sync_subhourly_obs(stids, days=args.obs_days, chunk_days=14)
        for m in models_to_run:
            nwp_hist = sync_historical_nwp(stations, model_key=m, days_back=args.nwp_days, chunk_days=90)
            train_subhourly_mos(obs_sub, nwp_hist, stations, model_key=m)

    recent_obs = fetch_recent_subhourly(stids, lookback_hours=24)
    live_forecasts = {m: fetch_live_nwp(stations, model_key=m, past_days=1) for m in models_to_run}
    export_dashboard_json(stations, live_forecasts, recent_obs)


if __name__ == "__main__":
    main()