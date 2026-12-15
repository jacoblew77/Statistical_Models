import argparse
import json
import time
from pathlib import Path
import pandas as pd

from export_web import export_web_data
from fetch_nwp import fetch_historical_nwp, fetch_live_nwp
from fetch_obs import fetch_historical_obs, fetch_recent_obs
from train import train_mos_model


def main() -> None:
    t_start = time.monotonic()
    parser = argparse.ArgumentParser(description="Northern Arizona Wind Gust MOS Pipeline (NOAA AWS Zarr)")
    parser.add_argument("--models", default="both", choices=["both", "hrrr", "gfs"])
    parser.add_argument("--retrain", action="store_true", help="Train models from scratch on NOAA AWS Zarr archives")
    parser.add_argument("--days", type=int, default=365, help="Historical training depth in days (default: 365)")
    parser.add_argument(
        "--train-init-step",
        type=int,
        default=12,
        choices=[6, 12, 24],
        help="Init cycle spacing (hours) for older training runs beyond replay_days (default: 12 -> 00Z/12Z)",
    )
    parser.add_argument("--replay-days", type=int, default=14, help="Full-hourly 6h-cycle historical replay window (days)")
    parser.add_argument("--lead-stride", type=int, default=3, help="Lead-hour stride for older training cycles")
    parser.add_argument("--no-upper-air", action="store_true", help="Skip virtual pressure-level pull (default fast path)")
    parser.add_argument("--upper-air", action="store_true", help="Opt-in to virtual pressure-level pull (slow without cache)")
    args = parser.parse_args()

    stations = json.loads(Path("config/stations.json").read_text(encoding="utf-8"))
    stids = [s["id"] for s in stations]
    models_to_run = ["hrrr", "gfs"] if args.models == "both" else [args.models]
    include_pl = bool(args.upper_air and not args.no_upper_air)

    missing_bundles = any(not (Path("models") / f"gust_mos_{m}.joblib").exists() for m in models_to_run)
    do_train = bool(args.retrain or missing_bundles)

    print(
        f"[PIPELINE] Stations={stids} | Models={models_to_run} | Retrain={do_train} "
        f"| Days={args.days} | TrainInitStep={args.train_init_step}h | ReplayDays={args.replay_days} "
        f"| LeadStride={args.lead_stride}h | UpperAir={include_pl}",
        flush=True,
    )

    hist_nwp_by_model: dict[str, pd.DataFrame] = {}
    if do_train:
        train_days = max(int(args.days), int(args.replay_days) + 2)
        hist_obs = fetch_historical_obs(stids, days_back=train_days + 2, chunk_days=14)
        for m in models_to_run:
            nwp_hist = fetch_historical_nwp(
                stations=stations,
                model_key=m,
                days_back=train_days,
                train_init_step_hours=int(args.train_init_step),
                lead_stride_hours=int(args.lead_stride),
                recent_full_hourly_days=int(args.replay_days),
                include_upper_air=include_pl,
            )
            hist_nwp_by_model[m] = nwp_hist
            train_mos_model(hist_obs, nwp_hist, stations, model_key=m, model_dir="models")
    else:
        # Lightweight cron refresh: pull only the recent 14-day replay window at 6h/1h resolution
        rep_days = max(2, int(args.replay_days))
        hist_obs = fetch_historical_obs(stids, days_back=rep_days + 2, chunk_days=14)
        for m in models_to_run:
            hist_nwp_by_model[m] = fetch_historical_nwp(
                stations=stations,
                model_key=m,
                days_back=rep_days,
                train_init_step_hours=6,
                lead_stride_hours=1,
                recent_full_hourly_days=rep_days,
                include_upper_air=include_pl,
            )

    recent_obs = fetch_recent_obs(stids, lookback_hours=36)
    live_forecasts: dict[str, pd.DataFrame] = {}
    run_metadata: dict[str, dict] = {}
    for m in models_to_run:
        fc_df, meta = fetch_live_nwp(stations, model_key=m, include_upper_air=include_pl)
        live_forecasts[m] = fc_df
        run_metadata[m] = meta

    export_web_data(
        stations=stations,
        live_forecasts=live_forecasts,
        run_metadata=run_metadata,
        recent_obs_df=recent_obs,
        hist_obs_df=hist_obs,
        hist_nwp_by_model=hist_nwp_by_model,
        replay_days=int(args.replay_days),
        model_dir="models",
        out_dir="docs/data",
    )
    elapsed_m = (time.monotonic() - t_start) / 60.0
    print(f"[PIPELINE] Run completed cleanly in {elapsed_m:.1f} min.", flush=True)


if __name__ == "__main__":
    main()