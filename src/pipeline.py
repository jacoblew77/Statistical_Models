import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
import pandas as pd

from cache_utils import CACHE_SCHEMA_VERSION, load_cached_df, merge_and_trim_df, save_cached_df
from export_web import export_web_data
from fetch_bufkit import fetch_bufkit_for_inits, join_bufkit_to_nwp
from fetch_nwp import MODEL_SPECS, fetch_historical_nwp, fetch_live_nwp
from fetch_obs import fetch_historical_obs, fetch_recent_obs
from train import train_mos_model


def _fetch_and_cache_bufkit_history(
    model_key: str,
    nwp_df: pd.DataFrame,
    retention_cutoff_utc: pd.Timestamp,
    force_refresh: bool,
    max_workers: int,
) -> pd.DataFrame:
    """
    Incrementally fetch missing `KFLG` BUFKIT sounding cycles (v5 slab-inversion + 4-quadrant schema)
    and persist to `cache/bufkit_{model_key}_v5.parquet`, leaving Zarr/Obs caches untouched.
    """
    cache_name = f"bufkit_{model_key}_v5"
    bk_cache = load_cached_df(cache_name, force_refresh=force_refresh)

    target_inits = sorted(pd.to_datetime(nwp_df["init_time_utc"], utc=True).dropna().unique())
    if not target_inits:
        return bk_cache

    if not bk_cache.empty and "init_time_utc" in bk_cache.columns:
        cached_inits = set(pd.to_datetime(bk_cache["init_time_utc"], utc=True).dropna().unique())
        bk_min = min(cached_inits)
        bk_max = max(cached_inits)
        missing_inits = [
            ts
            for ts in target_inits
            if ts not in cached_inits
            and (ts >= bk_max - pd.Timedelta(hours=12) or ts <= bk_min - pd.Timedelta(hours=12))
        ]
    else:
        missing_inits = target_inits

    if not missing_inits and not bk_cache.empty:
        print(
            f"[{model_key.upper()}_BUFKIT_HIST] 100% cache hit: {len(bk_cache):,} sounding-hours across "
            f"{bk_cache['init_time_utc'].nunique()} cycles (0 downloads).",
            flush=True,
        )
        return bk_cache

    new_bk = fetch_bufkit_for_inits(
        model_key=model_key,
        init_times_utc=missing_inits,
        max_lead_hours=float(MODEL_SPECS[model_key]["max_lead_hours"]),
        max_workers=max_workers,
        allow_live_fallbacks=False,
        label="HIST",
    )
    merged_bk = merge_and_trim_df(
        bk_cache,
        [new_bk] if not new_bk.empty else [],
        key_cols=["init_time_utc", "lead_hours"],
        time_col="init_time_utc",
        cutoff_utc=retention_cutoff_utc,
        sort_cols=["init_time_utc", "lead_hours"],
    )
    if not merged_bk.empty and not new_bk.empty:
        save_cached_df(cache_name, merged_bk)
    return merged_bk


def _prepare_model_history(
    model_key: str,
    stations: list[dict],
    fetch_days: int,
    train_init_step: int,
    lead_stride: int,
    replay_days: int,
    include_pl: bool,
    force_refresh: bool,
    retention_cutoff_utc: pd.Timestamp,
    bufkit_workers: int,
) -> pd.DataFrame:
    """Load/delta-fetch NWP core Zarr + KFLG BUFKIT soundings, persist full cache, and return joined table."""
    nwp_cache_name = f"{model_key}_hist"
    nwp_cache = load_cached_df(nwp_cache_name, force_refresh=force_refresh)

    nwp_window = fetch_historical_nwp(
        stations=stations,
        model_key=model_key,
        days_back=fetch_days,
        train_init_step_hours=train_init_step,
        lead_stride_hours=lead_stride,
        recent_full_hourly_days=replay_days,
        include_upper_air=include_pl,
        cached_df=nwp_cache,
    )

    full_nwp_cache = merge_and_trim_df(
        nwp_cache,
        [nwp_window],
        key_cols=["station_id", "init_time_utc", "lead_hours"],
        time_col="init_time_utc",
        cutoff_utc=retention_cutoff_utc,
        sort_cols=["station_id", "init_time_utc", "lead_hours"],
    )
    save_cached_df(nwp_cache_name, full_nwp_cache)

    bk_df = _fetch_and_cache_bufkit_history(
        model_key=model_key,
        nwp_df=nwp_window,
        retention_cutoff_utc=retention_cutoff_utc,
        force_refresh=force_refresh,
        max_workers=bufkit_workers,
    )
    return join_bufkit_to_nwp(nwp_window, bk_df, model_key=model_key, is_live=False)


def main() -> None:
    t_start = time.monotonic()
    parser = argparse.ArgumentParser(description="Northern Arizona Wind Gust MOS Pipeline (NOAA AWS Zarr + BUFKIT)")
    parser.add_argument("--models", default="both", choices=["both", "hrrr", "gfs"])
    parser.add_argument("--retrain", action="store_true", help="Train models from scratch on NOAA AWS Zarr + BUFKIT")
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
    parser.add_argument("--upper-air", action="store_true", help="Opt-in to virtual pressure-level pull (slow)")
    parser.add_argument("--force-refresh-cache", action="store_true", help="Ignore restored Parquet cache and rebuild")
    parser.add_argument(
        "--dev-skip-live",
        action="store_true",
        help="Skip live forecast fetch & dashboard replay export for fast ~2-3 min modeling runs",
    )
    args = parser.parse_args()

    stations = json.loads(Path("config/stations.json").read_text(encoding="utf-8"))
    stids = [s["id"] for s in stations]
    models_to_run = ["hrrr", "gfs"] if args.models == "both" else [args.models]
    include_pl = bool(args.upper_air and not args.no_upper_air)

    missing_bundles = any(not (Path("models") / f"gust_mos_{m}.joblib").exists() for m in models_to_run)
    do_train = bool(args.retrain or missing_bundles)

    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    retention_days = max(int(args.days) + 5, 370)
    retention_cutoff_utc = now_utc - pd.Timedelta(days=retention_days)

    print(
        f"[PIPELINE] Schema={CACHE_SCHEMA_VERSION} | Stations={stids} | Models={models_to_run} | Retrain={do_train} "
        f"| Days={args.days} | TrainInitStep={args.train_init_step}h | ReplayDays={args.replay_days} "
        f"| LeadStride={args.lead_stride}h | UpperAir={include_pl} "
        f"| ForceRefreshCache={args.force_refresh_cache} | DevSkipLive={args.dev_skip_live}",
        flush=True,
    )

    # 1. Incremental cached Synoptic observations
    obs_cache = load_cached_df("obs_hist", force_refresh=args.force_refresh_cache)
    obs_fetch_days = max(int(args.days), int(args.replay_days) + 2) + 2 if do_train else max(2, int(args.replay_days)) + 2
    hist_obs = fetch_historical_obs(
        stids,
        days_back=obs_fetch_days,
        chunk_days=14,
        cached_df=obs_cache,
    )
    full_obs_cache = merge_and_trim_df(
        obs_cache,
        [hist_obs],
        key_cols=["station_id", "obs_time_utc"],
        time_col="obs_time_utc",
        cutoff_utc=retention_cutoff_utc,
        sort_cols=["station_id", "obs_time_utc"],
    )
    save_cached_df("obs_hist", full_obs_cache)

    # 2. Incremental cached NWP + BUFKIT history (parallelized across HRRR & GFS when running both)
    nwp_fetch_days = max(int(args.days), int(args.replay_days) + 2) if do_train else max(2, int(args.replay_days))
    eff_init_step = int(args.train_init_step) if do_train else 6
    eff_stride = int(args.lead_stride) if do_train else 1
    eff_replay = int(args.replay_days) if do_train else nwp_fetch_days

    hist_nwp_by_model: dict[str, pd.DataFrame] = {}
    if len(models_to_run) > 1:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {
                m: pool.submit(
                    _prepare_model_history,
                    m,
                    stations,
                    nwp_fetch_days,
                    eff_init_step,
                    eff_stride,
                    eff_replay,
                    include_pl,
                    bool(args.force_refresh_cache),
                    retention_cutoff_utc,
                    4,
                )
                for m in models_to_run
            }
            for m in models_to_run:
                hist_nwp_by_model[m] = futs[m].result()
    else:
        m = models_to_run[0]
        hist_nwp_by_model[m] = _prepare_model_history(
            m,
            stations,
            nwp_fetch_days,
            eff_init_step,
            eff_stride,
            eff_replay,
            include_pl,
            bool(args.force_refresh_cache),
            retention_cutoff_utc,
            6,
        )

    # 3. Train per-station MOS bundles
    if do_train:
        for m in models_to_run:
            train_mos_model(hist_obs, hist_nwp_by_model[m], stations, model_key=m, model_dir="models")

    # 4. Operational live forecasts + authentic replay web export (skippable for rapid dev runs)
    if args.dev_skip_live:
        elapsed_m = (time.monotonic() - t_start) / 60.0
        print(
            f"[PIPELINE] DevSkipLive=True: skipped live forecast & dashboard export. "
            f"Run completed cleanly in {elapsed_m:.1f} min.",
            flush=True,
        )
        return

    recent_obs = fetch_recent_obs(stids, lookback_hours=36)
    live_forecasts: dict[str, pd.DataFrame] = {}
    run_metadata: dict[str, dict] = {}
    for m in models_to_run:
        fc_df, meta = fetch_live_nwp(stations, model_key=m, include_upper_air=include_pl)
        live_init_ts = pd.Timestamp(meta["run_init_utc"])
        bk_live = fetch_bufkit_for_inits(
            model_key=m,
            init_times_utc=[live_init_ts],
            max_lead_hours=float(MODEL_SPECS[m]["max_lead_hours"]),
            max_workers=1,
            allow_live_fallbacks=True,
            label="LIVE",
        )
        if not bk_live.empty:
            fc_df = join_bufkit_to_nwp(fc_df, bk_live, model_key=m, is_live=True)
            meta["bufkit_matched"] = bool(
                "snd_wspd_3850m" in fc_df.columns and float(fc_df["snd_wspd_3850m"].notna().mean()) >= 0.50
            )
        else:
            meta["bufkit_matched"] = False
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