import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data import (
    CACHE_SCHEMA_VERSION,
    HUMPHREYS_CREST_M,
    MODEL_SPECS,
    SOUNDING_LEVELS_M,
    fetch_live_bufkit,
    fetch_live_bufkit_profiles,
    fetch_live_model,
    fetch_recent_obs,
    join_bufkit,
    sync_bufkit,
    sync_bufkit_profiles,
    sync_nwp,
    sync_obs,
)
from model import TARGET_DEFS, build_features, predict_bundle, train_all_targets

EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def _ts_to_ms(series: pd.Series) -> np.ndarray:
    ts = pd.to_datetime(series, utc=True, errors="coerce")
    return ((ts - EPOCH).dt.total_seconds().to_numpy(dtype=np.float64) * 1000.0).astype(np.int64)


def _format_raw_label(model_key: str, feat_df: pd.DataFrame) -> str:
    m = model_key.upper()
    if feat_df is not None and not feat_df.empty and "raw_gust_source" in feat_df.columns:
        modes = feat_df["raw_gust_source"].dropna().mode()
        if not modes.empty:
            src = str(modes.iloc[0])
            if src == "zarr_gust":
                return f"Raw {m} Surface Gust"
            if src == "bufkit_gust":
                return f"Raw {m} Gust (BUFKIT)"
            return f"Raw {m} 10m Wind"
    return MODEL_SPECS[model_key]["raw_gust_label"]


def _extract_wdir_series(feat_df: pd.DataFrame, model_key: str) -> np.ndarray:
    """Prefer 3850m crest wind direction on GFS (falling back to 10m), and 10m on HRRR."""
    d10 = pd.to_numeric(feat_df.get("nwp_dir_10m", np.nan), errors="coerce").to_numpy(dtype=float)
    d38 = pd.to_numeric(feat_df.get("snd_wdir_3850m_deg", np.nan), errors="coerce").to_numpy(dtype=float)
    if model_key == "gfs":
        return np.where(np.isfinite(d38), d38, d10)
    return np.where(np.isfinite(d10), d10, d38)


def _round_list(arr: np.ndarray, decimals: int = 1) -> list[float | None]:
    out: list[float | None] = []
    for v in arr:
        out.append(round(float(v), decimals) if np.isfinite(v) else None)
    return out


def _prepare_model_history(
    model_key: str,
    stations: list[dict],
    nwp_days: int,
    train_init_step: int,
    lead_stride: int,
    replay_days: int,
    retention_cutoff: pd.Timestamp,
    force_refresh: bool,
    bufkit_workers: int,
) -> pd.DataFrame:
    nwp_df = sync_nwp(
        stations=stations,
        model_key=model_key,
        days=nwp_days,
        train_init_step_hours=train_init_step,
        lead_stride_hours=lead_stride,
        replay_days=replay_days,
        force_refresh=force_refresh,
    )
    if nwp_df.empty:
        return nwp_df

    target_inits = sorted(pd.to_datetime(nwp_df["init_time_utc"], utc=True).dropna().unique())
    bk_df = sync_bufkit(
        model_key=model_key,
        target_inits=target_inits,
        retention_cutoff_utc=retention_cutoff,
        force_refresh=force_refresh,
        max_workers=bufkit_workers,
    )
    return join_bufkit(nwp_df, bk_df, model_key=model_key, is_live=False)


def _score_live_payload(
    fc_df: pd.DataFrame,
    stations: list[dict],
    bundle: dict[str, Any],
    recent_obs: pd.DataFrame,
    model_key: str,
    target_keys: list[str],
) -> tuple[dict[str, dict[str, Any]], str]:
    feat_df = build_features(fc_df, stations, obs_df=recent_obs, is_live=True)
    raw_label = _format_raw_label(model_key, feat_df)
    wdir_all = _extract_wdir_series(feat_df, model_key)

    preds_by_target: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tk in target_keys:
        if tk in (bundle.get("targets") or {}):
            preds_by_target[tk] = predict_bundle(bundle, feat_df, tk)

    by_sid: dict[str, dict[str, Any]] = {}
    for st in stations:
        sid = st["id"]
        mask = (feat_df["station_id"] == sid).to_numpy()
        sub = feat_df.loc[mask].sort_values("valid_time_utc")
        if sub.empty:
            continue
        idx = sub.index.to_numpy()
        pos = feat_df.index.get_indexer(idx)

        t_block: dict[str, dict[str, list[float | None]]] = {}
        for tk, (p50, p10, p90) in preds_by_target.items():
            t_block[tk] = {
                "mos": _round_list(p50[pos], 1),
                "q10": _round_list(p10[pos], 1),
                "q90": _round_list(p90[pos], 1),
            }

        by_sid[sid] = {
            "raw_gust_label": raw_label,
            "valid_utc": [pd.Timestamp(t).isoformat() for t in sub["valid_time_utc"]],
            "lead_hours": [int(round(float(h))) for h in sub["lead_hours"]],
            "raw": _round_list(sub["nwp_gust_10m"].to_numpy(dtype=float), 1),
            "wdir": _round_list(wdir_all[pos], 0),
            "targets": t_block,
        }
    return by_sid, raw_label


def _score_replay_payload(
    hist_nwp: pd.DataFrame,
    stations: list[dict],
    bundle: dict[str, Any],
    full_obs: pd.DataFrame,
    replay_cutoff: pd.Timestamp,
    model_key: str,
    target_keys: list[str],
) -> tuple[dict[str, dict[str, Any]], str]:
    fallback_lbl = MODEL_SPECS[model_key]["raw_gust_label"]
    if hist_nwp is None or hist_nwp.empty:
        return {}, fallback_lbl

    sub_nwp = hist_nwp[hist_nwp["init_time_utc"] >= replay_cutoff].copy()
    if sub_nwp.empty:
        return {}, fallback_lbl

    counts = sub_nwp.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("count")
    sub_nwp = sub_nwp[counts >= 12].copy()
    if sub_nwp.empty:
        return {}, fallback_lbl

    feat_df = build_features(sub_nwp, stations, obs_df=full_obs, is_live=False)
    raw_label = _format_raw_label(model_key, feat_df)
    wdir_all = _extract_wdir_series(feat_df, model_key)
    init_ms_all = _ts_to_ms(feat_df["init_time_utc"])

    preds_by_target: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for tk in target_keys:
        if tk in (bundle.get("targets") or {}):
            preds_by_target[tk] = predict_bundle(bundle, feat_df, tk)

    by_sid: dict[str, dict[str, Any]] = {st["id"]: {} for st in stations}
    feat_df["_init_ms"] = init_ms_all
    feat_df["_pos"] = np.arange(len(feat_df))

    for (sid, init_ms), grp in feat_df.groupby(["station_id", "_init_ms"], sort=False):
        grp_s = grp.sort_values("lead_hours")
        pos = grp_s["_pos"].to_numpy()
        leads = [int(round(float(h))) for h in grp_s["lead_hours"]]
        raw = _round_list(grp_s["nwp_gust_10m"].to_numpy(dtype=float), 1)
        wdir = _round_list(wdir_all[pos], 0)

        t_block: dict[str, list[list[float | None]]] = {}
        for tk, (p50, p10, p90) in preds_by_target.items():
            t_block[tk] = [
                [
                    round(float(p50[i]), 1) if np.isfinite(p50[i]) else None,
                    round(float(p10[i]), 1) if np.isfinite(p10[i]) else None,
                    round(float(p90[i]), 1) if np.isfinite(p90[i]) else None,
                ]
                for i in pos
            ]

        by_sid[str(sid)][str(int(init_ms))] = {
            "leads": leads,
            "raw": raw,
            "wdir": wdir,
            "targets": t_block,
        }

    return by_sid, raw_label


def _build_sounding_live_map(prof_df: pd.DataFrame) -> dict[str, Any]:
    if prof_df is None or prof_df.empty:
        return {}
    df = prof_df.sort_values("valid_time_utc").drop_duplicates(subset=["valid_time_utc"], keep="last")
    v_ms = _ts_to_ms(df["valid_time_utc"])
    out: dict[str, Any] = {}
    for ms, js in zip(v_ms, df["profile_json"]):
        try:
            out[str(int(ms))] = json.loads(js)
        except Exception:
            continue
    return out


def _build_sounding_replay_map(prof_df: pd.DataFrame, replay_cutoff: pd.Timestamp) -> dict[str, dict[str, Any]]:
    if prof_df is None or prof_df.empty:
        return {}
    df = prof_df.copy()
    df["init_time_utc"] = pd.to_datetime(df["init_time_utc"], utc=True, errors="coerce")
    df = df[df["init_time_utc"] >= replay_cutoff].sort_values(["init_time_utc", "lead_hours"])
    if df.empty:
        return {}

    init_ms = _ts_to_ms(df["init_time_utc"])
    df["_init_ms"] = init_ms
    inits_out: dict[str, dict[str, Any]] = {}
    for ims, grp in df.groupby("_init_ms", sort=False):
        lead_map: dict[str, Any] = {}
        for lh, js in zip(grp["lead_hours"], grp["profile_json"]):
            try:
                lead_map[str(int(round(float(lh))))] = json.loads(js)
            except Exception:
                continue
        if lead_map:
            inits_out[str(int(ims))] = lead_map
    return inits_out


def export_all(
    stations: list[dict],
    live_forecasts: dict[str, pd.DataFrame],
    run_metadata: dict[str, dict[str, Any]],
    recent_obs: pd.DataFrame,
    hist_obs: pd.DataFrame,
    hist_nwp_by_model: dict[str, pd.DataFrame],
    live_profiles_by_model: dict[str, pd.DataFrame],
    replay_profiles_by_model: dict[str, pd.DataFrame],
    replay_days: int,
    model_dir: str = "models",
    out_dir: str = "docs/data",
) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for old_f in out_root.glob("*.json"):
        old_f.unlink()

    now_utc = datetime.now(timezone.utc)
    updated_iso = now_utc.isoformat()
    replay_cutoff = pd.Timestamp(now_utc - timedelta(days=max(2, int(replay_days))))
    target_keys = list(TARGET_DEFS.keys())

    obs_parts = [d for d in (hist_obs, recent_obs) if d is not None and not d.empty]
    full_obs = (
        pd.concat(obs_parts, ignore_index=True)
        .dropna(subset=["obs_time_utc", "obs_gust_mph"])
        .drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last")
        .sort_values(["station_id", "obs_time_utc"])
        .reset_index(drop=True)
        if obs_parts
        else pd.DataFrame()
    )

    enriched_meta: dict[str, dict[str, Any]] = {k: dict(v) for k, v in run_metadata.items()}
    live_scored: dict[str, dict[str, dict[str, Any]]] = {}
    replay_scored: dict[str, dict[str, dict[str, Any]]] = {}
    replay_raw_labels: dict[str, str] = {}

    for mk in ("hrrr", "gfs"):
        b_path = Path(model_dir) / f"gust_mos_{mk}.joblib"
        if not b_path.exists():
            continue
        bundle = joblib.load(b_path)

        fc_df = live_forecasts.get(mk)
        if fc_df is not None and not fc_df.empty:
            by_sid, r_lbl = _score_live_payload(fc_df, stations, bundle, recent_obs, mk, target_keys)
            live_scored[mk] = by_sid
            if mk in enriched_meta:
                enriched_meta[mk]["raw_gust_label"] = r_lbl

        h_nwp = hist_nwp_by_model.get(mk)
        if h_nwp is not None and not h_nwp.empty:
            rep_sid, rep_lbl = _score_replay_payload(h_nwp, stations, bundle, full_obs, replay_cutoff, mk, target_keys)
            replay_scored[mk] = rep_sid
            replay_raw_labels[mk] = rep_lbl

    default_mk = "hrrr" if live_scored.get("hrrr") else "gfs"
    snd_live_models = {
        mk: {"by_valid_ms": _build_sounding_live_map(live_profiles_by_model.get(mk))}
        for mk in ("hrrr", "gfs")
    }
    snd_replay_models = {
        mk: {"inits": _build_sounding_replay_map(replay_profiles_by_model.get(mk), replay_cutoff)}
        for mk in ("hrrr", "gfs")
    }

    index_stations: list[dict[str, Any]] = []
    for st in stations:
        sid = st["id"]

        live_obs_pts = []
        if recent_obs is not None and not recent_obs.empty:
            st_o = recent_obs[recent_obs["station_id"] == sid].sort_values("obs_time_utc")
            live_obs_pts = [
                {
                    "timestamp_utc": pd.Timestamp(r.obs_time_utc).isoformat(),
                    "obs_gust_mph": round(float(r.obs_gust_mph), 1),
                    "wind_speed_mph": round(float(r.obs_speed_mph), 1) if pd.notna(r.obs_speed_mph) else None,
                }
                for r in st_o.itertuples(index=False)
            ]

        models_live = {mk: live_scored[mk][sid] for mk in ("hrrr", "gfs") if sid in live_scored.get(mk, {})}
        active_m = models_live.get(default_mk) or next(iter(models_live.values()), None)
        pri_series = (active_m.get("targets", {}).get("roll3h", {}).get("mos") if active_m else None) or []
        valid_pri = [v for v in pri_series if v is not None]

        latest_obs = live_obs_pts[-1]["obs_gust_mph"] if live_obs_pts else None
        peak_fc = max(valid_pri) if valid_pri else None

        live_payload = {
            "station_id": sid,
            "name": st["name"],
            "lat": st["lat"],
            "lon": st["lon"],
            "elevation_m": st["elevation_m"],
            "network_group": st.get("network_group", "OTHER"),
            "station_role": st.get("station_role", "primary"),
            "default_model_key": default_mk,
            "model_updated_utc": updated_iso,
            "model_runs": enriched_meta,
            "subhourly_obs": live_obs_pts,
            "models": models_live,
        }
        (out_root / f"{sid}.json").write_text(json.dumps(live_payload, separators=(",", ":")), encoding="utf-8")

        # 14-day replay payload
        rep_obs_pts = []
        if not full_obs.empty:
            o_cut = replay_cutoff - pd.Timedelta(hours=18)
            st_ro = full_obs[(full_obs["station_id"] == sid) & (full_obs["obs_time_utc"] >= o_cut)].sort_values("obs_time_utc")
            if not st_ro.empty:
                oms = _ts_to_ms(st_ro["obs_time_utc"])
                og = np.round(st_ro["obs_gust_mph"].to_numpy(dtype=float), 1)
                rep_obs_pts = [[int(t), float(g)] for t, g in zip(oms, og)]

        replay_payload = {
            "station_id": sid,
            "replay_days": int(replay_days),
            "generated_utc": updated_iso,
            "obs": rep_obs_pts,
            "models": {
                mk: {
                    "horizon_hours": MODEL_SPECS[mk]["max_lead_hours"],
                    "raw_gust_label": replay_raw_labels.get(mk, MODEL_SPECS[mk]["raw_gust_label"]),
                    "inits": replay_scored.get(mk, {}).get(sid, {}),
                }
                for mk in ("hrrr", "gfs")
            },
        }
        (out_root / f"{sid}_replay.json").write_text(json.dumps(replay_payload, separators=(",", ":")), encoding="utf-8")

        # Lazy-loaded 26-level BUFKIT sounding payloads
        snd_base = {
            "station_id": sid,
            "station_elev_m": st["elevation_m"],
            "crest_elev_m": HUMPHREYS_CREST_M,
            "levels_m": SOUNDING_LEVELS_M,
            "generated_utc": updated_iso,
        }
        (out_root / f"{sid}_soundings_live.json").write_text(
            json.dumps({**snd_base, "models": snd_live_models}, separators=(",", ":")),
            encoding="utf-8",
        )
        (out_root / f"{sid}_soundings_replay.json").write_text(
            json.dumps({**snd_base, "models": snd_replay_models}, separators=(",", ":")),
            encoding="utf-8",
        )

        index_stations.append({
            "station_id": sid,
            "name": st["name"],
            "elevation_m": st["elevation_m"],
            "network_group": st.get("network_group", "OTHER"),
            "station_role": st.get("station_role", "primary"),
            "latest_obs_gust_mph": latest_obs,
            "peak_forecast_gust_mph": peak_fc,
            "model_updated_utc": updated_iso,
        })

    index_payload = {
        "model_updated_utc": updated_iso,
        "default_model_key": default_mk,
        "available_targets": [{"key": k, "label": TARGET_DEFS[k]["label"]} for k in target_keys],
        "model_runs": enriched_meta,
        "stations": index_stations,
    }
    (out_root / "stations_index.json").write_text(json.dumps(index_payload, indent=2), encoding="utf-8")
    print(f"[EXPORT] Wrote live, replay, and 26-level sounding JSONs for {len(stations)} station(s) to {out_root}.", flush=True)


def main() -> None:
    t0 = time.monotonic()
    parser = argparse.ArgumentParser(description="Northern Arizona Wind Gust MOS Pipeline (48h HRRR + GFS)")
    parser.add_argument("--models", default="both", choices=["both", "hrrr", "gfs"])
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--days", type=int, default=730)
    parser.add_argument("--train-init-step", type=int, default=12, choices=[6, 12, 24])
    parser.add_argument("--lead-stride", type=int, default=3)
    parser.add_argument("--replay-days", type=int, default=14)
    parser.add_argument("--force-refresh-cache", action="store_true")
    parser.add_argument("--dev-skip-live", action="store_true")
    args, _unknown = parser.parse_known_args()

    stations = json.loads(Path("config/stations.json").read_text(encoding="utf-8"))
    models_to_run = ["hrrr", "gfs"] if args.models == "both" else [args.models]
    missing_bundles = any(not (Path("models") / f"gust_mos_{m}.joblib").exists() for m in models_to_run)
    do_train = bool(args.retrain or missing_bundles)

    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    retention_cutoff = now_utc - pd.Timedelta(days=max(int(args.days) + 7, 740))

    print(
        f"[RUN] Schema={CACHE_SCHEMA_VERSION} | Stations={[s['id'] for s in stations]} | Models={models_to_run} "
        f"| Targets={list(TARGET_DEFS.keys())} | Retrain={do_train} | Days={args.days} | ReplayDays={args.replay_days}",
        flush=True,
    )

    # 1. Observations
    obs_days = max(int(args.days), int(args.replay_days) + 2) + 2 if do_train else max(2, int(args.replay_days)) + 2
    hist_obs = sync_obs(stations, days=obs_days, force_refresh=args.force_refresh_cache)

    # 2. Historical NWP + 48h-only BUFKIT soundings
    nwp_days = max(int(args.days), int(args.replay_days) + 2) if do_train else max(2, int(args.replay_days))
    eff_init_step = int(args.train_init_step) if do_train else 6
    eff_stride = int(args.lead_stride) if do_train else 1
    eff_replay = int(args.replay_days) if do_train else nwp_days

    hist_nwp_by_model: dict[str, pd.DataFrame] = {}
    if len(models_to_run) > 1:
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {
                m: pool.submit(
                    _prepare_model_history,
                    m,
                    stations,
                    nwp_days,
                    eff_init_step,
                    eff_stride,
                    eff_replay,
                    retention_cutoff,
                    args.force_refresh_cache,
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
            nwp_days,
            eff_init_step,
            eff_stride,
            eff_replay,
            retention_cutoff,
            args.force_refresh_cache,
            6,
        )

    # 3. Train roll3h + subhourly MOS bundles & update models/eval_report.json
    if do_train:
        report_path = Path("models/eval_report.json")
        eval_report: dict[str, Any] = {}
        if report_path.exists():
            try:
                eval_report = json.loads(report_path.read_text(encoding="utf-8"))
            except Exception:
                eval_report = {}

        eval_report["generated_utc"] = datetime.now(timezone.utc).isoformat()
        eval_report["version"] = "v14_hrrr48_clean"
        eval_report.setdefault("models", {})

        for m in models_to_run:
            _, rep = train_all_targets(hist_obs, hist_nwp_by_model[m], stations, model_key=m, model_dir="models")
            eval_report["models"][m] = rep

        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(eval_report, indent=2), encoding="utf-8")
        print(f"[TRAIN] Saved evaluation summary -> {report_path}", flush=True)

    if args.dev_skip_live:
        print(f"[RUN] DevSkipLive=True. Completed in {(time.monotonic() - t0) / 60.0:.1f} min.", flush=True)
        return

    # 4. Live forecasts, 48h-only BUFKIT live & 14d replay profiles, and dashboard export
    recent_obs = fetch_recent_obs(stations, lookback_hours=36)
    live_forecasts: dict[str, pd.DataFrame] = {}
    run_metadata: dict[str, dict[str, Any]] = {}
    live_profiles_by_model: dict[str, pd.DataFrame] = {}
    replay_profiles_by_model: dict[str, pd.DataFrame] = {}
    replay_cutoff = now_utc - pd.Timedelta(days=max(2, int(args.replay_days)))

    for m in models_to_run:
        fc_df, meta = fetch_live_model(stations, model_key=m)
        live_init = pd.Timestamp(meta["run_init_utc"])

        bk_live = fetch_live_bufkit(m, live_init)
        if not bk_live.empty:
            fc_df = join_bufkit(fc_df, bk_live, model_key=m, is_live=True)
            meta["bufkit_matched"] = bool(
                "snd_wspd_3850m" in fc_df.columns and float(fc_df["snd_wspd_3850m"].notna().mean()) >= 0.50
            )
        else:
            fc_df["has_bufkit_sounding"] = 0.0
            meta["bufkit_matched"] = False

        live_forecasts[m] = fc_df
        run_metadata[m] = meta
        live_profiles_by_model[m] = fetch_live_bufkit_profiles(m, live_init)

        h_nwp = hist_nwp_by_model.get(m)
        if h_nwp is not None and not h_nwp.empty:
            rep_inits = sorted(
                pd.to_datetime(h_nwp.loc[h_nwp["init_time_utc"] >= replay_cutoff, "init_time_utc"], utc=True)
                .dropna()
                .unique()
            )
            replay_profiles_by_model[m] = sync_bufkit_profiles(
                model_key=m,
                target_inits=rep_inits,
                retention_cutoff_utc=replay_cutoff - pd.Timedelta(days=2),
                force_refresh=args.force_refresh_cache,
                max_workers=6,
            )

    export_all(
        stations=stations,
        live_forecasts=live_forecasts,
        run_metadata=run_metadata,
        recent_obs=recent_obs,
        hist_obs=hist_obs,
        hist_nwp_by_model=hist_nwp_by_model,
        live_profiles_by_model=live_profiles_by_model,
        replay_profiles_by_model=replay_profiles_by_model,
        replay_days=int(args.replay_days),
        model_dir="models",
        out_dir="docs/data",
    )
    print(f"[RUN] Pipeline finished in {(time.monotonic() - t0) / 60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()
