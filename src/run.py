import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from data import (
    HUMPHREYS_CREST_M,
    KFLG_ELEV_M,
    SOUNDING_LEVELS_M,
    fetch_live_bufkit_profiles,
    fetch_live_model,
    fetch_recent_obs,
    sync_bufkit_profiles,
    sync_historical_obs,
    sync_model_history,
)
from model import (
    BUNDLE_VERSION,
    TARGET_SPECS,
    build_features,
    build_target_obs_table,
    predict_multi_target,
    train_multi_target_mos,
)

REPLAY_HORIZONS = {"hrrr": 48, "gfs": 120}


def _bundle_covers_stations(bundle_path: Path, station_ids: list[str], target_keys: list[str]) -> bool:
    """Verify saved model bundle matches active schema version and contains trained artifacts for every station."""
    if not bundle_path.exists():
        return False
    try:
        bundle = joblib.load(bundle_path)
        if bundle.get("version") != BUNDLE_VERSION:
            return False
        t_map = bundle.get("targets") or {}
        for tk in target_keys:
            st_map = t_map.get(tk) or {}
            if not all(sid in st_map for sid in station_ids):
                return False
        return True
    except Exception:
        return False


def _load_station_eval_metrics(model_dir: str, stations: list[dict], target_keys: list[str]) -> dict[str, dict]:
    """Extract compact per-station holdout metrics from `eval_report.json` for dashboard display."""
    out: dict[str, dict] = {s["id"]: {} for s in stations}
    rep_path = Path(model_dir) / "eval_report.json"
    if not rep_path.exists():
        return out
    try:
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        models_rep = rep.get("models") or {}
        for mk, m_block in models_rep.items():
            t_blocks = (m_block or {}).get("targets") or {}
            for tk in target_keys:
                st_blocks = (t_blocks.get(tk) or {}).get("stations") or {}
                for st in stations:
                    sid = st["id"]
                    m_st = (st_blocks.get(sid) or {}).get("metrics")
                    if m_st:
                        out[sid].setdefault(mk, {})[tk] = {
                            "n_test": m_st.get("n_test"),
                            "overall": m_st.get("overall"),
                            "gust_ge_25": m_st.get("gust_ge_25"),
                            "gust_ge_40": m_st.get("gust_ge_40"),
                            "gust_ge_60": m_st.get("gust_ge_60"),
                        }
    except Exception:
        pass
    return out


def _raw_label(feat_df: pd.DataFrame, model_key: str) -> str:
    m = model_key.upper()
    src = str(feat_df["raw_gust_source"].mode().iloc[0]) if ("raw_gust_source" in feat_df.columns and not feat_df.empty) else ""
    if src == "zarr_gust":
        return f"Raw {m} Surface Gust"
    if src == "bufkit_gust":
        return f"Raw {m} Gust (BUFKIT)"
    return f"Raw {m} 10m Wind"


def _extract_wdir_deg(feat_df: pd.DataFrame, model_key: str) -> np.ndarray:
    """
    Extract meteorological wind direction (0-359 deg FROM which wind blows) for wind barbs.
    Uses direct 3 km `nwp_dir_10m` on HRRR (or valley/ASOS/RWIS sites < 3,000 m), and uses 3,850 m
    BUFKIT crest-level wind direction on coarse 0.25-deg GFS for summit ridges (>= 3,000 m) when available.
    """
    n = len(feat_df)
    if n == 0:
        return np.zeros(0, dtype=int)

    if "nwp_dir_10m" in feat_df.columns:
        d10 = pd.to_numeric(feat_df["nwp_dir_10m"], errors="coerce").fillna(240.0).to_numpy(dtype=float)
    elif "dir_sin" in feat_df.columns and "dir_cos" in feat_df.columns:
        s = pd.to_numeric(feat_df["dir_sin"], errors="coerce").fillna(0.0).to_numpy(dtype=float)
        c = pd.to_numeric(feat_df["dir_cos"], errors="coerce").fillna(1.0).to_numpy(dtype=float)
        d10 = (np.rad2deg(np.arctan2(s, c)) + 360.0) % 360.0
    else:
        d10 = np.full(n, 240.0, dtype=float)

    out_deg = d10.copy()
    if model_key.lower() == "gfs" and {"snd_wdir_3850m_sin", "snd_wdir_3850m_cos", "elev_m"}.issubset(feat_df.columns):
        s38 = pd.to_numeric(feat_df["snd_wdir_3850m_sin"], errors="coerce").to_numpy(dtype=float)
        c38 = pd.to_numeric(feat_df["snd_wdir_3850m_cos"], errors="coerce").to_numpy(dtype=float)
        elev = pd.to_numeric(feat_df["elev_m"], errors="coerce").fillna(2137.0).to_numpy(dtype=float)
        has_bk = (
            pd.to_numeric(feat_df["has_bufkit_sounding"], errors="coerce").fillna(0.0).to_numpy(dtype=float) > 0.5
            if "has_bufkit_sounding" in feat_df.columns
            else np.isfinite(s38) & np.isfinite(c38)
        )
        use_crest = (elev >= 3000.0) & has_bk & np.isfinite(s38) & np.isfinite(c38)
        if np.any(use_crest):
            d38 = (np.rad2deg(np.arctan2(s38, c38)) + 360.0) % 360.0
            out_deg = np.where(use_crest, d38, out_deg)

    return (np.rint(out_deg).astype(int)) % 360


def _pack_live_soundings(live_profiles: dict[str, pd.DataFrame] | None, run_meta: dict[str, dict]) -> dict:
    """Pack live BUFKIT vertical profiles keyed by valid-hour epoch milliseconds."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    out: dict[str, dict] = {}
    for mk in ("hrrr", "gfs"):
        df = (live_profiles or {}).get(mk)
        init_iso = (run_meta.get(mk) or {}).get("run_init_utc")
        by_valid_ms: dict[str, dict] = {}
        if df is not None and not df.empty and "profile_json" in df.columns:
            work = df.dropna(subset=["valid_time_utc", "profile_json"]).sort_values("valid_time_utc")
            vms = ((pd.to_datetime(work["valid_time_utc"], utc=True) - epoch).dt.total_seconds().to_numpy(dtype=np.int64)) * 1000
            for ms, pstr in zip(vms, work["profile_json"]):
                try:
                    by_valid_ms[str(int(ms))] = json.loads(pstr)
                except Exception:
                    continue
        out[mk] = {"init_utc": init_iso, "by_valid_ms": by_valid_ms}
    return out


def _pack_replay_soundings(
    replay_profiles: dict[str, pd.DataFrame] | None,
    replay_scored: dict[str, dict],
) -> dict:
    """Pack 14-day archived BUFKIT vertical profiles keyed by `init_ms -> lead_h`."""
    epoch = pd.Timestamp("1970-01-01", tz="UTC")
    out: dict[str, dict] = {}
    for mk in ("hrrr", "gfs"):
        df = (replay_profiles or {}).get(mk)
        allowed_inits = set()
        for sid_map in (replay_scored.get(mk, {}).get("by_sid") or {}).values():
            allowed_inits.update(sid_map.keys())

        inits_map: dict[str, dict] = {}
        if df is not None and not df.empty and "profile_json" in df.columns:
            work = df.dropna(subset=["init_time_utc", "lead_hours", "profile_json"]).copy()
            ims = ((pd.to_datetime(work["init_time_utc"], utc=True) - epoch).dt.total_seconds().to_numpy(dtype=np.int64)) * 1000
            lhs = np.rint(pd.to_numeric(work["lead_hours"], errors="coerce").fillna(0.0).to_numpy(dtype=float)).astype(int)
            for im_val, lh_val, pstr in zip(ims, lhs, work["profile_json"]):
                ikey = str(int(im_val))
                if allowed_inits and ikey not in allowed_inits:
                    continue
                try:
                    inits_map.setdefault(ikey, {})[str(int(lh_val))] = json.loads(pstr)
                except Exception:
                    continue
        out[mk] = {"inits": inits_map}
    return out


def export_dashboard_json(
    stations: list[dict],
    target_keys: list[str],
    primary_target: str,
    live_nwp: dict[str, pd.DataFrame],
    run_meta: dict[str, dict],
    recent_obs: pd.DataFrame,
    hist_obs: pd.DataFrame,
    hist_nwp: dict[str, pd.DataFrame],
    live_profiles: dict[str, pd.DataFrame] | None = None,
    replay_profiles: dict[str, pd.DataFrame] | None = None,
    replay_days: int = 14,
    model_dir: str = "models",
    out_dir: str = "docs/data",
) -> None:
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    for old_f in out_root.glob("*.json"):
        old_f.unlink()

    now_utc = datetime.now(timezone.utc)
    updated_iso = now_utc.isoformat()
    replay_cut = pd.Timestamp(now_utc - timedelta(days=max(2, int(replay_days))))
    epoch = pd.Timestamp("1970-01-01", tz="UTC")

    full_obs = (
        pd.concat([df for df in (hist_obs, recent_obs) if df is not None and not df.empty], ignore_index=True)
        .dropna(subset=["obs_time_utc", "obs_gust_mph"])
        .drop_duplicates(["station_id", "obs_time_utc"], keep="last")
        .sort_values(["station_id", "obs_time_utc"])
        .reset_index(drop=True)
    )

    avail_targets = [{"key": k, "label": TARGET_SPECS[k]["label"], "window_hours": TARGET_SPECS[k]["window_hours"]} for k in target_keys]
    station_eval_map = _load_station_eval_metrics(model_dir, stations, target_keys)
    live_scored: dict[str, dict] = {}
    replay_scored: dict[str, dict] = {}
    meta_out = {k: dict(v) for k, v in run_meta.items()}

    for mk in ("hrrr", "gfs"):
        b_path = Path(model_dir) / f"gust_mos_{mk}.joblib"
        if not b_path.exists():
            continue
        bundle = joblib.load(b_path)

        # 1. Score live operational trajectory across active target windows for all stations
        ldf = live_nwp.get(mk)
        if ldf is not None and not ldf.empty:
            l_feat = build_features(ldf, stations, obs_df=recent_obs, is_live=True)
            l_preds = predict_multi_target(bundle, l_feat)
            l_wdir = _extract_wdir_deg(l_feat, mk)
            rlbl = _raw_label(l_feat, mk)
            if mk in meta_out:
                meta_out[mk]["raw_gust_label"] = rlbl

            live_scored[mk] = {}
            for st in stations:
                sid = st["id"]
                mask = (l_feat["station_id"] == sid).to_numpy()
                sub = l_feat.loc[mask]
                st_rlbl = _raw_label(sub, mk) if not sub.empty else rlbl
                order = np.argsort(sub["valid_time_utc"].to_numpy())
                idx_global = np.where(mask)[0][order]
                live_scored[mk][sid] = {
                    "raw_gust_label": st_rlbl,
                    "valid_utc": [pd.Timestamp(t).isoformat() for t in sub["valid_time_utc"].iloc[order]],
                    "lead_hours": [int(round(float(h))) for h in sub["lead_hours"].iloc[order]],
                    "raw": [round(float(x), 1) for x in sub["nwp_gust_10m"].iloc[order]],
                    "wdir": [int(l_wdir[i]) for i in idx_global],
                    "targets": {
                        tk: {
                            "mos": [round(float(x), 1) for x in l_preds[tk][0][idx_global]],
                            "q10": [round(float(x), 1) for x in l_preds[tk][1][idx_global]],
                            "q90": [round(float(x), 1) for x in l_preds[tk][2][idx_global]],
                        }
                        for tk in target_keys if tk in l_preds
                    },
                }

        # 2. Score 14-day authentic historical init replays across active target windows for all stations
        hdf = hist_nwp.get(mk)
        if hdf is not None and not hdf.empty:
            sub_h = hdf[hdf["init_time_utc"] >= replay_cut].copy()
            cnt = sub_h.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("count")
            sub_h = sub_h[cnt >= 12].copy()
            if not sub_h.empty:
                r_feat = build_features(sub_h, stations, obs_df=full_obs, is_live=False)
                r_preds = predict_multi_target(bundle, r_feat)
                r_wdir = _extract_wdir_deg(r_feat, mk)
                rlbl_r = _raw_label(r_feat, mk)
                init_ms = ((r_feat["init_time_utc"] - epoch).dt.total_seconds().to_numpy(dtype=np.int64)) * 1000
                leads_i = np.rint(r_feat["lead_hours"].to_numpy(dtype=float)).astype(int)
                raw_arr = np.round(r_feat["nwp_gust_10m"].to_numpy(dtype=float), 1)

                replay_scored[mk] = {"raw_gust_label": rlbl_r, "by_sid": {s["id"]: {} for s in stations}}
                idx_df = pd.DataFrame({"sid": r_feat["station_id"].to_numpy(), "ims": init_ms, "li": leads_i, "pos": np.arange(len(r_feat))})
                idx_df = idx_df.sort_values(["sid", "ims", "li"])

                for (sid, ims), grp in idx_df.groupby(["sid", "ims"], sort=False):
                    p = grp["pos"].to_numpy(dtype=int)
                    replay_scored[mk]["by_sid"][str(sid)][str(int(ims))] = {
                        "leads": [int(x) for x in leads_i[p]],
                        "raw": [float(x) for x in raw_arr[p]],
                        "wdir": [int(x) for x in r_wdir[p]],
                        "targets": {
                            tk: [
                                [round(float(r_preds[tk][0][i]), 1), round(float(r_preds[tk][1][i]), 1), round(float(r_preds[tk][2][i]), 1)]
                                for i in p
                            ]
                            for tk in target_keys if tk in r_preds
                        },
                    }
                print(
                    f"[EXPORT] Scored {len(r_feat):,} {mk.upper()} replay rows across "
                    f"{len(stations)} station(s) & {len(target_keys)} targets.",
                    flush=True,
                )

    # Precompute hourly rolling-peak obs reference series for authentic target verification in replay UI
    obs_cut = replay_cut - pd.Timedelta(hours=18)
    obs_win = full_obs[full_obs["obs_time_utc"] >= obs_cut].copy()
    roll_obs_by_target = {
        tk: build_target_obs_table(obs_win, tk)
        for tk in target_keys if TARGET_SPECS[tk]["window_hours"] > 0 and not obs_win.empty
    }

    # Pack KFLG BUFKIT vertical sounding payloads ONCE and splice per-station headers cleanly
    live_snd_models_json = json.dumps(_pack_live_soundings(live_profiles, run_meta), separators=(",", ":"))
    replay_snd_models_json = json.dumps(_pack_replay_soundings(replay_profiles, replay_scored), separators=(",", ":"))
    levels_json = json.dumps(SOUNDING_LEVELS_M, separators=(",", ":"))

    default_mk = "hrrr" if "hrrr" in live_scored else "gfs"
    index_stations = []

    for st in stations:
        sid = st["id"]
        st_live_obs = recent_obs[recent_obs["station_id"] == sid].sort_values("obs_time_utc") if not recent_obs.empty else pd.DataFrame()
        live_obs_list = [
            {
                "timestamp_utc": pd.Timestamp(r.obs_time_utc).isoformat(),
                "obs_gust_mph": round(float(r.obs_gust_mph), 1),
                "wind_speed_mph": round(float(r.obs_speed_mph), 1) if pd.notna(r.obs_speed_mph) else None,
            }
            for r in st_live_obs.itertuples(index=False)
        ]

        st_models_live = {mk: live_scored.get(mk, {}).get(sid, {}) for mk in ("hrrr", "gfs")}
        act_t = st_models_live.get(default_mk, {}).get("targets", {}).get(primary_target, {})
        peak_fc = max(act_t.get("mos") or [0.0]) if act_t.get("mos") else None
        latest_obs = live_obs_list[-1]["obs_gust_mph"] if live_obs_list else None
        st_eval = station_eval_map.get(sid) or {}

        (out_root / f"{sid}.json").write_text(
            json.dumps(
                {
                    "station_id": sid,
                    "name": st["name"],
                    "lat": st["lat"],
                    "lon": st["lon"],
                    "elevation_m": st["elevation_m"],
                    "network_group": st["network_group"],
                    "station_role": st["station_role"],
                    "default_model_key": default_mk,
                    "primary_target": primary_target,
                    "available_targets": avail_targets,
                    "model_updated_utc": updated_iso,
                    "model_runs": meta_out,
                    "station_metrics": st_eval,
                    "subhourly_obs": live_obs_list,
                    "models": st_models_live,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        st_robs = obs_win[obs_win["station_id"] == sid].sort_values("obs_time_utc")
        robs_ms = ((st_robs["obs_time_utc"] - epoch).dt.total_seconds().to_numpy(dtype=np.int64)) * 1000 if not st_robs.empty else []
        robs_pts = [[int(t), round(float(g), 1)] for t, g in zip(robs_ms, st_robs["obs_gust_mph"])] if not st_robs.empty else []

        obs_targets_payload = {}
        for tk, rdf in roll_obs_by_target.items():
            sr = rdf[rdf["station_id"] == sid].sort_values("hour_utc")
            if not sr.empty:
                hms = ((sr["hour_utc"] - epoch).dt.total_seconds().to_numpy(dtype=np.int64)) * 1000
                obs_targets_payload[tk] = [[int(t), round(float(g), 1)] for t, g in zip(hms, sr["obs_gust_mph"])]

        (out_root / f"{sid}_replay.json").write_text(
            json.dumps(
                {
                    "station_id": sid,
                    "replay_days": int(replay_days),
                    "generated_utc": updated_iso,
                    "primary_target": primary_target,
                    "available_targets": avail_targets,
                    "obs": robs_pts,
                    "obs_targets": obs_targets_payload,
                    "models": {
                        mk: {
                            "horizon_hours": REPLAY_HORIZONS[mk],
                            "raw_gust_label": replay_scored.get(mk, {}).get("raw_gust_label", f"Raw {mk.upper()} Gust"),
                            "inits": replay_scored.get(mk, {}).get("by_sid", {}).get(sid, {}),
                        }
                        for mk in ("hrrr", "gfs")
                    },
                },
                separators=(",", ":"),
            ),
            encoding="utf-8",
        )

        # Fast single-encode sounding export with per-station elevation header
        live_hdr = json.dumps(
            {
                "station_id": sid,
                "station_elev_m": float(st["elevation_m"]),
                "crest_elev_m": float(HUMPHREYS_CREST_M),
                "kflg_elev_m": float(KFLG_ELEV_M),
            },
            separators=(",", ":"),
        )[:-1]
        live_snd_path = out_root / f"{sid}_soundings_live.json"
        live_snd_path.write_text(
            f'{live_hdr},"levels_m":{levels_json},"generated_utc":{json.dumps(updated_iso)},"models":{live_snd_models_json}}}',
            encoding="utf-8",
        )

        replay_snd_path = out_root / f"{sid}_soundings_replay.json"
        replay_snd_path.write_text(
            f'{live_hdr},"levels_m":{levels_json},"replay_days":{int(replay_days)},"generated_utc":{json.dumps(updated_iso)},"models":{replay_snd_models_json}}}',
            encoding="utf-8",
        )
        print(
            f"[EXPORT] Soundings for {sid}: live={live_snd_path.stat().st_size / 1024:.1f} KB | "
            f"replay={replay_snd_path.stat().st_size / (1024 * 1024):.2f} MB",
            flush=True,
        )

        index_stations.append(
            {
                "station_id": sid,
                "name": st["name"],
                "lat": st["lat"],
                "lon": st["lon"],
                "elevation_m": st["elevation_m"],
                "network_group": st["network_group"],
                "station_role": st["station_role"],
                "latest_obs_gust_mph": latest_obs,
                "peak_forecast_gust_mph": peak_fc,
                "station_metrics": st_eval,
            }
        )

    (out_root / "stations_index.json").write_text(
        json.dumps(
            {
                "model_updated_utc": updated_iso,
                "default_model_key": default_mk,
                "primary_target": primary_target,
                "available_targets": avail_targets,
                "model_runs": meta_out,
                "stations": index_stations,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[EXPORT] Wrote clean multi-window dashboard JSONs for {len(stations)} station(s) -> {out_root}", flush=True)


def main() -> None:
    t0 = time.monotonic()
    ap = argparse.ArgumentParser(description="Universal Multi-Station Northern AZ Wind Gust MOS Lab")
    ap.add_argument("--models", default="both", choices=["both", "hrrr", "gfs"])
    ap.add_argument("--days", type=int, default=730, help="Historical training depth in days (default: 730 = 2 winters)")
    ap.add_argument("--targets", default="subhourly,roll3h", help="Comma-separated target windows")
    ap.add_argument("--primary-target", default="roll3h", help="Default active target & PI80 band on dashboard")
    ap.add_argument("--replay-days", type=int, default=14)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--force-refresh-cache", action="store_true")
    args = ap.parse_args()

    stations = json.loads(Path("config/stations.json").read_text(encoding="utf-8"))
    station_ids = [s["id"] for s in stations]
    models_to_run = ["hrrr", "gfs"] if args.models == "both" else [args.models]
    target_keys = [t.strip() for t in args.targets.split(",") if t.strip() in TARGET_SPECS]
    if not target_keys:
        target_keys = ["roll3h"]
    primary_target = args.primary_target if args.primary_target in target_keys else target_keys[0]

    missing_bundles = any(
        not _bundle_covers_stations(Path("models") / f"gust_mos_{m}.joblib", station_ids, target_keys)
        for m in models_to_run
    )
    do_train = bool(args.retrain or missing_bundles)
    fetch_days = max(int(args.days), int(args.replay_days) + 2) if do_train else max(3, int(args.replay_days) + 2)

    print(
        f"[RUN] Stations={station_ids} | Models={models_to_run} | Days={fetch_days} "
        f"| Targets={target_keys} (primary={primary_target}) | Retrain={do_train}",
        flush=True,
    )

    hist_obs = sync_historical_obs(stations, days_back=fetch_days + 2, force_refresh=args.force_refresh_cache)

    hist_nwp: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=len(models_to_run)) as pool:
        futs = {
            m: pool.submit(
                sync_model_history,
                m,
                stations,
                fetch_days,
                int(args.replay_days),
                12 if do_train else 6,
                3 if do_train else 1,
                bool(args.force_refresh_cache),
            )
            for m in models_to_run
        }
        for m in models_to_run:
            hist_nwp[m] = futs[m].result()

    if do_train:
        for m in models_to_run:
            train_multi_target_mos(hist_obs, hist_nwp[m], stations, model_key=m, target_keys=target_keys)

    recent_obs = fetch_recent_obs(stations, lookback_hours=36)
    live_nwp: dict[str, pd.DataFrame] = {}
    run_meta: dict[str, dict] = {}
    live_profiles: dict[str, pd.DataFrame] = {}
    for m in models_to_run:
        fc_df, meta = fetch_live_model(m, stations)
        live_nwp[m] = fc_df
        run_meta[m] = meta
        live_profiles[m] = fetch_live_bufkit_profiles(m, pd.Timestamp(meta["run_init_utc"]))

    # Incrementally sync 14-day archived BUFKIT vertical profiles for the replay sounding viewer
    replay_cut = pd.Timestamp(datetime.now(timezone.utc) - timedelta(days=max(2, int(args.replay_days))))
    replay_profiles: dict[str, pd.DataFrame] = {}
    with ThreadPoolExecutor(max_workers=len(models_to_run)) as pool:
        pfuts = {}
        for m in models_to_run:
            hdf = hist_nwp.get(m)
            r_inits: list[pd.Timestamp] = []
            if hdf is not None and not hdf.empty:
                sub_h = hdf[hdf["init_time_utc"] >= replay_cut]
                cnt = sub_h.groupby(["station_id", "init_time_utc"])["lead_hours"].transform("count")
                r_inits = sorted(pd.to_datetime(sub_h.loc[cnt >= 12, "init_time_utc"], utc=True).dropna().unique())
            pfuts[m] = pool.submit(
                sync_bufkit_profiles,
                m,
                r_inits,
                int(args.replay_days),
                bool(args.force_refresh_cache),
            )
        for m in models_to_run:
            replay_profiles[m] = pfuts[m].result()

    export_dashboard_json(
        stations=stations,
        target_keys=target_keys,
        primary_target=primary_target,
        live_nwp=live_nwp,
        run_meta=run_meta,
        recent_obs=recent_obs,
        hist_obs=hist_obs,
        hist_nwp=hist_nwp,
        live_profiles=live_profiles,
        replay_profiles=replay_profiles,
        replay_days=int(args.replay_days),
    )
    print(f"[RUN] Completed cleanly in {(time.monotonic() - t0) / 60.0:.1f} min.", flush=True)


if __name__ == "__main__":
    main()