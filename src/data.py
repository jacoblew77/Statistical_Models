import json
import math
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import dynamical_catalog
import numpy as np
import pandas as pd
import requests
import xarray as xr
import zarr
from pyproj import CRS, Transformer

CACHE_DIR = Path("cache")
SYNOPTIC_URL = "https://api.synopticdata.com/v2/stations/timeseries"

MPS_TO_MPH = 2.23693629
KNOTS_TO_MPH = 1.15077945
KNOTS_TO_MPS = 0.51444444
G_ACCEL = 9.80665

# Require genuine 48h synoptic HRRR BUFKIT soundings (reject 18h intermediate runs)
HRRR_MIN_EXTENDED_LEAD_H = 36.0

# Maximum combined grid box before switching from one bounding box to per-station patches
MAX_SINGLE_BOX_SPAN = 25

# Valley/ASOS/RWIS stuck-sensor flatline threshold (elapsed hours at <= 0.05 mph)
VALLEY_FLATLINE_HOURS = 36.0
VALLEY_MAX_OBS_GAP_HOURS = 6.0

# San Francisco Peaks & regional geostrophic stencil geometry
KFLG_ELEV_M = 2137.0
HUMPHREYS_CREST_M = 3851.0
MTN_PROMINENCE_M = HUMPHREYS_CREST_M - KFLG_ELEV_M
NE_BARRIER_AZ_DEG = 35.0

# Fixed MSL altitude grid (m) for compact BUFKIT vertical profile visualization
# Includes exact ASBTP summit station (3,522 m) and Humphreys Peak crest (3,851 m)
SOUNDING_LEVELS_M = [
    2150, 2300, 2450, 2600, 2750, 2900, 3050, 3200, 3350,
    3522, 3650, 3851, 3950, 4100, 4250, 4400, 4550, 4700,
    4850, 5000, 5150, 5300, 5500, 6000, 6500, 7000,
]

GEO_CENTER_LAT = 35.25
GEO_CENTER_LON = -111.68
GEO_DLAT_DEG = 1.25
GEO_DLON_DEG = 1.50
GEO_F = 2.0 * 7.2921159e-5 * math.sin(math.radians(GEO_CENTER_LAT))
GEO_RHO = 1.00

try:
    zarr.config.set({"async.concurrency": 16})
except Exception:
    pass

MODEL_SPECS = {
    "hrrr": {
        "core_dataset": "noaa-hrrr-forecast-48-hour",
        "virtual_dataset": "noaa-hrrr-forecast-48-hour-virtual",
        "max_lead_hours": 48,
        "live_probe_lead_hours": 24,
        "min_hourly_replay_steps": 36,
        "projected_xy": True,
        "nbhd_radius": 2,
        "single_lead_chunk": True,
        "init_batch_core": 40,
    },
    "gfs": {
        "core_dataset": "noaa-gfs-forecast",
        "virtual_dataset": "noaa-gfs-forecast-virtual",
        "max_lead_hours": 120,
        "live_probe_lead_hours": 48,
        "min_hourly_replay_steps": 90,
        "projected_xy": False,
        "nbhd_radius": 1,
        "single_lead_chunk": False,
        "init_batch_core": 48,
    },
}

CORE_VAR_CANDIDATES = {
    "gust_sfc": ["wind_gust_surface"],
    "u10": ["wind_u_10m"],
    "v10": ["wind_v_10m"],
    "u80": ["wind_u_80m"],
    "v80": ["wind_v_80m"],
    "u100": ["wind_u_100m"],
    "v100": ["wind_v_100m"],
    "t2m": ["temperature_2m"],
    "td2m": ["dew_point_temperature_2m"],
    "rh2m": ["relative_humidity_2m"],
    "mslp": ["pressure_reduced_to_mean_sea_level", "pressure_surface"],
    "swrad": ["downward_short_wave_radiation_flux_surface"],
    "dlwrf": ["downward_long_wave_radiation_flux_surface"],
    "tcc": ["total_cloud_cover_atmosphere"],
    "ceiling": ["geopotential_height_cloud_ceiling"],
    "t80": ["temperature_80m"],
    "p80": ["pressure_80m"],
    "pwat": ["precipitable_water_atmosphere"],
}

MODEL_ALLOWED_KEYS = {
    "hrrr": {"gust_sfc", "u10", "v10", "u80", "v80", "t2m", "td2m", "rh2m", "mslp", "swrad", "dlwrf", "tcc", "ceiling"},
    "gfs": {
        "gust_sfc", "u10", "v10", "u80", "v80", "u100", "v100", "t2m", "rh2m",
        "mslp", "swrad", "dlwrf", "tcc", "ceiling", "t80", "p80", "pwat",
    },
}

BUFKIT_FEATURE_COLS = [
    "snd_bufkit_gust_mph",
    "snd_inv_base_msl_m",
    "snd_inv_top_msl_m",
    "snd_inv_rel_crest_m",
    "snd_inv_strength_dtheta_k",
    "snd_inv_max_dtdz_k_km",
    "snd_inv_max_n2",
    "snd_inv_at_crest_score",
    "snd_slab_base_msl_m",
    "snd_slab_rel_crest_m",
    "snd_slab_dtheta_500m_k",
    "snd_slab_at_crest_score",
    "snd_n_below_crest",
    "snd_n_at_crest",
    "snd_n_above_crest",
    "snd_stab_crest_to_below",
    "snd_stab_crest_to_above",
    "snd_wspd_3500m",
    "snd_wspd_3850m",
    "snd_wspd_4200m",
    "snd_wspd_5500m",
    "snd_max_wspd_3200_4400m",
    "snd_wdir_3850m_sin",
    "snd_wdir_3850m_cos",
    "snd_crest_nne_mph",
    "snd_crest_se_mph",
    "snd_crest_sw_mph",
    "snd_crest_nw_mph",
    "snd_u_ne_3500m",
    "snd_u_ne_3850m",
    "snd_u_ne_4200m",
    "snd_ne_flow_max_3200_4500m",
    "snd_vosper_fi",
    "snd_nd_mtn_height",
    "snd_scorer_ratio",
    "snd_crit_layer_rel_crest_m",
    "snd_reverse_shear_flag",
    "snd_ne_shear_5500_3850",
    "snd_veer_5500_3500_deg",
    "snd_cir",
    "snd_ne_wave_break_idx",
    "snd_ne_trapped_wave_idx",
    "snd_any_wave_amp_idx",
]

_THREAD_LOCAL = threading.local()
_TIME_RE = re.compile(r"TIME\s*=\s*(\d{6})/(\d{4})")
_SNPARM_RE = re.compile(r"SNPARM\s*=\s*([A-Z0-9;_]+)")
_ALPHA_OR_SLASH_RE = re.compile(r"[A-Za-z/]")


# =============================================================================
# A. Progress, UTC Timestamp Normalization, & Parquet / Negative-404 Cache
# =============================================================================

def _to_utc_ns(values) -> pd.Series | pd.DatetimeIndex:
    """Normalize any datetime Series/array/list to `datetime64[ns, UTC]` for pandas 3.x merge parity."""
    dt = pd.to_datetime(values, utc=True, errors="coerce")
    if isinstance(dt, pd.Series):
        return dt.dt.as_unit("ns")
    if isinstance(dt, pd.DatetimeIndex):
        return dt.as_unit("ns")
    return pd.Series(dt).dt.as_unit("ns")


def log_progress(tag: str, done: int, total: int, t0: float, detail: str = "") -> None:
    tot = max(1, int(total))
    cur = max(0, min(int(done), tot))
    frac = cur / tot
    filled = int(round(20 * frac))
    bar = "█" * filled + "░" * (20 - filled)
    el = max(0.001, time.monotonic() - t0)
    eta = (el / cur) * (tot - cur) if cur > 0 else 0.0
    el_s = f"{int(el)}s" if el < 120 else f"{int(el // 60)}m {int(el % 60):02d}s"
    eta_s = f"{int(eta)}s" if eta < 120 else f"{int(eta // 60)}m {int(eta % 60):02d}s"
    extra = f"{detail} | " if detail else ""
    print(f"[{tag}] [{bar}] {100.0 * frac:3.0f}% ({extra}elapsed {el_s} | ETA {eta_s})", flush=True)


def load_cache(name: str, force_refresh: bool = False) -> pd.DataFrame:
    path = CACHE_DIR / f"{name}.parquet"
    if force_refresh or not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
        for col in df.columns:
            if col.endswith("_utc"):
                df[col] = _to_utc_ns(df[col])
        mb = path.stat().st_size / (1024 * 1024)
        print(f"[CACHE] Restored '{name}': {len(df):,} rows ({mb:.2f} MB)", flush=True)
        return df
    except Exception as exc:
        print(f"[CACHE] Could not read '{name}' ({exc}); rebuilding.", flush=True)
        return pd.DataFrame()


def save_cache(name: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False, compression="snappy")
    mb = path.stat().st_size / (1024 * 1024)
    print(f"[CACHE] Saved '{name}': {len(df):,} rows ({mb:.2f} MB)", flush=True)


def _load_skip_inits(name: str, force_refresh: bool = False) -> set[pd.Timestamp]:
    path = CACHE_DIR / f"{name}.json"
    if force_refresh or not path.exists():
        return set()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            return set()
        return set(_to_utc_ns(raw).dropna())
    except Exception:
        return set()


def _save_skip_inits(name: str, skip_set: set[pd.Timestamp], cutoff_utc: pd.Timestamp) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cut = pd.Timestamp(cutoff_utc).tz_convert("UTC") if pd.Timestamp(cutoff_utc).tzinfo else pd.Timestamp(cutoff_utc, tz="UTC")
    kept = sorted(pd.Timestamp(t).isoformat() for t in skip_set if pd.Timestamp(t) >= cut)
    (CACHE_DIR / f"{name}.json").write_text(json.dumps(kept), encoding="utf-8")


def merge_and_trim(
    cached_df: pd.DataFrame,
    new_frames: list[pd.DataFrame],
    key_cols: list[str],
    time_col: str,
    cutoff_utc: pd.Timestamp,
    sort_cols: list[str],
) -> pd.DataFrame:
    parts = [f for f in ([cached_df] + list(new_frames)) if f is not None and not f.empty]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    for col in out.columns:
        if col.endswith("_utc"):
            out[col] = _to_utc_ns(out[col])
    cut = pd.Timestamp(cutoff_utc).tz_convert("UTC") if pd.Timestamp(cutoff_utc).tzinfo else pd.Timestamp(cutoff_utc, tz="UTC")
    out = out[out[time_col] >= cut].drop_duplicates(subset=key_cols, keep="last").sort_values(sort_cols)
    return out.reset_index(drop=True)


def _missing_ranges(
    cached_df: pd.DataFrame,
    time_col: str,
    start_utc: pd.Timestamp,
    end_utc: pd.Timestamp,
    overlap_h: int = 6,
    tol_h: int = 2,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    if cached_df is None or cached_df.empty or time_col not in cached_df.columns:
        return [(start_utc, end_utc)]
    ts = _to_utc_ns(cached_df[time_col]).dropna()
    if ts.empty:
        return [(start_utc, end_utc)]
    c_min, c_max = pd.Timestamp(ts.min()), pd.Timestamp(ts.max())
    ov = pd.Timedelta(hours=overlap_h)
    ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if c_min > start_utc + pd.Timedelta(hours=18):
        ranges.append((start_utc, min(end_utc, c_min + ov)))
    if c_max < end_utc - pd.Timedelta(hours=tol_h):
        ranges.append((max(start_utc, c_max - ov), end_utc))
    return ranges


# =============================================================================
# B. Synoptic Observations & Regime-Aware Ridge / Valley-ASOS-RWIS QC
# =============================================================================

def _synoptic_get(params: dict, max_retries: int = 4) -> dict:
    delay = 2.0
    for attempt in range(max_retries):
        try:
            resp = requests.get(SYNOPTIC_URL, params=params, timeout=60)
            if resp.status_code in {429, 500, 502, 503, 504} and attempt + 1 < max_retries:
                time.sleep(delay)
                delay *= 2.0
                continue
            resp.raise_for_status()
            payload = resp.json()
            code = int((payload.get("SUMMARY") or {}).get("RESPONSE_CODE", 1))
            if code not in {1, 2}:
                raise RuntimeError(f"Synoptic API error {code}: {(payload.get('SUMMARY') or {}).get('RESPONSE_MESSAGE')}")
            return payload
        except requests.RequestException as exc:
            if attempt + 1 == max_retries:
                raise RuntimeError(f"Synoptic request failed: {exc}") from exc
            time.sleep(delay)
            delay *= 2.0
    return {}


def _parse_synoptic(payload: dict) -> pd.DataFrame:
    rows = []
    for st in payload.get("STATION") or []:
        sid = str(st.get("STID", "")).strip()
        obs = st.get("OBSERVATIONS") or {}
        dt_list = obs.get("date_time") or []
        if not sid or not dt_list:
            continue
        g_key = next((k for k in obs if k.startswith("wind_gust_set_")), None)
        s_key = next((k for k in obs if k.startswith("wind_speed_set_")), None)
        if not g_key and not s_key:
            continue
        n = len(dt_list)
        df_s = pd.DataFrame(
            {
                "station_id": sid,
                "obs_time_utc": _to_utc_ns(pd.Series(dt_list)),
                "obs_gust_mph": pd.to_numeric(obs.get(g_key, [None] * n) if g_key else [None] * n, errors="coerce"),
                "obs_speed_mph": pd.to_numeric(obs.get(s_key, [None] * n) if s_key else [None] * n, errors="coerce"),
            }
        )
        fb = df_s["obs_gust_mph"].isna() & df_s["obs_speed_mph"].notna()
        if fb.any():
            df_s.loc[fb, "obs_gust_mph"] = df_s.loc[fb, "obs_speed_mph"]
        both = df_s["obs_gust_mph"].notna() & df_s["obs_speed_mph"].notna()
        if both.any():
            df_s.loc[both, "obs_gust_mph"] = np.maximum(df_s.loc[both, "obs_gust_mph"], df_s.loc[both, "obs_speed_mph"])
        rows.append(df_s.dropna(subset=["obs_time_utc", "obs_gust_mph"]))

    if not rows:
        return pd.DataFrame(columns=["station_id", "obs_time_utc", "hour_utc", "obs_gust_mph", "obs_speed_mph"])
    out = (
        pd.concat(rows, ignore_index=True)
        .drop_duplicates(subset=["station_id", "obs_time_utc"], keep="last")
        .sort_values(["station_id", "obs_time_utc"])
        .reset_index(drop=True)
    )
    out["obs_time_utc"] = _to_utc_ns(out["obs_time_utc"])
    out["hour_utc"] = out["obs_time_utc"].dt.floor("h").dt.as_unit("ns")
    return out


def clean_obs_qc(df: pd.DataFrame, stations: list[dict]) -> tuple[pd.DataFrame, dict]:
    """
    Regime-aware observation QC:
      - High ridges (`elevation_m >= 2800`): drop rime-icing zero runs (`>= 3` consecutive reports `<= 0.5 mph`).
      - Valley / ASOS / RWIS (`elevation_m < 2800`): preserve genuine calm nights across any reporting cadence
        (5-min ASOS, 10-min RWIS, 60-min METAR); only drop dead-sensor `<= 0.05 mph` flatlines spanning
        `>= 36.0` continuous elapsed hours.
    """
    if df.empty:
        return df, {"bounds": 0, "spikes": 0, "single_zero": 0, "ridge_zero_outage": 0, "valley_flatline_36h": 0}

    elev_map = {s["id"]: float(s.get("elevation_m", 2137.0)) for s in stations}
    work = df.sort_values(["station_id", "obs_time_utc"]).copy()
    g0 = work["obs_gust_mph"].to_numpy(dtype=float)
    bad_bounds = (g0 < 0.0) | (g0 > 125.0)
    work = work.loc[~bad_bounds].reset_index(drop=True)

    med7 = (
        work.groupby("station_id")["obs_gust_mph"]
        .transform(lambda s: s.rolling(7, center=True, min_periods=3).median())
        .fillna(work["obs_gust_mph"])
        .to_numpy(dtype=float)
    )
    g = work["obs_gust_mph"].to_numpy(dtype=float)
    spike = (g - med7 > 42.0) & (g > 2.6 * np.maximum(med7, 5.0))
    single_zero = (g <= 0.5) & (med7 >= 15.0)

    ridge_zero_outage = np.zeros(len(work), dtype=bool)
    valley_flatline = np.zeros(len(work), dtype=bool)
    min_flat_ns = int(VALLEY_FLATLINE_HOURS * 3600.0 * 1e9)
    max_gap_ns = int(VALLEY_MAX_OBS_GAP_HOURS * 3600.0 * 1e9)

    for sid, grp in work.groupby("station_id", sort=False):
        is_ridge = elev_map.get(str(sid), 2137.0) >= 2800.0
        gv = grp["obs_gust_mph"].to_numpy(dtype=float)
        if is_ridge:
            is_z = gv <= 0.5
            if not np.any(is_z):
                continue
            run_ids = np.cumsum(~is_z)
            z_indices = np.where(is_z)[0]
            if len(z_indices) == 0:
                continue
            _, inv, counts = np.unique(run_ids[z_indices], return_inverse=True, return_counts=True)
            bad_local = np.zeros(len(gv), dtype=bool)
            bad_local[z_indices] = counts[inv] >= 3
            ridge_zero_outage[grp.index.to_numpy()] = bad_local
        else:
            is_z = gv <= 0.05
            if not np.any(is_z):
                continue
            ts_ns = pd.to_datetime(grp["obs_time_utc"], utc=True).dt.as_unit("ns").to_numpy(dtype="int64")
            gap_break = np.concatenate(([False], np.diff(ts_ns) > max_gap_ns))
            run_ids = np.cumsum((~is_z) | gap_break)
            z_indices = np.where(is_z)[0]
            if len(z_indices) == 0:
                continue
            _, first_pos, counts = np.unique(run_ids[z_indices], return_index=True, return_counts=True)
            bad_local = np.zeros(len(gv), dtype=bool)
            for f_i, cnt in zip(first_pos, counts):
                if cnt < 6:
                    continue
                i_start = z_indices[f_i]
                i_end = z_indices[f_i + cnt - 1]
                if (ts_ns[i_end] - ts_ns[i_start]) >= min_flat_ns:
                    bad_local[z_indices[f_i : f_i + cnt]] = True
            if np.any(bad_local):
                valley_flatline[grp.index.to_numpy()] = bad_local

    drop_mask = spike | single_zero | ridge_zero_outage | valley_flatline
    cleaned = work.loc[~drop_mask].reset_index(drop=True)
    stats = {
        "bounds": int(np.sum(bad_bounds)),
        "spikes": int(np.sum(spike)),
        "single_zero": int(np.sum(single_zero)),
        "ridge_zero_outage": int(np.sum(ridge_zero_outage & (~single_zero))),
        "valley_flatline_36h": int(np.sum(valley_flatline & (~single_zero))),
    }
    return cleaned, stats


def sync_historical_obs(stations: list[dict], days_back: int = 730, force_refresh: bool = False) -> pd.DataFrame:
    token = os.environ.get("SYNOPTIC_TOKEN", "").strip()
    if not token:
        raise RuntimeError("Missing SYNOPTIC_TOKEN environment variable.")

    stids = [s["id"] for s in stations]
    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    start_utc = now_utc - pd.Timedelta(days=max(2, int(days_back)))
    retention_cut = now_utc - pd.Timedelta(days=max(int(days_back) + 5, 735))

    raw_cache = load_cache("obs_hist", force_refresh=force_refresh)

    fetch_plan: dict[tuple[pd.Timestamp, pd.Timestamp], list[str]] = {}
    for sid in stids:
        st_cache = (
            raw_cache[raw_cache["station_id"] == sid]
            if (not raw_cache.empty and "station_id" in raw_cache.columns)
            else pd.DataFrame()
        )
        for r_start, r_end in _missing_ranges(st_cache, "obs_time_utc", start_utc, now_utc, overlap_h=6, tol_h=2):
            key_win = (r_start.floor("h"), min(now_utc, r_end.ceil("h")))
            if key_win[1] > key_win[0]:
                fetch_plan.setdefault(key_win, []).append(sid)

    new_frames: list[pd.DataFrame] = []
    for (r_start, r_end), plan_sids in sorted(fetch_plan.items(), key=lambda x: (x[0][0], x[0][1])):
        span_d = max(0.01, (r_end - r_start).total_seconds() / 86400.0)
        total_chunks = max(1, math.ceil(span_d / 14))
        log_every = max(1, total_chunks // 6)
        print(
            f"[OBS] Delta fetch for {plan_sids}: {r_start.strftime('%Y-%m-%d %H:%MZ')} -> "
            f"{r_end.strftime('%Y-%m-%d %H:%MZ')} ({span_d:.1f}d)",
            flush=True,
        )
        cur = r_start.to_pydatetime()
        end_py = r_end.to_pydatetime()
        c_idx = 0
        t0 = time.monotonic()
        parts = []
        while cur < end_py:
            nxt = min(cur + timedelta(days=14), end_py)
            payload = _synoptic_get(
                {
                    "token": token,
                    "stid": ",".join(plan_sids),
                    "start": cur.strftime("%Y%m%d%H%M"),
                    "end": nxt.strftime("%Y%m%d%H%M"),
                    "vars": "wind_gust,wind_speed",
                    "units": "english",
                    "obtimezone": "UTC",
                }
            )
            c_idx += 1
            p = _parse_synoptic(payload)
            if not p.empty:
                parts.append(p)
            if c_idx == 1 or c_idx % log_every == 0 or nxt >= end_py:
                log_progress("OBS_HIST", c_idx, total_chunks, t0, detail=f"{plan_sids} {c_idx}/{total_chunks} chunks")
            cur = nxt
            if cur < end_py:
                time.sleep(0.4)
        if parts:
            new_frames.append(pd.concat(parts, ignore_index=True))

    merged_all = merge_and_trim(
        raw_cache,
        new_frames,
        key_cols=["station_id", "obs_time_utc"],
        time_col="obs_time_utc",
        cutoff_utc=retention_cut,
        sort_cols=["station_id", "obs_time_utc"],
    )
    if new_frames or force_refresh:
        save_cache("obs_hist", merged_all)

    window_obs = merged_all[(merged_all["station_id"].isin(stids)) & (merged_all["obs_time_utc"] >= start_utc)].copy()
    cleaned, qc_stats = clean_obs_qc(window_obs, stations)
    counts = cleaned.groupby("station_id")["obs_gust_mph"].count().to_dict()
    print(f"[OBS] Ready: {len(cleaned):,} clean rows | counts={counts} | qc_dropped={qc_stats}", flush=True)
    return cleaned


def fetch_recent_obs(stations: list[dict], lookback_hours: int = 36) -> pd.DataFrame:
    token = os.environ.get("SYNOPTIC_TOKEN", "").strip()
    stids = [s["id"] for s in stations]
    payload = _synoptic_get(
        {
            "token": token,
            "stid": ",".join(stids),
            "recent": int(max(1, lookback_hours) * 60),
            "vars": "wind_gust,wind_speed",
            "units": "english",
            "obtimezone": "UTC",
        }
    )
    cleaned, qc_stats = clean_obs_qc(_parse_synoptic(payload), stations)
    print(f"[OBS_LIVE] Pulled {len(cleaned):,} recent rows ({lookback_hours}h) | qc_dropped={qc_stats}", flush=True)
    return cleaned


# =============================================================================
# C. NOAA AWS Zarr (dynamical-catalog) Core + 4-Point Geostrophic Stencil
# =============================================================================

def _open_zarr(dataset_id: str) -> xr.Dataset:
    delay = 2.0
    for attempt in range(4):
        try:
            try:
                return dynamical_catalog.open(dataset_id, chunks=None)
            except TypeError:
                return dynamical_catalog.open(dataset_id)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(delay)
            delay *= 2.0
    raise RuntimeError(f"Failed to open {dataset_id}")


def _load_zarr_slice(ds_slice: xr.Dataset, label: str) -> xr.Dataset:
    delay = 2.0
    for attempt in range(4):
        try:
            return ds_slice.load()
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"[{label}] Zarr load failed: {exc}") from exc
            time.sleep(delay)
            delay *= 2.0
    return ds_slice


def _hrrr_transformers(ds: xr.Dataset) -> tuple[Transformer, Transformer]:
    wkt = (ds["spatial_ref"].attrs.get("crs_wkt") or ds["spatial_ref"].attrs.get("spatial_ref")) if "spatial_ref" in ds else None
    crs = CRS.from_wkt(wkt) if wkt else CRS.from_proj4(
        "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"
    )
    return Transformer.from_crs("EPSG:4326", crs, always_xy=True), Transformer.from_crs(crs, "EPSG:4326", always_xy=True)


def _station_geometry(ds: xr.Dataset, stations: list[dict], projected_xy: bool, nbhd_radius: int) -> dict:
    sids = [s["id"] for s in stations]
    rot = np.zeros(len(stations), dtype=float)
    r_idx, c_idx = [], []

    if projected_xy:
        row_dim, col_dim = "y", "x"
        fwd, inv = _hrrr_transformers(ds)
        xv = ds.coords["x"].to_numpy().astype(float)
        yv = ds.coords["y"].to_numpy().astype(float)
        nr, nc = len(yv), len(xv)
        for i, st in enumerate(stations):
            sx, sy = fwd.transform(float(st["lon"]), float(st["lat"]))
            ix, iy = int(np.argmin(np.abs(xv - sx))), int(np.argmin(np.abs(yv - sy)))
            c_idx.append(ix)
            r_idx.append(iy)
            lon0, lat0 = inv.transform(xv[ix], yv[iy])
            lon1, lat1 = inv.transform(xv[ix], yv[iy] + 1000.0)
            rot[i] = float(np.arctan2((lon1 - lon0) * np.cos(np.deg2rad(lat0)), lat1 - lat0))
    else:
        row_dim, col_dim = "latitude", "longitude"
        latv = ds.coords["latitude"].to_numpy().astype(float)
        lonv = ds.coords["longitude"].to_numpy().astype(float)
        nr, nc = len(latv), len(lonv)
        lon_360 = bool(np.nanmax(lonv) > 185.0)
        for st in stations:
            slat = float(st["lat"])
            slon = float(st["lon"]) + 360.0 if (lon_360 and float(st["lon"]) < 0.0) else float(st["lon"])
            r_idx.append(int(np.argmin(np.abs(latv - slat))))
            c_idx.append(int(np.argmin(np.abs(lonv - slon))))

    rad = max(0, int(nbhd_radius))
    r0, r1 = max(0, min(r_idx) - rad), min(nr - 1, max(r_idx) + rad)
    c0, c1 = max(0, min(c_idx) - rad), min(nc - 1, max(c_idx) + rad)
    span_r = (r1 - r0) + 1
    span_c = (c1 - c0) + 1
    use_single_box = (span_r <= MAX_SINGLE_BOX_SPAN) and (span_c <= MAX_SINGLE_BOX_SPAN)

    patches = []
    for rk, ck in zip(r_idx, c_idx):
        pr0, pr1 = max(0, rk - rad), min(nr - 1, rk + rad)
        pc0, pc1 = max(0, ck - rad), min(nc - 1, ck + rad)
        patches.append(
            {
                "box": {row_dim: slice(pr0, pr1 + 1), col_dim: slice(pc0, pc1 + 1)},
                "rel_r": rk - pr0,
                "rel_c": ck - pc0,
            }
        )

    return {
        "sids": sids,
        "row_dim": row_dim,
        "col_dim": col_dim,
        "use_single_box": use_single_box,
        "box": {row_dim: slice(r0, r1 + 1), col_dim: slice(c0, c1 + 1)},
        "patches": patches,
        "pt": {
            row_dim: xr.DataArray(r_idx, dims="station", coords={"station": sids}),
            col_dim: xr.DataArray(c_idx, dims="station", coords={"station": sids}),
        },
        "rel_r": [r - r0 for r in r_idx],
        "rel_c": [c - c0 for c in c_idx],
        "rad": rad,
        "rot": rot,
    }


def _geo_stencil(ds: xr.Dataset, projected_xy: bool) -> dict:
    labels = ["N", "S", "E", "W"]
    pts = [
        (GEO_CENTER_LAT + GEO_DLAT_DEG, GEO_CENTER_LON),
        (GEO_CENTER_LAT - GEO_DLAT_DEG, GEO_CENTER_LON),
        (GEO_CENTER_LAT, GEO_CENTER_LON + GEO_DLON_DEG),
        (GEO_CENTER_LAT, GEO_CENTER_LON - GEO_DLON_DEG),
    ]
    lats, lons = [], []
    if projected_xy:
        fwd, inv = _hrrr_transformers(ds)
        xv, yv = ds.coords["x"].to_numpy().astype(float), ds.coords["y"].to_numpy().astype(float)
        ixs, iys = [], []
        for la, lo in pts:
            sx, sy = fwd.transform(lo, la)
            ix, iy = int(np.argmin(np.abs(xv - sx))), int(np.argmin(np.abs(yv - sy)))
            ixs.append(ix)
            iys.append(iy)
            glo, gla = inv.transform(xv[ix], yv[iy])
            lons.append(float(glo))
            lats.append(float(gla))
        idx = {"x": xr.DataArray(ixs, dims="stencil", coords={"stencil": labels}), "y": xr.DataArray(iys, dims="stencil", coords={"stencil": labels})}
    else:
        latv, lonv = ds.coords["latitude"].to_numpy().astype(float), ds.coords["longitude"].to_numpy().astype(float)
        lon_360 = bool(np.nanmax(lonv) > 185.0)
        ila, ilo = [], []
        for la, lo in pts:
            qlo = lo + 360.0 if (lon_360 and lo < 0.0) else lo
            i_la, i_lo = int(np.argmin(np.abs(latv - la))), int(np.argmin(np.abs(lonv - qlo)))
            ila.append(i_la)
            ilo.append(i_lo)
            lats.append(float(latv[i_la]))
            gv = float(lonv[i_lo])
            lons.append(gv - 360.0 if gv > 180.0 else gv)
        idx = {"latitude": xr.DataArray(ila, dims="stencil", coords={"stencil": labels}), "longitude": xr.DataArray(ilo, dims="stencil", coords={"stencil": labels})}
    dy_m = max(50_000.0, abs(lats[0] - lats[1]) * 111_320.0)
    dx_m = max(50_000.0, abs(lons[2] - lons[3]) * 111_320.0 * math.cos(math.radians(GEO_CENTER_LAT)))
    return {"indexer": idx, "dy_m": dy_m, "dx_m": dx_m}


def _lead_hours(ds: xr.Dataset) -> np.ndarray:
    v = ds.coords["lead_time"].values
    return (v / np.timedelta64(1, "h")).astype(float) if np.issubdtype(v.dtype, np.timedelta64) else v.astype(float)


def _to_f(arr: np.ndarray, units: str | None = None) -> np.ndarray:
    u = (units or "").lower()
    c = arr - 273.15 if ("kelvin" in u or u == "k" or (np.isfinite(arr).any() and float(np.nanmedian(arr)) > 170.0)) else arr
    return c * 1.8 + 32.0


def _to_pct(arr: np.ndarray) -> np.ndarray:
    return np.clip(arr * 100.0 if (np.isfinite(arr).any() and float(np.nanmax(arr)) <= 1.5) else arr, 0.0, 100.0)


def _magnus_td_f(temp_f: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    tc = (temp_f - 32.0) * (5.0 / 9.0)
    rh = np.clip(rh_pct, 1.0, 100.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        gam = np.log(rh / 100.0) + (17.625 * tc) / (243.04 + tc)
        td_f = ((243.04 * gam) / (17.625 - gam)) * 1.8 + 32.0
    return np.where(np.isfinite(tc) & np.isfinite(rh), np.minimum(td_f, temp_f), np.nan)


def _uv_to_mph_dir(u: np.ndarray, v: np.ndarray, rot: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    spd = np.hypot(u, v) * MPS_TO_MPH
    ue = u * np.cos(rot) + v * np.sin(rot)
    ve = -u * np.sin(rot) + v * np.cos(rot)
    return spd, (np.rad2deg(np.arctan2(-ue, -ve)) + 360.0) % 360.0


def _nbhd_max(box_4d: np.ndarray, rel_r: list[int], rel_c: list[int], rad: int) -> np.ndarray:
    ni, nl, nr, nc = box_4d.shape
    out = np.full((ni, nl, len(rel_r)), np.nan, dtype=float)
    for k, (rk, ck) in enumerate(zip(rel_r, rel_c)):
        sub = box_4d[:, :, max(0, rk - rad) : min(nr, rk + rad + 1), max(0, ck - rad) : min(nc, ck + rad + 1)]
        flat = sub.reshape(ni, nl, -1)
        ok = np.isfinite(flat)
        mx = np.max(np.where(ok, flat, -np.inf), axis=-1)
        out[:, :, k] = np.where(ok.any(axis=-1), mx, np.nan)
    return out


def _resolve_vars(ds: xr.Dataset, model_key: str, allowed: set[str] | None = None) -> dict[str, str]:
    keys = allowed if allowed is not None else MODEL_ALLOWED_KEYS[model_key]
    out = {}
    for k, cands in CORE_VAR_CANDIDATES.items():
        if k in keys:
            for name in cands:
                if name in ds.data_vars:
                    out[k] = name
                    break
    return out


def _slice_lead_window(
    ds_sub: xr.Dataset,
    bi: np.ndarray,
    lead_idx: np.ndarray,
    contig: bool,
    lo_i: int,
    hi_i: int,
    rel_l: np.ndarray | None,
    box_kwargs: dict,
    label: str,
) -> xr.Dataset:
    if contig:
        loaded = _load_zarr_slice(ds_sub.sel(init_time=bi).isel(lead_time=slice(lo_i, hi_i), **box_kwargs), label)
        if rel_l is not None and len(rel_l) != (hi_i - lo_i):
            loaded = loaded.isel(lead_time=rel_l)
        return loaded
    return _load_zarr_slice(ds_sub.sel(init_time=bi).isel(lead_time=lead_idx, **box_kwargs), label)


def _extract_zarr_batches(
    ds: xr.Dataset,
    stations: list[dict],
    model_key: str,
    inits: np.ndarray,
    lead_idx: np.ndarray,
    batch_size: int,
    allowed_keys: set[str] | None = None,
    prog: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    spec = MODEL_SPECS[model_key]
    geom = _station_geometry(ds, stations, spec["projected_xy"], spec["nbhd_radius"])
    geo_st = _geo_stencil(ds, spec["projected_xy"])
    rv = _resolve_vars(ds, model_key, allowed_keys)
    v_list = sorted(set(rv.values()))
    g_list = sorted({rv[k] for k in ("mslp", "t2m") if k in rv})
    var_units = {vn: ds[vn].attrs.get("units") for vn in v_list}

    leads_all = _lead_hours(ds)
    leads_sel = leads_all[lead_idx]
    contig = bool(spec["single_lead_chunk"] and len(lead_idx) > 0)
    lo_i, hi_i = (int(lead_idx[0]), int(lead_idx[-1]) + 1) if contig else (0, 0)
    rel_l = (lead_idx - lo_i) if contig else None
    has_gust = 1 if "gust_sfc" in rv else 0

    frames = []
    for b0 in range(0, len(inits), batch_size):
        bi = inits[b0 : b0 + batch_size]
        ni, nl, ns = len(bi), len(leads_sel), len(geom["sids"])
        rad, rot = geom["rad"], geom["rot"]

        l_geo = None
        if g_list:
            if contig:
                l_geo = _load_zarr_slice(
                    ds[g_list].sel(init_time=bi).isel(lead_time=slice(lo_i, hi_i)).isel(**geo_st["indexer"]),
                    f"{model_key.upper()}_GEO",
                )
                if rel_l is not None and len(rel_l) != (hi_i - lo_i):
                    l_geo = l_geo.isel(lead_time=rel_l)
            else:
                l_geo = _load_zarr_slice(
                    ds[g_list].sel(init_time=bi).isel(lead_time=lead_idx).isel(**geo_st["indexer"]),
                    f"{model_key.upper()}_GEO",
                )
            l_geo = l_geo.transpose("init_time", "lead_time", "stencil")

        pt_arrs: dict[str, np.ndarray] = {vn: np.full((ni, nl, ns), np.nan, dtype=float) for vn in v_list}
        gust_nbhd_mx = np.full((ni, nl, ns), np.nan, dtype=float)
        spd80_nbhd_mx = np.full((ni, nl, ns), np.nan, dtype=float)

        if geom["use_single_box"]:
            loaded = _slice_lead_window(
                ds[v_list], bi, lead_idx, contig, lo_i, hi_i, rel_l, geom["box"], f"{model_key.upper()}_CORE"
            ).transpose("init_time", "lead_time", geom["row_dim"], geom["col_dim"])
            rr, rc = geom["rel_r"], geom["rel_c"]
            for vn in v_list:
                box_v = loaded[vn].to_numpy().astype(float)
                pt_arrs[vn] = box_v[:, :, rr, rc]
                if "gust_sfc" in rv and vn == rv["gust_sfc"]:
                    gust_nbhd_mx = _nbhd_max(box_v * MPS_TO_MPH, rr, rc, rad)
            if "gust_sfc" not in rv:
                spd10_box = np.hypot(
                    loaded[rv["u10"]].to_numpy().astype(float),
                    loaded[rv["v10"]].to_numpy().astype(float),
                ) * MPS_TO_MPH
                gust_nbhd_mx = _nbhd_max(spd10_box, rr, rc, rad)
            if "u80" in rv and "v80" in rv:
                spd80_box = np.hypot(
                    loaded[rv["u80"]].to_numpy().astype(float),
                    loaded[rv["v80"]].to_numpy().astype(float),
                ) * MPS_TO_MPH
                spd80_nbhd_mx = _nbhd_max(spd80_box, rr, rc, rad)
        else:
            for k, patch in enumerate(geom["patches"]):
                p_ds = _slice_lead_window(
                    ds[v_list], bi, lead_idx, contig, lo_i, hi_i, rel_l, patch["box"], f"{model_key.upper()}_PATCH_{k}"
                ).transpose("init_time", "lead_time", geom["row_dim"], geom["col_dim"])
                pr, pc = [patch["rel_r"]], [patch["rel_c"]]
                for vn in v_list:
                    box_v = p_ds[vn].to_numpy().astype(float)
                    pt_arrs[vn][:, :, k] = box_v[:, :, patch["rel_r"], patch["rel_c"]]
                    if "gust_sfc" in rv and vn == rv["gust_sfc"]:
                        gust_nbhd_mx[:, :, k] = _nbhd_max(box_v * MPS_TO_MPH, pr, pc, rad)[:, :, 0]
                if "gust_sfc" not in rv:
                    spd10_p = np.hypot(
                        p_ds[rv["u10"]].to_numpy().astype(float),
                        p_ds[rv["v10"]].to_numpy().astype(float),
                    ) * MPS_TO_MPH
                    gust_nbhd_mx[:, :, k] = _nbhd_max(spd10_p, pr, pc, rad)[:, :, 0]
                if "u80" in rv and "v80" in rv:
                    spd80_p = np.hypot(
                        p_ds[rv["u80"]].to_numpy().astype(float),
                        p_ds[rv["v80"]].to_numpy().astype(float),
                    ) * MPS_TO_MPH
                    spd80_nbhd_mx[:, :, k] = _nbhd_max(spd80_p, pr, pc, rad)[:, :, 0]

        n_rows = ni * nl * ns
        init_utc = pd.to_datetime(bi, utc=True).as_unit("ns")
        d: dict[str, np.ndarray | str | pd.Series] = {
            "station_id": np.tile(np.asarray(geom["sids"], dtype=object), ni * nl),
            "nwp_model": model_key,
            "init_time_utc": pd.to_datetime(np.repeat(init_utc.values, nl * ns), utc=True).as_unit("ns"),
            "lead_hours": np.tile(np.repeat(leads_sel, ns), ni).astype(float),
            "nwp_has_raw_gust": np.full(n_rows, has_gust, dtype=np.int8),
        }

        spd10, dir10 = _uv_to_mph_dir(pt_arrs[rv["u10"]], pt_arrs[rv["v10"]], rot)
        d["nwp_speed_10m"] = spd10.reshape(-1)
        d["nwp_dir_10m"] = dir10.reshape(-1)

        gpt = pt_arrs[rv["gust_sfc"]] * MPS_TO_MPH if "gust_sfc" in rv else spd10
        gmx = np.fmax(gust_nbhd_mx, gpt)
        d["nwp_gust_surface"] = gpt.reshape(-1)
        d["nwp_gust_nbhd_max"] = gmx.reshape(-1)
        d["nwp_gust_nbhd_spread"] = np.maximum(0.0, gmx - gpt).reshape(-1)

        if "u100" in rv and "v100" in rv:
            s100, _ = _uv_to_mph_dir(pt_arrs[rv["u100"]], pt_arrs[rv["v100"]], rot)
            d["nwp_speed_100m"] = s100.reshape(-1)

        if "u80" in rv and "v80" in rv:
            s80, _ = _uv_to_mph_dir(pt_arrs[rv["u80"]], pt_arrs[rv["v80"]], rot)
            s80_mx = np.fmax(spd80_nbhd_mx, s80)
        else:
            s80, s80_mx = spd10, gmx
        d["nwp_speed_80m"] = s80.reshape(-1)
        d["nwp_spd80_nbhd_max"] = s80_mx.reshape(-1)

        t2m_f = _to_f(pt_arrs[rv["t2m"]], var_units.get(rv["t2m"])).reshape(-1)
        d["nwp_temp_2m"] = t2m_f

        rh2m = _to_pct(pt_arrs[rv["rh2m"]]).reshape(-1) if "rh2m" in rv else np.full(n_rows, 45.0)
        d["nwp_rh_2m"] = rh2m

        if "td2m" in rv and model_key != "gfs":
            td_f = _to_f(pt_arrs[rv["td2m"]], var_units.get(rv["td2m"])).reshape(-1)
            d["nwp_dewpoint_2m"] = np.where(np.isfinite(td_f), td_f, _magnus_td_f(t2m_f, rh2m))
        else:
            d["nwp_dewpoint_2m"] = _magnus_td_f(t2m_f, rh2m)

        mslp_pt = pt_arrs[rv["mslp"]]
        d["nwp_mslp"] = np.where(mslp_pt > 2000.0, mslp_pt / 100.0, mslp_pt).reshape(-1)
        d["nwp_swrad"] = np.clip(pt_arrs[rv["swrad"]], 0.0, 1365.0).reshape(-1) if "swrad" in rv else np.zeros(n_rows)
        if "dlwrf" in rv:
            d["nwp_dlwrf"] = np.clip(pt_arrs[rv["dlwrf"]], 50.0, 650.0).reshape(-1)
        if "tcc" in rv:
            d["nwp_tcc"] = _to_pct(pt_arrs[rv["tcc"]]).reshape(-1)
        if "ceiling" in rv:
            c_pt = pt_arrs[rv["ceiling"]].reshape(-1)
            d["nwp_cloud_ceiling_m"] = np.where((c_pt >= 0.0) & (c_pt <= 19000.0), c_pt, np.nan)
        if "t80" in rv:
            d["nwp_temp_80m"] = _to_f(pt_arrs[rv["t80"]], var_units.get(rv["t80"])).reshape(-1)
        if "p80" in rv:
            p80_pt = pt_arrs[rv["p80"]]
            d["nwp_pres_80m"] = np.where(p80_pt > 2000.0, p80_pt / 100.0, p80_pt).reshape(-1)
        if "pwat" in rv:
            d["nwp_pwat"] = np.clip(pt_arrs[rv["pwat"]], 0.0, 100.0).reshape(-1)

        if l_geo is not None and "mslp" in rv:
            pr = l_geo[rv["mslp"]].to_numpy().astype(float)
            ppa = np.where(pr > 2000.0, pr, pr * 100.0)
            ug = -(ppa[..., 0] - ppa[..., 1]) / (GEO_RHO * GEO_F * geo_st["dy_m"])
            vg = +(ppa[..., 2] - ppa[..., 3]) / (GEO_RHO * GEO_F * geo_st["dx_m"])
            gu, gv = np.clip(ug * MPS_TO_MPH, -180.0, 180.0), np.clip(vg * MPS_TO_MPH, -180.0, 180.0)
            d["geo_u_mph"] = np.repeat(gu.reshape(-1), ns)
            d["geo_v_mph"] = np.repeat(gv.reshape(-1), ns)
            d["geo_wspd_mph"] = np.repeat(np.clip(np.hypot(gu, gv), 0.0, 180.0).reshape(-1), ns)
            d["geo_wdir_deg"] = np.repeat(((np.rad2deg(np.arctan2(-ug, -vg)) + 360.0) % 360.0).reshape(-1), ns)
        if l_geo is not None and "t2m" in rv:
            gt_da = l_geo[rv["t2m"]]
            gt_f = _to_f(gt_da.to_numpy().astype(float), gt_da.attrs.get("units"))
            dtdy = (gt_f[..., 0] - gt_f[..., 1]) / (geo_st["dy_m"] / 100_000.0)
            dtdx = (gt_f[..., 2] - gt_f[..., 3]) / (geo_st["dx_m"] / 100_000.0)
            d["geo_grad_t2m_f_per_100km"] = np.repeat(np.clip(np.hypot(dtdx, dtdy), 0.0, 40.0).reshape(-1), ns)

        frames.append(pd.DataFrame(d))
        if prog is not None:
            prog["b"] += 1
            prog["i"] += ni
            if prog["b"] == 1 or prog["b"] % prog["every"] == 0 or prog["b"] >= prog["tot_b"]:
                log_progress(prog["tag"], prog["b"], prog["tot_b"], prog["t0"], detail=f"{prog['i']}/{prog['tot_i']} station-batch inits")
        if b0 + batch_size < len(inits):
            time.sleep(0.15)

    out = pd.concat(frames, ignore_index=True)
    out["init_time_utc"] = _to_utc_ns(out["init_time_utc"])
    out["valid_time_utc"] = _to_utc_ns(out["init_time_utc"] + pd.to_timedelta(out["lead_hours"], unit="h"))
    return out, rv


# =============================================================================
# D. KFLG BUFKIT Vertical Soundings (48h-Only HRRR), Profiles, & Model Sync
# =============================================================================

def _http_session() -> requests.Session:
    s = getattr(_THREAD_LOCAL, "session", None)
    if s is None:
        s = requests.Session()
        s.headers.update({"User-Agent": "az-wind-mos/6.0 (Snowbowl mountain-wave lab)"})
        _THREAD_LOCAL.session = s
    return s


def _has_full_hrrr_horizon(rows: list[dict], model_key: str) -> bool:
    """Require HRRR BUFKIT files to span the extended 48h synoptic run (>= 36h)."""
    if not rows:
        return False
    if model_key != "hrrr":
        return True
    init_ts = pd.Timestamp(rows[0]["init_time_utc"])
    if (init_ts.hour % 6) != 0:
        return False
    leads = [float(r["lead_hours"]) for r in rows if r.get("lead_hours") is not None]
    return bool(leads) and max(leads) >= HRRR_MIN_EXTENDED_LEAD_H


def _extract_profile_grid(
    p_in: np.ndarray,
    tc_in: np.ndarray,
    td_in: np.ndarray | None,
    wd_in: np.ndarray,
    sk_in: np.ndarray,
    z_in: np.ndarray,
    metrics: dict,
) -> str | None:
    """Interpolate vertical BUFKIT sounding onto fixed MSL levels (`SOUNDING_LEVELS_M`) as compact JSON."""
    ok = (
        np.isfinite(p_in) & np.isfinite(tc_in) & np.isfinite(wd_in) & np.isfinite(sk_in) & np.isfinite(z_in)
        & (p_in > 50.0) & (p_in < 1100.0) & (tc_in > -100.0) & (tc_in < 65.0)
        & (sk_in >= 0.0) & (sk_in < 350.0) & (z_in > 0.0) & (z_in < 30000.0)
    )
    if int(np.sum(ok)) < 8:
        return None
    p, tc, wd, sk, z = p_in[ok], tc_in[ok], wd_in[ok] % 360.0, sk_in[ok], z_in[ok]
    td = td_in[ok] if td_in is not None else np.full(len(z), np.nan, dtype=float)

    order = np.argsort(z)
    p, tc, td, wd, sk, z = p[order], tc[order], td[order], wd[order], sk[order], z[order]
    keep = np.concatenate(([True], np.diff(z) > 5.0))
    p, tc, td, wd, sk, z = p[keep], tc[keep], td[keep], wd[keep], sk[keep], z[keep]
    if len(z) < 8 or z[-1] < 5600.0:
        return None

    z_grid = np.asarray(SOUNDING_LEVELS_M, dtype=float)
    valid_z = (z_grid >= (z[0] - 50.0)) & (z_grid <= (z[-1] + 50.0))

    rad = np.deg2rad(wd)
    u_kt = -sk * np.sin(rad)
    v_kt = -sk * np.cos(rad)

    t_i = np.interp(z_grid, z, tc)
    u_i = np.interp(z_grid, z, u_kt)
    v_i = np.interp(z_grid, z, v_kt)
    kt_i = np.hypot(u_i, v_i)
    d_i = (np.rad2deg(np.arctan2(-u_i, -v_i)) + 360.0) % 360.0

    td_ok = np.isfinite(td) & (td > -110.0) & (td < 65.0)
    td_i = np.interp(z_grid, z[td_ok], td[td_ok]) if int(np.sum(td_ok)) >= 6 else np.full(len(z_grid), np.nan)

    def _pack(arr: np.ndarray, ndigits: int = 1, as_int: bool = False) -> list:
        out_l = []
        for v, ok_lvl in zip(arr, valid_z):
            if not ok_lvl or not np.isfinite(v):
                out_l.append(None)
            else:
                out_l.append(int(round(float(v))) if as_int else round(float(v), ndigits))
        return out_l

    def _rnum(val, ndigits: int = 1, as_int: bool = False):
        if val is None or not np.isfinite(float(val)):
            return None
        return int(round(float(val))) if as_int else round(float(val), ndigits)

    # Compact schema containing every field rendered by docs/index.html renderSoundingPanel()
    payload = {
        "t": _pack(t_i, ndigits=1),
        "td": _pack(td_i, ndigits=1),
        "kt": _pack(kt_i, as_int=True),
        "d": [int(round(float(v))) % 360 if (ok_lvl and np.isfinite(v)) else None for v, ok_lvl in zip(d_i, valid_z)],
        "meta": {
            "inv_base": _rnum(metrics.get("snd_inv_base_msl_m"), as_int=True),
            "dth": _rnum(metrics.get("snd_slab_dtheta_500m_k"), ndigits=1),
            "fi": _rnum(metrics.get("snd_vosper_fi"), ndigits=2),
            "sr": _rnum(metrics.get("snd_scorer_ratio"), ndigits=2),
            "w38": _rnum(metrics.get("snd_wspd_3850m"), as_int=True),
        },
    }
    return json.dumps(payload, separators=(",", ":"))


def _sounding_metrics(p_in: np.ndarray, tc_in: np.ndarray, wd_in: np.ndarray, sk_in: np.ndarray, z_in: np.ndarray) -> dict | None:
    ok = (
        np.isfinite(p_in) & np.isfinite(tc_in) & np.isfinite(wd_in) & np.isfinite(sk_in) & np.isfinite(z_in)
        & (p_in > 50.0) & (p_in < 1100.0) & (tc_in > -100.0) & (tc_in < 65.0)
        & (sk_in >= 0.0) & (sk_in < 350.0) & (z_in > 0.0) & (z_in < 30000.0)
    )
    if int(np.sum(ok)) < 8:
        return None
    p, tc, wd, sk, z = p_in[ok], tc_in[ok], wd_in[ok] % 360.0, sk_in[ok], z_in[ok]
    order = np.argsort(z)
    p, tc, wd, sk, z = p[order], tc[order], wd[order], sk[order], z[order]
    keep = np.concatenate(([True], np.diff(z) > 5.0))
    p, tc, wd, sk, z = p[keep], tc[keep], wd[keep], sk[keep], z[keep]
    if len(z) < 8 or z[-1] < 5600.0:
        return None

    theta = (tc + 273.15) * np.power(1000.0 / p, 0.2854)
    w_mps = sk * KNOTS_TO_MPS
    w_mph = sk * KNOTS_TO_MPH
    rad = np.deg2rad(wd)
    u_mps, v_mps = -w_mps * np.sin(rad), -w_mps * np.cos(rad)
    u_ne = w_mph * np.cos(np.deg2rad(wd - NE_BARRIER_AZ_DEG))

    z0, th0, sfc_mph = float(z[0]), float(theta[0]), float(w_mph[0])
    ml_idx = np.where((z <= z0 + 1500.0) & (theta <= th0 + 1.5))[0]
    ml_depth = float(z[ml_idx[-1]] - z0) if len(ml_idx) else 0.0
    low500 = float(np.max(w_mph[z <= z0 + 500.0])) if np.any(z <= z0 + 500.0) else sfc_mph
    bk_gust = max(sfc_mph, float(np.max(w_mph[ml_idx]))) if ml_depth >= 150.0 else max(sfc_mph, 0.85 * low500)

    dz = np.diff(z)
    z_mid = 0.5 * (z[:-1] + z[1:])
    dtdz = (np.diff(tc) / dz) * 1000.0
    n2 = np.clip((G_ACCEL / np.maximum(200.0, 0.5 * (theta[:-1] + theta[1:]))) * (np.diff(theta) / dz), 0.0, 0.005)
    u_mid = 0.5 * (w_mps[:-1] + w_mps[1:])
    l2 = n2 / np.maximum(4.0, u_mid * u_mid)

    elev_idx = np.where((z_mid >= 2600.0) & (z_mid <= 5500.0))[0]
    if len(elev_idx) == 0:
        return None
    max_dtdz, max_n2 = float(np.max(dtdz[elev_idx])), float(np.max(n2[elev_idx]))

    inv_layers = []
    i = 0
    while i < len(elev_idx):
        k = elev_idx[i]
        if dtdz[k] > 0.0:
            j = i
            while j + 1 < len(elev_idx) and elev_idx[j + 1] == elev_idx[j] + 1 and dtdz[elev_idx[j + 1]] > 0.0:
                j += 1
            ks, ke = elev_idx[i], elev_idx[j] + 1
            inv_layers.append((float(z[ks]), float(z[ke]), float(max(0.0, theta[ke] - theta[ks]))))
            i = j + 1
        else:
            i += 1
    if inv_layers:
        b_base, b_top, b_dth = max(inv_layers, key=lambda x: x[2] * (0.6 + 0.4 * math.exp(-(((x[0] - HUMPHREYS_CREST_M) / 1000.0) ** 2))))
    else:
        kp = elev_idx[int(np.argmax(n2[elev_idx]))]
        b_base, b_top, b_dth = float(z[kp]), float(z[kp + 1]), float(max(0.0, theta[kp + 1] - theta[kp]))

    inv_rel = b_base - HUMPHREYS_CREST_M
    inv_score = math.exp(-((inv_rel / 650.0) ** 2)) * max(0.0, b_dth)

    sb = np.arange(2800.0, 5001.0, 200.0)
    sdth = np.maximum(0.0, np.interp(sb + 500.0, z, theta) - np.interp(sb, z, theta))
    si = int(np.argmax(sdth))
    slab_base = float(sb[si])
    slab_rel = slab_base - HUMPHREYS_CREST_M
    slab_dth = float(sdth[si])
    slab_score = float(math.exp(-((slab_rel / 600.0) ** 2)) * slab_dth)

    def _band_n(zlo: float, zhi: float) -> float:
        m = (z_mid >= zlo) & (z_mid <= zhi)
        return float(np.clip(math.sqrt(max(1e-6, float(np.mean(n2[m])))), 0.002, 0.05)) if np.any(m) else 0.01

    n_bel, n_at, n_abv = _band_n(2400.0, 3300.0), _band_n(3300.0, 4300.0), _band_n(4300.0, 5800.0)
    stab_cb = float(np.clip(n_at / max(0.003, n_bel), 0.1, 8.0))
    stab_ca = float(np.clip(n_at / max(0.003, n_abv), 0.1, 8.0))

    def _w_at(tz: float) -> tuple[float, float, float]:
        ui, vi = float(np.interp(tz, z, u_mps)), float(np.interp(tz, z, v_mps))
        sp = float(math.hypot(ui, vi) * MPS_TO_MPH)
        di = float((math.degrees(math.atan2(-ui, -vi)) + 360.0) % 360.0)
        return sp, di, float(sp * math.cos(math.radians(di - NE_BARRIER_AZ_DEG)))

    w35, d35, une35 = _w_at(3500.0)
    w38, d38, une38 = _w_at(3850.0)
    w42, _, une42 = _w_at(4200.0)
    w55, d55, une55 = _w_at(5500.0)

    c_nne = float(max(0.0, w38 * math.cos(math.radians(d38 - 35.0))))
    c_se = float(max(0.0, w38 * math.cos(math.radians(d38 - 125.0))))
    c_sw = float(max(0.0, w38 * math.cos(math.radians(d38 - 215.0))))
    c_nw = float(max(0.0, w38 * math.cos(math.radians(d38 - 305.0))))

    cz = np.linspace(3200.0, 4400.0, 13)
    uc, vc = np.interp(cz, z, u_mps), np.interp(cz, z, v_mps)
    spc = np.hypot(uc, vc) * MPS_TO_MPH
    wdc = (np.rad2deg(np.arctan2(-uc, -vc)) + 360.0) % 360.0
    max_crest = float(np.max(spc))
    ne_max = float(np.max(spc * np.cos(np.deg2rad(wdc - NE_BARRIER_AZ_DEG))))

    th_c = float(np.interp(HUMPHREYS_CREST_M, z, theta))
    gp = G_ACCEL * max(0.5, b_dth) / max(240.0, th_c)
    uc_mps = abs(une38) / MPS_TO_MPH
    vosper = float(np.clip(uc_mps / math.sqrt(max(1e-6, gp * max(300.0, b_base - KFLG_ELEV_M))), 0.0, 5.0))
    nd_h = float(np.clip((n_at * MTN_PROMINENCE_M) / max(2.0, uc_mps), 0.0, 15.0))

    low_m, up_m = (z_mid >= 2800.0) & (z_mid <= 4200.0), (z_mid >= 4500.0) & (z_mid <= 6500.0)
    l2_lo = float(np.median(l2[low_m])) if np.any(low_m) else 1e-6
    l2_up = float(np.median(l2[up_m])) if np.any(up_m) else l2_lo
    scorer = float(np.clip(l2_up / max(1e-8, l2_lo), 0.0, 10.0))

    nu = np.sqrt(n2) * u_mid
    cir = float(np.clip((float(np.mean(nu[up_m])) if np.any(up_m) else 0.05) / max(1e-4, float(np.mean(nu[low_m])) if np.any(low_m) else 0.05), 0.0, 10.0))

    crit_rel, rev_flag = 6000.0, 0.0
    if abs(une38) >= 4.0:
        abv = np.where((z > HUMPHREYS_CREST_M) & (z <= 8500.0))[0]
        if len(abv):
            opp = abv[(u_ne[abv] * (1.0 if une38 > 0.0 else -1.0)) <= 0.0]
            if len(opp):
                crit_rel, rev_flag = float(z[opp[0]] - HUMPHREYS_CREST_M), 1.0

    eff_cap = max(inv_score, slab_score)
    ne_wb = max(0.0, une38) * eff_cap
    return {
        "snd_bufkit_gust_mph": round(bk_gust, 2),
        "snd_inv_base_msl_m": round(b_base, 1),
        "snd_inv_top_msl_m": round(b_top, 1),
        "snd_inv_rel_crest_m": round(inv_rel, 1),
        "snd_inv_strength_dtheta_k": round(b_dth, 3),
        "snd_inv_max_dtdz_k_km": round(max_dtdz, 3),
        "snd_inv_max_n2": round(max_n2, 6),
        "snd_inv_at_crest_score": round(inv_score, 3),
        "snd_slab_base_msl_m": round(slab_base, 1),
        "snd_slab_rel_crest_m": round(slab_rel, 1),
        "snd_slab_dtheta_500m_k": round(slab_dth, 3),
        "snd_slab_at_crest_score": round(slab_score, 3),
        "snd_n_below_crest": round(n_bel, 5),
        "snd_n_at_crest": round(n_at, 5),
        "snd_n_above_crest": round(n_abv, 5),
        "snd_stab_crest_to_below": round(stab_cb, 4),
        "snd_stab_crest_to_above": round(stab_ca, 4),
        "snd_wspd_3500m": round(w35, 2),
        "snd_wspd_3850m": round(w38, 2),
        "snd_wspd_4200m": round(w42, 2),
        "snd_wspd_5500m": round(w55, 2),
        "snd_max_wspd_3200_4400m": round(max_crest, 2),
        "snd_wdir_3850m_sin": round(math.sin(math.radians(d38)), 4),
        "snd_wdir_3850m_cos": round(math.cos(math.radians(d38)), 4),
        "snd_crest_nne_mph": round(c_nne, 2),
        "snd_crest_se_mph": round(c_se, 2),
        "snd_crest_sw_mph": round(c_sw, 2),
        "snd_crest_nw_mph": round(c_nw, 2),
        "snd_u_ne_3500m": round(une35, 2),
        "snd_u_ne_3850m": round(une38, 2),
        "snd_u_ne_4200m": round(une42, 2),
        "snd_ne_flow_max_3200_4500m": round(ne_max, 2),
        "snd_vosper_fi": round(vosper, 4),
        "snd_nd_mtn_height": round(nd_h, 4),
        "snd_scorer_ratio": round(scorer, 4),
        "snd_crit_layer_rel_crest_m": round(crit_rel, 1),
        "snd_reverse_shear_flag": rev_flag,
        "snd_ne_shear_5500_3850": round(une55 - une38, 2),
        "snd_veer_5500_3500_deg": round(float(((d55 - d35 + 180.0) % 360.0) - 180.0), 2),
        "snd_cir": round(cir, 4),
        "snd_ne_wave_break_idx": round(ne_wb, 2),
        "snd_ne_trapped_wave_idx": round(ne_wb * (1.0 + rev_flag + (1.0 if scorer < 0.8 else 0.0)), 2),
        "snd_any_wave_amp_idx": round(max_crest * eff_cap * stab_ca, 2),
    }


def _parse_bufkit_dual(
    text: str,
    exp_init: pd.Timestamp | None,
    max_lead_h: float,
    strict: bool,
    want_features: bool = True,
    want_profiles: bool = False,
    replay_profile_stride_after_24h: int = 1,
) -> tuple[list[dict], list[dict]]:
    if not text or "SNPARM" not in text:
        return [], []
    m_sn = _SNPARM_RE.search(text)
    if not m_sn:
        return [], []
    parms = [p.strip().upper() for p in m_sn.group(1).split(";") if p.strip()]
    if any(k not in parms for k in ("PRES", "TMPC", "DRCT", "SKNT", "HGHT")):
        return [], []
    nc = len(parms)
    ip, it, idr, isk, ih = (parms.index(k) for k in ("PRES", "TMPC", "DRCT", "SKNT", "HGHT"))
    idw = parms.index("DWPC") if "DWPC" in parms else None

    blocks: list[tuple[pd.Timestamp, list[float]]] = []
    in_tbl, wrap, cur_t, cur_v = False, False, None, []

    def _flush() -> None:
        nonlocal cur_t, cur_v
        if cur_t is not None and len(cur_v) >= nc * 8:
            blocks.append((cur_t, cur_v))
        cur_t, cur_v = None, []

    def _ts(y6: str, h4: str) -> pd.Timestamp:
        yy = int(y6[:2])
        return pd.Timestamp(
            year=(2000 + yy if yy < 80 else 1900 + yy),
            month=int(y6[2:4]),
            day=int(y6[4:6]),
            hour=int(h4[:2]),
            minute=int(h4[2:4]),
            tz="UTC",
        ).as_unit("ns")

    for raw in text.splitlines():
        ln = raw.strip()
        if not ln:
            continue
        if ln.startswith("STID") and "=" in ln:
            _flush()
            in_tbl = wrap = False
            tm = _TIME_RE.search(ln)
            if tm:
                cur_t = _ts(tm.group(1), tm.group(2))
            continue
        if cur_t is None and "TIME" in ln and "=" in ln:
            tm = _TIME_RE.search(ln)
            if tm:
                cur_t = _ts(tm.group(1), tm.group(2))
            continue
        if ln.startswith("PRES ") or ln == "PRES":
            in_tbl = wrap = True
            continue
        if in_tbl:
            if _ALPHA_OR_SLASH_RE.search(ln):
                if wrap and not ln.startswith(("STID", "STN", "SELV", "SLAT")):
                    continue
                _flush()
                in_tbl = wrap = False
                continue
            wrap = False
            try:
                cur_v.extend(float(x) for x in ln.split())
            except ValueError:
                _flush()
                in_tbl = False
    _flush()
    if not blocks:
        return [], []

    f_init = blocks[0][0]
    if exp_init is not None and strict and abs((f_init - exp_init).total_seconds()) > 3600.0:
        return [], []

    feat_rows: list[dict] = []
    prof_rows: list[dict] = []
    stride = max(1, int(replay_profile_stride_after_24h))

    for vt, vals in blocks:
        lh = round((vt - f_init).total_seconds() / 3600.0, 2)
        if lh < -0.1 or lh > max_lead_h + 0.1:
            continue
        nr = len(vals) // nc
        if nr < 8:
            continue
        mat = np.asarray(vals[: nr * nc], dtype=float).reshape(nr, nc)
        mat[mat <= -999.0] = np.nan
        m = _sounding_metrics(mat[:, ip], mat[:, it], mat[:, idr], mat[:, isk], mat[:, ih])
        if not m:
            continue
        lh_int = int(round(lh))
        if want_features:
            feat_rows.append({"init_time_utc": f_init, "valid_time_utc": vt, "lead_hours": float(lh_int), **m})
        if want_profiles and (lh_int <= 24 or (lh_int % stride) == 0):
            td_col = mat[:, idw] if idw is not None else None
            pjson = _extract_profile_grid(mat[:, ip], mat[:, it], td_col, mat[:, idr], mat[:, isk], mat[:, ih], m)
            if pjson:
                prof_rows.append({
                    "init_time_utc": f_init,
                    "valid_time_utc": vt,
                    "lead_hours": float(lh_int),
                    "profile_json": pjson,
                })
    return feat_rows, prof_rows


def _dl_text_status(url: str) -> tuple[str | None, bool]:
    """
    Download plain-text BUFKIT file and return `(text, had_transient_error)`.
    `had_transient_error=False` with `text=None` indicates a definitive HTTP 404.
    """
    delay = 1.5
    for attempt in range(3):
        try:
            if url.startswith("ftp://"):
                with urllib.request.urlopen(url, timeout=12) as r:
                    return r.read().decode("latin-1", errors="ignore"), False
            resp = _http_session().get(url, timeout=18)
            if resp.status_code == 404:
                return None, False
            if resp.status_code in {429, 500, 502, 503, 504} and attempt < 2:
                time.sleep(delay)
                delay *= 2.0
                continue
            resp.raise_for_status()
            return resp.text, False
        except Exception:
            if attempt < 2:
                time.sleep(delay)
                delay *= 2.0
    return None, True


def _fetch_bufkit_cycle(
    model_key: str,
    init_utc: pd.Timestamp,
    max_lead_h: float,
    is_live: bool,
    profiles_only: bool = False,
    also_profiles: bool = False,
) -> tuple[list[dict], list[dict], bool]:
    """
    Fetch one BUFKIT cycle and return `(feature_rows, profile_rows, permanent_archive_miss)`.
    In live mode, enforces `strict=True` against each probed lag timestamp `pts` so stale 24h-old
    rolling FTP/HTTP files are never mistaken for the current cycle.
    """
    want_feat = not profiles_only
    want_prof = profiles_only or also_profiles
    prof_stride = 3 if (want_prof and not is_live and model_key == "gfs") else 1

    def _arch_urls(ts: pd.Timestamp) -> list[str]:
        b = f"https://mtarchive.geol.iastate.edu/{ts:%Y/%m/%d}/bufkit/{ts:%H}"
        return [f"{b}/hrrr/hrrr_kflg.buf", f"{b}/hrrr/hrrr_flg.buf"] if model_key == "hrrr" else [
            f"{b}/gfs/gfs3_kflg.buf", f"{b}/gfs/gfs_kflg.buf", f"https://mtarchive.geol.iastate.edu/{ts:%Y/%m/%d}/bufkit/gfs/gfs3_kflg.buf"
        ]

    if not is_live:
        if model_key == "hrrr" and (init_utc.hour % 6) != 0:
            return [], [], True
        had_transient = False
        for u in _arch_urls(init_utc):
            txt, err = _dl_text_status(u)
            if err:
                had_transient = True
                continue
            if not txt:
                continue
            f_rows, p_rows = _parse_bufkit_dual(
                txt,
                init_utc,
                max_lead_h,
                strict=True,
                want_features=want_feat,
                want_profiles=want_prof,
                replay_profile_stride_after_24h=prof_stride,
            )
            chk = p_rows if profiles_only else f_rows
            if _has_full_hrrr_horizon(chk, model_key):
                return f_rows, p_rows, False
        return [], [], (not had_transient)

    # Live mode: probe synoptic 6-hourly cycles (lag 0h, then lag 6h) with strict=True against `pts`
    # and prefer fast HTTPS feeds before FTP so a stale 24h-old PSU /00/ file is never accepted.
    for lag in (0, 6):
        pts = init_utc - pd.Timedelta(hours=lag)
        if model_key == "hrrr" and (pts.hour % 6) != 0:
            continue
        urls = _arch_urls(pts) + (
            [
                "https://meteor.geol.iastate.edu/~ckarsten/bufkit/data/hrrr/hrrr_kflg.buf",
                f"ftp://ftp.meteo.psu.edu/pub/bufkit/HRRR/{pts:%H}/hrrr_kflg.buf",
            ]
            if model_key == "hrrr"
            else [
                "https://meteor.geol.iastate.edu/~ckarsten/bufkit/data/gfs/gfs3_kflg.buf",
                f"ftp://ftp.meteo.psu.edu/pub/bufkit/GFS/{pts:%H}/gfs3_kflg.buf",
            ]
        )
        for u in urls:
            txt, _ = _dl_text_status(u)
            if not txt:
                continue
            f_rows, p_rows = _parse_bufkit_dual(
                txt,
                pts,
                max_lead_h + 6.0,
                strict=True,
                want_features=want_feat,
                want_profiles=want_prof,
                replay_profile_stride_after_24h=1,
            )
            chk = p_rows if profiles_only else f_rows
            if _has_full_hrrr_horizon(chk, model_key):
                return f_rows, p_rows, False
    return [], [], False


def _rows_to_bufkit_df(rows: list[dict], profiles_only: bool) -> pd.DataFrame:
    empty_cols = (
        ["init_time_utc", "valid_time_utc", "lead_hours", "profile_json"]
        if profiles_only
        else (["init_time_utc", "valid_time_utc", "lead_hours"] + BUFKIT_FEATURE_COLS)
    )
    if not rows:
        return pd.DataFrame(columns=empty_cols)
    out = (
        pd.DataFrame(rows)
        .drop_duplicates(["init_time_utc", "lead_hours"], keep="last")
        .sort_values(["init_time_utc", "lead_hours"])
        .reset_index(drop=True)
    )
    out["init_time_utc"] = _to_utc_ns(out["init_time_utc"])
    out["valid_time_utc"] = _to_utc_ns(out["valid_time_utc"])
    return out


def fetch_bufkit_inits(
    model_key: str,
    inits: list[pd.Timestamp],
    max_lead_h: float,
    workers: int = 4,
    is_live: bool = False,
    profiles_only: bool = False,
    return_perm_misses: bool = False,
) -> pd.DataFrame | tuple[pd.DataFrame, set[pd.Timestamp]]:
    uniq = sorted({(pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t, tz="UTC")).as_unit("ns") for t in inits})
    if model_key == "hrrr" and not is_live:
        uniq = [t for t in uniq if (t.hour % 6) == 0]
    if not uniq:
        empty_df = _rows_to_bufkit_df([], profiles_only=profiles_only)
        return (empty_df, set()) if return_perm_misses else empty_df

    t0, tot, done, matched = time.monotonic(), len(uniq), 0, 0
    all_rows: list[dict] = []
    perm_misses: set[pd.Timestamp] = set()
    perm_age_cut = pd.Timestamp(datetime.now(timezone.utc)).as_unit("ns") - pd.Timedelta(days=7)
    every = max(1, tot // 6)
    kind = "PROFILES" if profiles_only else "BUFKIT"
    tag = f"{model_key.upper()}_{kind}_{'LIVE' if is_live else 'HIST'}"

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        fut_map = {
            pool.submit(_fetch_bufkit_cycle, model_key, ts, max_lead_h, is_live, profiles_only, False): ts
            for ts in uniq
        }
        for f in as_completed(fut_map):
            ts = fut_map[f]
            done += 1
            f_rows, p_rows, perm_miss = f.result()
            rows = p_rows if profiles_only else f_rows
            if rows:
                matched += 1
                all_rows.extend(rows)
            elif (not is_live) and perm_miss and ts <= perm_age_cut:
                perm_misses.add(ts)
            if tot > 1 and (done == 1 or done % every == 0 or done == tot):
                log_progress(tag, done, tot, t0, detail=f"{done}/{tot} cycles | matched={matched}")

    out = _rows_to_bufkit_df(all_rows, profiles_only=profiles_only)
    print(f"[{tag}] Matched {matched}/{tot} cycles -> {len(out):,} sounding-hours in {time.monotonic() - t0:.1f}s.", flush=True)
    return (out, perm_misses) if return_perm_misses else out


def fetch_live_bufkit_profiles(model_key: str, init_utc: pd.Timestamp) -> pd.DataFrame:
    """Fallback standalone fetcher for live BUFKIT profiles if not already bundled in `fetch_live_model`."""
    key = model_key.lower()
    spec = MODEL_SPECS[key]
    return fetch_bufkit_inits(key, [init_utc], float(spec["max_lead_hours"]), workers=1, is_live=True, profiles_only=True)


def sync_bufkit_profiles(
    model_key: str,
    target_inits: list[pd.Timestamp],
    replay_days: int = 14,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Incrementally cache compact 26-level BUFKIT profiles (48h-only for HRRR) for the 14-day replay window."""
    key = model_key.lower()
    spec = MODEL_SPECS[key]
    now_utc = pd.Timestamp(datetime.now(timezone.utc)).as_unit("ns")
    ret_cut = now_utc - pd.Timedelta(days=max(4, int(replay_days) + 2))

    cache_name = f"bufkit_profiles_{key}_v4"
    skip_name = f"bufkit_profiles_skip_{key}_v1"
    cached = load_cache(cache_name, force_refresh=force_refresh)
    skip_set = _load_skip_inits(skip_name, force_refresh=force_refresh)

    uniq_inits = sorted({(pd.Timestamp(t).tz_convert("UTC") if pd.Timestamp(t).tzinfo else pd.Timestamp(t, tz="UTC")).as_unit("ns") for t in target_inits})
    if key == "hrrr":
        uniq_inits = [t for t in uniq_inits if (t.hour % 6) == 0]
    if not uniq_inits:
        return cached

    have = set(_to_utc_ns(cached["init_time_utc"]).dropna().unique()) if (not cached.empty and "init_time_utc" in cached.columns) else set()
    missing = [t for t in uniq_inits if t not in have and t not in skip_set]

    new_df, new_misses = (
        fetch_bufkit_inits(key, missing, float(spec["max_lead_hours"]), workers=4, is_live=False, profiles_only=True, return_perm_misses=True)
        if missing
        else (pd.DataFrame(), set())
    )
    if new_misses or force_refresh:
        _save_skip_inits(skip_name, skip_set | new_misses, ret_cut)

    merged = merge_and_trim(
        cached,
        [new_df] if not new_df.empty else [],
        key_cols=["init_time_utc", "lead_hours"],
        time_col="init_time_utc",
        cutoff_utc=ret_cut,
        sort_cols=["init_time_utc", "lead_hours"],
    )
    if not new_df.empty or force_refresh:
        save_cache(cache_name, merged)
    return merged


def join_bufkit(nwp_df: pd.DataFrame, bk_df: pd.DataFrame | None, model_key: str, is_live: bool = False) -> pd.DataFrame:
    if nwp_df is None or nwp_df.empty or bk_df is None or bk_df.empty:
        return nwp_df
    work = nwp_df.copy()
    work["init_time_utc"] = _to_utc_ns(work["init_time_utc"])
    work["lead_hours"] = pd.to_numeric(work["lead_hours"], errors="coerce").fillna(0.0)
    work["valid_time_utc"] = _to_utc_ns(work["init_time_utc"] + pd.to_timedelta(work["lead_hours"], unit="h"))
    work["_li"] = np.rint(work["lead_hours"]).astype(int)

    bk = bk_df.copy()
    bk["init_time_utc"] = _to_utc_ns(bk["init_time_utc"])
    bk["valid_time_utc"] = (
        _to_utc_ns(bk["valid_time_utc"])
        if "valid_time_utc" in bk.columns
        else _to_utc_ns(bk["init_time_utc"] + pd.to_timedelta(pd.to_numeric(bk["lead_hours"], errors="coerce").fillna(0.0), unit="h"))
    )
    bk["_li"] = np.rint(pd.to_numeric(bk["lead_hours"], errors="coerce").fillna(0.0)).astype(int)

    # Guardrail: drop any <36h HRRR cycles so truncated 18h runs never pollute the join
    if model_key.lower() == "hrrr" and not bk.empty:
        max_l = bk.groupby("init_time_utc")["_li"].transform("max")
        bk = bk[max_l >= int(HRRR_MIN_EXTENDED_LEAD_H)].copy()
        if bk.empty:
            return nwp_df

    scols = [c for c in BUFKIT_FEATURE_COLS if c in bk.columns]
    work = work.drop(columns=[c for c in scols if c in work.columns], errors="ignore")
    bk_dedup = bk[["init_time_utc", "valid_time_utc", "_li"] + scols].drop_duplicates(["init_time_utc", "_li"], keep="last")
    merged = pd.merge(work, bk_dedup.drop(columns=["valid_time_utc"]), on=["init_time_utc", "_li"], how="left")

    # Live cross-cycle valid-time alignment (when newest Zarr cycle posts before newest BUFKIT cycle):
    # Use strict 30-minute tolerance so overlapping hours match 1:1 and hours beyond the lagged
    # BUFKIT horizon remain clean NaN with zero stale tail forward-filling.
    if is_live and float(merged[scols[0]].notna().mean()) < 0.50:
        bkv = (
            bk.sort_values(["valid_time_utc", "init_time_utc"])
            .drop_duplicates(["valid_time_utc"], keep="last")[["valid_time_utc"] + scols]
            .sort_values("valid_time_utc")
            .reset_index(drop=True)
        )
        bkv["valid_time_utc"] = _to_utc_ns(bkv["valid_time_utc"])
        base = merged.drop(columns=scols, errors="ignore").sort_values("valid_time_utc").reset_index(drop=True)
        base["valid_time_utc"] = _to_utc_ns(base["valid_time_utc"])
        merged = pd.merge_asof(base, bkv, on="valid_time_utc", direction="nearest", tolerance=pd.Timedelta(minutes=30))

    # Interpolate ONLY short interior gaps (<= 3h); never forward-fill past the end of a sounding
    merged = merged.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)
    grp = merged.groupby(["station_id", "init_time_utc"], sort=False)
    upd = {
        c: grp[c].transform(lambda s: s.interpolate(method="linear", limit=3, limit_area="inside") if s.notna().any() else s)
        for c in scols if c != "snd_reverse_shear_flag"
    }
    if "snd_reverse_shear_flag" in scols:
        upd["snd_reverse_shear_flag"] = grp["snd_reverse_shear_flag"].transform(
            lambda s: s.interpolate(method="nearest", limit=3, limit_area="inside") if s.notna().any() else s
        )
    merged = pd.concat([merged.drop(columns=list(upd.keys())), pd.DataFrame(upd, index=merged.index)], axis=1)
    cov = float(merged["snd_wspd_3850m"].notna().mean()) * 100.0 if "snd_wspd_3850m" in merged.columns else 0.0
    print(f"[{model_key.upper()}_BUFKIT_JOIN] is_live={is_live} | Sounding coverage={cov:.1f}%", flush=True)
    return merged.drop(columns=["_li"], errors="ignore").copy()


def sync_model_history(
    model_key: str,
    stations: list[dict],
    days_back: int = 730,
    replay_days: int = 14,
    train_init_step: int = 12,
    lead_stride: int = 3,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Incrementally sync NWP core Zarr (per station) + KFLG BUFKIT history using warm Parquet caches."""
    key = model_key.lower()
    spec = MODEL_SPECS[key]
    sids = [s["id"] for s in stations]
    st_by_id = {s["id"]: s for s in stations}
    now_utc = pd.Timestamp(datetime.now(timezone.utc)).as_unit("ns")
    start_utc = now_utc - pd.Timedelta(days=max(2, int(days_back)))
    replay_cut = now_utc - pd.Timedelta(days=max(0, int(replay_days)))
    ret_cut = now_utc - pd.Timedelta(days=max(int(days_back) + 5, 735))

    raw_cache = load_cache(f"{key}_hist", force_refresh=force_refresh)
    req_cols = {"station_id", "init_time_utc", "lead_hours", "nwp_has_raw_gust", "geo_wspd_mph", "nwp_dlwrf"}
    schema_ok = (not raw_cache.empty) and req_cols.issubset(set(raw_cache.columns))
    if not schema_ok:
        raw_cache = pd.DataFrame()

    cached_any_by_sid: dict[str, set] = {sid: set() for sid in sids}
    cached_hr_by_sid: dict[str, set] = {sid: set() for sid in sids}
    if schema_ok:
        sub_c = raw_cache[raw_cache["station_id"].isin(sids)]
        if not sub_c.empty:
            cnt_tbl = sub_c.groupby(["station_id", "init_time_utc"])["lead_hours"].nunique()
            min_hr = int(spec["min_hourly_replay_steps"])
            for (sid_val, init_val), n_leads in cnt_tbl.items():
                if n_leads >= 10:
                    cached_any_by_sid[str(sid_val)].add(init_val)
                if n_leads >= min_hr:
                    cached_hr_by_sid[str(sid_val)].add(init_val)

    ds = _open_zarr(spec["core_dataset"])
    inits_raw = ds.coords["init_time"].values
    inits_pd = pd.to_datetime(inits_raw, utc=True).as_unit("ns")

    m_old = (inits_pd >= start_utc) & (inits_pd < replay_cut) & ((inits_pd.hour % int(train_init_step)) == 0)
    m_rec = (inits_pd >= replay_cut) & (inits_pd <= now_utc) & ((inits_pd.hour % 6) == 0)
    old_raw_all, old_pd_all = inits_raw[m_old], inits_pd[m_old]
    rec_raw_all, rec_pd_all = inits_raw[m_rec], inits_pd[m_rec]

    station_groups: dict[tuple[tuple[int, ...], tuple[int, ...]], list[str]] = {}
    for sid in sids:
        have_a = cached_any_by_sid[sid]
        have_h = cached_hr_by_sid[sid]
        miss_o_idx = tuple(i for i, t in enumerate(old_pd_all) if t not in have_a)
        miss_r_idx = tuple(i for i, t in enumerate(rec_pd_all) if t not in have_h)
        if miss_o_idx or miss_r_idx:
            station_groups.setdefault((miss_o_idx, miss_r_idx), []).append(sid)

    new_parts = []
    if station_groups:
        leads = _lead_hours(ds)
        idx_1h = np.where((leads >= 0.0) & (leads <= float(spec["max_lead_hours"])))[0]
        idx_st = np.where((leads >= 0.0) & (leads <= float(spec["max_lead_hours"])) & (np.rint(leads).astype(int) % int(lead_stride) == 0))[0]
        bsz = int(spec["init_batch_core"])
        tot_b = sum(math.ceil(len(mo) / bsz) + math.ceil(len(mr) / bsz) for (mo, mr) in station_groups)
        tot_i = sum(len(mo) + len(mr) for (mo, mr) in station_groups)
        prog = {"tag": f"{key.upper()}_HIST", "t0": time.monotonic(), "b": 0, "tot_b": max(1, tot_b), "i": 0, "tot_i": max(1, tot_i), "every": max(1, max(1, tot_b) // 8)}

        for (mo_idx, mr_idx), grp_sids in station_groups.items():
            grp_stations = [st_by_id[s] for s in grp_sids]
            print(
                f"[{key.upper()}_HIST] Delta fetching Zarr for {grp_sids}: "
                f"{len(mo_idx)} older + {len(mr_idx)} replay cycles...",
                flush=True,
            )
            if mo_idx:
                p_old, _ = _extract_zarr_batches(ds, grp_stations, key, old_raw_all[list(mo_idx)], idx_st, bsz, prog=prog)
                new_parts.append(p_old.dropna(subset=["nwp_gust_surface", "nwp_speed_10m"]))
            if mr_idx:
                p_rec, _ = _extract_zarr_batches(ds, grp_stations, key, rec_raw_all[list(mr_idx)], idx_1h, bsz, prog=prog)
                new_parts.append(p_rec.dropna(subset=["nwp_gust_surface", "nwp_speed_10m"]))
    else:
        usable_rows = len(raw_cache[raw_cache["station_id"].isin(sids)]) if not raw_cache.empty else 0
        print(f"[{key.upper()}_HIST] 100% Zarr cache hit across {sids} ({usable_rows:,} rows).", flush=True)

    full_nwp = merge_and_trim(raw_cache, new_parts, ["station_id", "init_time_utc", "lead_hours"], "init_time_utc", ret_cut, ["station_id", "init_time_utc", "lead_hours"])
    if new_parts or force_refresh:
        save_cache(f"{key}_hist", full_nwp)

    win_nwp = full_nwp[(full_nwp["station_id"].isin(sids)) & (full_nwp["init_time_utc"] >= start_utc)].copy()

    bk_name = f"bufkit_{key}_v5"
    skip_name = f"bufkit_skip_{key}_v1"
    bk_cache = load_cache(bk_name, force_refresh=force_refresh)
    skip_inits = _load_skip_inits(skip_name, force_refresh=force_refresh)

    purged_short = False
    if key == "hrrr" and not bk_cache.empty and {"init_time_utc", "lead_hours"}.issubset(bk_cache.columns):
        max_l_c = bk_cache.groupby("init_time_utc")["lead_hours"].transform("max")
        short_mask = max_l_c < HRRR_MIN_EXTENDED_LEAD_H
        if bool(short_mask.any()):
            n_drop_c = int(bk_cache.loc[short_mask, "init_time_utc"].nunique())
            print(f"[HRRR_BUFKIT] Purged {n_drop_c} short (<36h) cached HRRR cycle(s) for clean re-fetch.", flush=True)
            bk_cache = bk_cache.loc[~short_mask].reset_index(drop=True)
            purged_short = True

    target_inits = sorted(_to_utc_ns(win_nwp["init_time_utc"]).dropna().unique())
    if key == "hrrr":
        target_inits = [t for t in target_inits if (pd.Timestamp(t).hour % 6) == 0]

    if not bk_cache.empty and "init_time_utc" in bk_cache.columns:
        c_set = set(_to_utc_ns(bk_cache["init_time_utc"]).dropna().unique())
        c_min, c_max = min(c_set), max(c_set)
        backfill_interior = days_back > replay_days + 5
        miss_bk = [
            t for t in target_inits
            if t not in c_set
            and t not in skip_inits
            and (backfill_interior or t >= c_max - pd.Timedelta(hours=12) or t <= c_min - pd.Timedelta(hours=12))
        ]
    else:
        miss_bk = [t for t in target_inits if t not in skip_inits]

    new_bk, new_misses = (
        fetch_bufkit_inits(key, miss_bk, float(spec["max_lead_hours"]), workers=4, is_live=False, return_perm_misses=True)
        if miss_bk
        else (pd.DataFrame(), set())
    )
    if new_misses or force_refresh:
        _save_skip_inits(skip_name, skip_inits | new_misses, ret_cut)

    full_bk = merge_and_trim(bk_cache, [new_bk] if not new_bk.empty else [], ["init_time_utc", "lead_hours"], "init_time_utc", ret_cut, ["init_time_utc", "lead_hours"])
    if not new_bk.empty or purged_short or force_refresh:
        save_cache(bk_name, full_bk)

    return join_bufkit(win_nwp, full_bk, model_key=key, is_live=False)


def fetch_live_model(
    model_key: str,
    stations: list[dict],
    include_profiles: bool = False,
) -> tuple[pd.DataFrame, dict] | tuple[pd.DataFrame, dict, pd.DataFrame]:
    """
    Fetch the freshest complete operational HRRR (48h) or GFS (120h) run + live BUFKIT sounding.
    When `include_profiles=True`, parses both MOS features and 26-level sounding profiles from a
    single HTTP download so live runs never fetch the same `.buf` file twice.
    """
    key = model_key.lower()
    spec = MODEL_SPECS[key]
    min_steps = 24 if key == "hrrr" else 48

    ds_core = _open_zarr(spec["core_dataset"])
    canon_keys = set(_resolve_vars(ds_core, key).keys())
    cands = []
    try:
        cands.append(("virtual", _open_zarr(spec["virtual_dataset"])))
    except Exception:
        pass
    cands.append(("core", ds_core))

    chosen_df, chosen_ts, chosen_tier, chosen_rv = pd.DataFrame(), None, "core", {}
    for tier, ds in cands:
        inits_raw = ds.coords["init_time"].values
        inits_pd = pd.to_datetime(inits_raw, utc=True).as_unit("ns")
        syn_raw = inits_raw[(inits_pd.hour % 6) == 0][-6:]
        leads = _lead_hours(ds)
        idx_1h = np.where((leads >= 0.0) & (leads <= float(spec["max_lead_hours"])))[0]
        p_idx = int(np.argmin(np.abs(leads - float(spec["live_probe_lead_hours"]))))
        rv = _resolve_vars(ds, key, canon_keys)
        p_var = rv.get("gust_sfc") or rv.get("u10")

        for raw_i in reversed(syn_raw):
            try:
                g0 = _station_geometry(ds, stations[:1], spec["projected_xy"], 0)
                arr = ds[[p_var]].sel(init_time=np.asarray([raw_i])).isel(lead_time=[p_idx]).isel(**g0["pt"]).load()[p_var].to_numpy().astype(float)
                if not bool(np.isfinite(arr).all()):
                    continue
                sub_df, res_v = _extract_zarr_batches(ds, stations, key, np.asarray([raw_i]), idx_1h, 1, allowed_keys=canon_keys)
                valid_sub = sub_df.dropna(subset=["nwp_gust_surface", "nwp_speed_10m"])
                st_counts = valid_sub.groupby("station_id")["lead_hours"].count() if not valid_sub.empty else pd.Series(dtype=int)
                if len(st_counts) == len(stations) and int(st_counts.min()) >= min_steps:
                    ts = pd.Timestamp(pd.to_datetime(raw_i, utc=True)).as_unit("ns")
                    if chosen_ts is None or ts > chosen_ts:
                        chosen_ts, chosen_df, chosen_tier, chosen_rv = ts, valid_sub.copy(), tier, res_v
                    break
            except Exception:
                continue
        if chosen_ts is not None and tier == "virtual":
            break

    if chosen_df.empty or chosen_ts is None:
        raise RuntimeError(f"No valid live {key.upper()} cycle found.")

    t_bk0 = time.monotonic()
    f_rows, p_rows, _ = _fetch_bufkit_cycle(
        key,
        chosen_ts,
        float(spec["max_lead_hours"]),
        is_live=True,
        profiles_only=False,
        also_profiles=include_profiles,
    )
    bk_live = _rows_to_bufkit_df(f_rows, profiles_only=False)
    prof_live = _rows_to_bufkit_df(p_rows, profiles_only=True)
    dt_bk = time.monotonic() - t_bk0
    print(
        f"[{key.upper()}_BUFKIT_LIVE] Matched {1 if not bk_live.empty else 0}/1 cycles -> "
        f"{len(bk_live):,} sounding-hours"
        + (f" (+ {len(prof_live):,} profile-hours)" if include_profiles else "")
        + f" in {dt_bk:.1f}s.",
        flush=True,
    )

    if not bk_live.empty:
        chosen_df = join_bufkit(chosen_df, bk_live, model_key=key, is_live=True)
    bk_ok = bool("snd_wspd_3850m" in chosen_df.columns and float(chosen_df["snd_wspd_3850m"].notna().mean()) >= 0.50)

    meta = {
        "model_key": key,
        "source_tier": chosen_tier,
        "run_init_utc": chosen_ts.isoformat(),
        "run_cycle_z": f"{chosen_ts:%H}Z",
        "horizon_hours": int(chosen_df["lead_hours"].max()),
        "raw_gust_is_real": bool("gust_sfc" in chosen_rv),
        "bufkit_matched": bk_ok,
    }
    print(f"[{key.upper()}_LIVE] Ready: cycle={meta['run_cycle_z']} ({meta['run_init_utc']}) | bufkit={bk_ok}", flush=True)
    sorted_df = chosen_df.sort_values(["station_id", "lead_hours"]).reset_index(drop=True)
    if include_profiles:
        return sorted_df, meta, prof_live
    return sorted_df, meta