import json
import math
import os
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
import xarray as xr

# =============================================================================
# Constants & Configuration
# =============================================================================
CACHE_DIR = Path("cache")
CACHE_SCHEMA_VERSION = "v6_clean_lab"

# Require extended 48h HRRR BUFKIT runs (reject 18h intermediate runs)
HRRR_MIN_EXTENDED_LEAD_H = 36.0
BUFKIT_FEAT_CACHE_VER = "v6_hrrr48"
BUFKIT_PROF_CACHE_VER = "v3_hrrr48"

SYNOPTIC_TS_URL = "https://api.synopticdata.com/v2/stations/timeseries"

# San Francisco Peaks / Flagstaff reference elevations (MSL, meters)
KFLG_ELEV_M = 2137.0
ASBTP_ELEV_M = 3522.0
HUMPHREYS_CREST_M = 3851.0
PEAK_PROMINENCE_M = HUMPHREYS_CREST_M - KFLG_ELEV_M  # 1,714 m

# 26-level high-resolution sounding grid for dashboard visualization (MSL, meters)
SOUNDING_LEVELS_M = [
    2150, 2300, 2450, 2600, 2750, 2900, 3050, 3200, 3350,
    3522, 3650, 3851, 3950, 4100, 4250, 4400, 4550, 4700,
    4850, 5000, 5150, 5300, 5500, 6000, 6500, 7000,
]

# 4-point regional geostrophic stencil centered on Flagstaff / San Francisco Peaks
GEO_CENTER_LAT = 35.25
GEO_CENTER_LON = -111.68
GEO_DLAT = 1.25
GEO_DLON = 1.50

KT_TO_MPH = 1.15077945
MPS_TO_MPH = 2.23693629
MPH_TO_MPS = 1.0 / MPS_TO_MPH
G_ACCEL = 9.80665

MODEL_SPECS: dict[str, dict[str, Any]] = {
    "hrrr": {
        "zarr_url": "https://data.dynamical.org/noaa/hrrr/forecast-48-hour/latest.zarr",
        "max_lead_hours": 48,
        "init_step_hours": 6,
        "nbhd_half": 2,  # 5x5 local neighborhood
        "raw_gust_label": "Raw HRRR Surface Gust",
    },
    "gfs": {
        "zarr_url": "https://data.dynamical.org/noaa/gfs/forecast/latest.zarr",
        "max_lead_hours": 96,
        "init_step_hours": 6,
        "nbhd_half": 1,  # 3x3 local neighborhood
        "raw_gust_label": "Raw GFS Gust (BUFKIT)",
    },
}


# =============================================================================
# Parquet Cache Helpers
# =============================================================================
def load_cache(name: str, force_refresh: bool = False) -> pd.DataFrame:
    if force_refresh:
        return pd.DataFrame()
    path = CACHE_DIR / f"{name}.parquet"
    if not path.exists():
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
        for col in ("obs_time_utc", "hour_utc", "init_time_utc", "valid_time_utc"):
            if col in df.columns:
                df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
        return df
    except Exception as exc:
        print(f"[CACHE] Failed reading {path.name}: {exc}", flush=True)
        return pd.DataFrame()


def save_cache(name: str, df: pd.DataFrame) -> None:
    if df is None or df.empty:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)


def merge_and_trim(
    base_df: pd.DataFrame,
    new_dfs: list[pd.DataFrame],
    key_cols: list[str],
    time_col: str,
    cutoff_utc: pd.Timestamp | None = None,
    sort_cols: list[str] | None = None,
) -> pd.DataFrame:
    parts = [d for d in ([base_df] + list(new_dfs)) if d is not None and not d.empty]
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    for col in ("obs_time_utc", "hour_utc", "init_time_utc", "valid_time_utc"):
        if col in out.columns:
            out[col] = pd.to_datetime(out[col], utc=True, errors="coerce")
    out = out.dropna(subset=[c for c in key_cols if c in out.columns])
    out = out.drop_duplicates(subset=key_cols, keep="last")
    if cutoff_utc is not None and time_col in out.columns:
        out = out[out[time_col] >= pd.Timestamp(cutoff_utc)]
    if sort_cols:
        valid_sort = [c for c in sort_cols if c in out.columns]
        if valid_sort:
            out = out.sort_values(valid_sort)
    return out.reset_index(drop=True)


# =============================================================================
# Synoptic Sub-Hourly Observations + Rime-Icing Outage Filter
# =============================================================================
def _extract_synoptic_series(obs_block: dict, prefix: str) -> list:
    if not isinstance(obs_block, dict):
        return []
    keys = [k for k in obs_block.keys() if prefix in str(k).lower() and isinstance(obs_block.get(k), list)]
    keys.sort(key=lambda k: (0 if str(k).lower().startswith(prefix) else 1, str(k)))
    for k in keys:
        arr = obs_block.get(k) or []
        if any(v is not None for v in arr):
            return arr
    return []


def _filter_rime_icing_outages(df: pd.DataFrame, high_ridge_sids: set[str]) -> pd.DataFrame:
    """
    Remove prolonged flat-zero anemometer freeze-ups (>= 4 consecutive hours of 0.0 mph gust
    and 0.0 mph sustained wind while air temp <= 35 F) on exposed high-ridge stations.
    """
    if df.empty or not high_ridge_sids:
        return df
    out = df.sort_values(["station_id", "obs_time_utc"]).reset_index(drop=True)
    drop_mask = np.zeros(len(out), dtype=bool)

    for sid in high_ridge_sids:
        idx = out.index[out["station_id"] == sid].to_numpy()
        if len(idx) < 12:
            continue
        sub = out.iloc[idx]
        gust = pd.to_numeric(sub["obs_gust_mph"], errors="coerce").to_numpy(dtype=float)
        spd = pd.to_numeric(sub.get("obs_speed_mph", np.nan), errors="coerce").to_numpy(dtype=float)
        temp_f = pd.to_numeric(sub.get("obs_temp_f", np.nan), errors="coerce").to_numpy(dtype=float)
        ts_ns = sub["obs_time_utc"].astype("int64").to_numpy()

        zero_wind = (gust <= 0.1) & (np.isnan(spd) | (spd <= 0.1))
        cold = np.isnan(temp_f) | (temp_f <= 36.0)
        cand = zero_wind & cold

        i = 0
        n = len(idx)
        while i < n:
            if not cand[i]:
                i += 1
                continue
            j = i
            while j < n and cand[j]:
                j += 1
            dur_hours = (ts_ns[j - 1] - ts_ns[i]) / (3600.0 * 1e9)
            if dur_hours >= 4.0 and (j - i) >= 8:
                drop_mask[idx[i:j]] = True
            i = j

    removed = int(drop_mask.sum())
    if removed > 0:
        print(f"[OBS] Filtered {removed:,} prolonged flat-zero rime-icing rows on {sorted(high_ridge_sids)}.", flush=True)
        out = out.loc[~drop_mask].reset_index(drop=True)
    return out


def _fetch_synoptic_chunk(
    stids: list[str],
    start_utc: datetime,
    end_utc: datetime,
    token: str,
    timeout: int = 60,
) -> pd.DataFrame:
    params = {
        "token": token,
        "stid": ",".join(stids),
        "start": start_utc.strftime("%Y%m%d%H%M"),
        "end": end_utc.strftime("%Y%m%d%H%M"),
        "vars": "wind_gust,wind_speed,wind_direction,air_temp",
        "units": "english",
        "obtimezone": "UTC",
        "output": "json",
    }
    for attempt in range(3):
        try:
            resp = requests.get(SYNOPTIC_TS_URL, params=params, timeout=timeout)
            resp.raise_for_status()
            payload = resp.json()
            break
        except Exception as exc:
            if attempt == 2:
                print(f"[OBS] Chunk {start_utc:%Y-%m-%d}..{end_utc:%Y-%m-%d} failed: {exc}", flush=True)
                return pd.DataFrame()
            time.sleep(1.5 * (attempt + 1))

    rows: list[dict[str, Any]] = []
    for st_obj in payload.get("STATION") or []:
        sid = str(st_obj.get("STID") or "").strip().upper()
        obs_block = st_obj.get("OBSERVATIONS") or {}
        times = obs_block.get("date_time") or []
        gusts = _extract_synoptic_series(obs_block, "wind_gust")
        speeds = _extract_synoptic_series(obs_block, "wind_speed")
        dirs = _extract_synoptic_series(obs_block, "wind_direction")
        temps = _extract_synoptic_series(obs_block, "air_temp")

        for i, t_str in enumerate(times):
            g_raw = gusts[i] if i < len(gusts) else None
            s_raw = speeds[i] if i < len(speeds) else None
            # Fall back to sustained speed only if gust is absent
            val = g_raw if g_raw is not None else s_raw
            if val is None:
                continue
            try:
                g_val = float(val)
            except (TypeError, ValueError):
                continue
            if not np.isfinite(g_val) or g_val < 0.0 or g_val > 165.0:
                continue

            ts = pd.to_datetime(t_str, utc=True, errors="coerce")
            if pd.isna(ts):
                continue

            def _opt_float(arr: list, idx: int) -> float:
                if idx >= len(arr) or arr[idx] is None:
                    return np.nan
                try:
                    v = float(arr[idx])
                    return v if np.isfinite(v) else np.nan
                except (TypeError, ValueError):
                    return np.nan

            rows.append(
                {
                    "station_id": sid,
                    "obs_time_utc": ts,
                    "hour_utc": ts.floor("h"),
                    "obs_gust_mph": g_val,
                    "obs_speed_mph": _opt_float(speeds, i),
                    "obs_dir_deg": _opt_float(dirs, i),
                    "obs_temp_f": _opt_float(temps, i),
                    "obs_has_gust_flag": 1.0 if g_raw is not None else 0.0,
                }
            )
    return pd.DataFrame(rows)


def sync_obs(
    stations: list[dict],
    days: int = 730,
    chunk_days: int = 14,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Incrementally sync sub-hourly Synoptic observations and persist to cache/obs_hist.parquet."""
    stids = [s["id"] for s in stations]
    high_ridge = {s["id"] for s in stations if float(s.get("elevation_m") or 0.0) >= 3000.0}
    token = (os.environ.get("SYNOPTIC_TOKEN") or "").strip()

    cache_df = load_cache("obs_hist", force_refresh=force_refresh)
    now_utc = datetime.now(timezone.utc)
    req_start = now_utc - timedelta(days=int(days))
    retention_cutoff = pd.Timestamp(now_utc - timedelta(days=max(int(days) + 7, 740)))

    if not token:
        print("[OBS] SYNOPTIC_TOKEN not set; returning cached observations only.", flush=True)
        return _filter_rime_icing_outages(cache_df, high_ridge)

    windows: list[tuple[datetime, datetime]] = []
    if cache_df.empty or "obs_time_utc" not in cache_df.columns or not set(stids).issubset(set(cache_df["station_id"].unique())):
        windows.append((req_start, now_utc))
    else:
        c_min = pd.Timestamp(cache_df["obs_time_utc"].min()).to_pydatetime()
        c_max = pd.Timestamp(cache_df["obs_time_utc"].max()).to_pydatetime()
        if req_start < c_min - timedelta(hours=12):
            windows.append((req_start, c_min + timedelta(hours=2)))
        if now_utc > c_max + timedelta(minutes=30):
            windows.append((c_max - timedelta(hours=2), now_utc))

    fetched_parts: list[pd.DataFrame] = []
    for w_start, w_end in windows:
        cur = w_start
        while cur < w_end:
            nxt = min(cur + timedelta(days=chunk_days), w_end)
            part = _fetch_synoptic_chunk(stids, cur, nxt, token)
            if not part.empty:
                fetched_parts.append(part)
            cur = nxt

    if fetched_parts:
        merged = merge_and_trim(
            cache_df,
            fetched_parts,
            key_cols=["station_id", "obs_time_utc"],
            time_col="obs_time_utc",
            cutoff_utc=retention_cutoff,
            sort_cols=["station_id", "obs_time_utc"],
        )
        save_cache("obs_hist", merged)
        print(f"[OBS] Synced {sum(len(p) for p in fetched_parts):,} new rows -> total {len(merged):,} cached.", flush=True)
    else:
        merged = cache_df
        print(f"[OBS] Cache hit: {len(merged):,} sub-hourly observation rows.", flush=True)

    merged = merged[merged["station_id"].isin(stids)].copy()
    return _filter_rime_icing_outages(merged, high_ridge)


def fetch_recent_obs(stations: list[dict], lookback_hours: int = 36) -> pd.DataFrame:
    stids = [s["id"] for s in stations]
    high_ridge = {s["id"] for s in stations if float(s.get("elevation_m") or 0.0) >= 3000.0}
    token = (os.environ.get("SYNOPTIC_TOKEN") or "").strip()
    now_utc = datetime.now(timezone.utc)
    start_utc = now_utc - timedelta(hours=max(1, int(lookback_hours)))
    if not token:
        cached = load_cache("obs_hist", force_refresh=False)
        if cached.empty:
            return pd.DataFrame()
        return _filter_rime_icing_outages(
            cached[(cached["station_id"].isin(stids)) & (cached["obs_time_utc"] >= pd.Timestamp(start_utc))].copy(),
            high_ridge,
        )
    df = _fetch_synoptic_chunk(stids, start_utc, now_utc, token)
    return _filter_rime_icing_outages(df, high_ridge)


# =============================================================================
# NOAA AWS / Dynamical.org Zarr NWP Fetching (HRRR + GFS)
# =============================================================================
def _open_zarr_store(url: str) -> xr.Dataset:
    for kwargs in (
        {"consolidated": True},
        {"consolidated": False},
        {},
    ):
        try:
            return xr.open_zarr(url, **kwargs)
        except Exception:
            continue
    return xr.open_zarr(url)


def _resolve_var(ds: xr.Dataset, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in ds.data_vars:
            return name
    return None


def _build_grid_lookup(ds: xr.Dataset, points: list[tuple[str, float, float]]) -> tuple[str, dict[str, tuple[int, int]]]:
    """
    Locate nearest grid indices (iy, ix) for each (label, lat, lon) point.
    Supports both 1D lat/lon grids (GFS) and 2D projected grids (HRRR).
    """
    lat_da = ds.coords.get("latitude") if "latitude" in ds.coords else ds.get("latitude")
    lon_da = ds.coords.get("longitude") if "longitude" in ds.coords else ds.get("longitude")
    lats = np.asarray(lat_da.values, dtype=float)
    lons = np.asarray(lon_da.values, dtype=float)
    lon_360 = bool(np.nanmax(lons) > 180.5)

    idx_map: dict[str, tuple[int, int]] = {}
    if lats.ndim == 1 and lons.ndim == 1:
        for label, plat, plon in points:
            tlon = (plon % 360.0) if lon_360 else plon
            iy = int(np.argmin(np.abs(lats - plat)))
            ix = int(np.argmin(np.abs(lons - tlon)))
            idx_map[label] = (iy, ix)
        return "1d", idx_map

    # 2D lat/lon (e.g., HRRR Lambert Conformal)
    for label, plat, plon in points:
        tlon = (plon % 360.0) if lon_360 else plon
        d2 = (lats - plat) ** 2 + ((lons - tlon) * math.cos(math.radians(plat))) ** 2
        iy, ix = np.unravel_index(int(np.argmin(d2)), d2.shape)
        idx_map[label] = (int(iy), int(ix))
    return "2d", idx_map


def _extract_zarr_batch(
    ds: xr.Dataset,
    model_key: str,
    stations: list[dict],
    init_times: list[pd.Timestamp],
    lead_hours_list: list[int],
) -> pd.DataFrame:
    if not init_times or not lead_hours_list:
        return pd.DataFrame()

    spec = MODEL_SPECS[model_key]
    nbhd_h = int(spec["nbhd_half"])

    # Points: all stations + 4-point regional geostrophic stencil
    stencil_pts = [
        ("_GEO_N", GEO_CENTER_LAT + GEO_DLAT, GEO_CENTER_LON),
        ("_GEO_S", GEO_CENTER_LAT - GEO_DLAT, GEO_CENTER_LON),
        ("_GEO_E", GEO_CENTER_LAT, GEO_CENTER_LON + GEO_DLON),
        ("_GEO_W", GEO_CENTER_LAT, GEO_CENTER_LON - GEO_DLON),
    ]
    all_pts = [(s["id"], float(s["lat"]), float(s["lon"])) for s in stations] + stencil_pts
    grid_type, idx_map = _build_grid_lookup(ds, all_pts)

    y_dim = "latitude" if grid_type == "1d" else "y"
    x_dim = "longitude" if grid_type == "1d" else "x"
    ny = int(ds.sizes[y_dim])
    nx = int(ds.sizes[x_dim])

    all_ys = [v[0] for v in idx_map.values()]
    all_xs = [v[1] for v in idx_map.values()]
    y0 = max(0, min(all_ys) - nbhd_h)
    y1 = min(ny - 1, max(all_ys) + nbhd_h)
    x0 = max(0, min(all_xs) - nbhd_h)
    x1 = min(nx - 1, max(all_xs) + nbhd_h)

    v_gust = _resolve_var(ds, ["wind_gust_surface", "gust_surface", "gust"])
    v_u10 = _resolve_var(ds, ["wind_u_10m", "u10"])
    v_v10 = _resolve_var(ds, ["wind_v_10m", "v10"])
    v_u80 = _resolve_var(ds, ["wind_u_80m", "wind_u_100m", "u80", "u100"])
    v_v80 = _resolve_var(ds, ["wind_v_80m", "wind_v_100m", "v80", "v100"])
    v_t2m = _resolve_var(ds, ["temperature_2m", "t2m"])
    v_mslp = _resolve_var(ds, ["pressure_reduced_to_mean_sea_level", "pressure_msl", "mslp", "pressure_surface"])
    v_dlwrf = _resolve_var(ds, ["downward_long_wave_radiation_flux_surface", "dlwrf"])

    vars_needed = [v for v in (v_gust, v_u10, v_v10, v_u80, v_v80, v_t2m, v_mslp, v_dlwrf) if v]
    if not vars_needed or not v_u10 or not v_v10:
        return pd.DataFrame()

    init_coord = pd.to_datetime(ds["init_time"].values, utc=True)
    lead_coord_h = pd.to_timedelta(ds["lead_time"].values).total_seconds() / 3600.0

    # Match requested init_times and lead_hours to dataset coordinates
    init_lookup = {ts: i for i, ts in enumerate(init_coord)}
    lead_lookup = {int(round(h)): i for i, h in enumerate(lead_coord_h)}

    sel_init_idx = [init_lookup[ts] for ts in init_times if ts in init_lookup]
    sel_init_ts = [ts for ts in init_times if ts in init_lookup]
    sel_lead_idx = [lead_lookup[h] for h in lead_hours_list if h in lead_lookup]
    sel_lead_h = [h for h in lead_hours_list if h in lead_lookup]
    if not sel_init_idx or not sel_lead_idx:
        return pd.DataFrame()

    sub = ds[vars_needed].isel(
        init_time=sel_init_idx,
        lead_time=sel_lead_idx,
        **{y_dim: slice(y0, y1 + 1), x_dim: slice(x0, x1 + 1)},
    ).load()

    def _arr(vname: str | None) -> np.ndarray | None:
        if not vname or vname not in sub:
            return None
        return np.asarray(sub[vname].transpose("init_time", "lead_time", y_dim, x_dim).values, dtype=float)

    a_gust = _arr(v_gust)
    a_u10 = _arr(v_u10)
    a_v10 = _arr(v_v10)
    a_u80 = _arr(v_u80)
    a_v80 = _arr(v_v80)
    a_t2m = _arr(v_t2m)
    a_mslp = _arr(v_mslp)
    a_dlwrf = _arr(v_dlwrf)

    # Convert temperatures to Fahrenheit if Kelvin or Celsius
    def _to_f(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 280.0
        if med > 150.0:  # Kelvin
            return (arr - 273.15) * 9.0 / 5.0 + 32.0
        return arr * 9.0 / 5.0 + 32.0

    # Convert pressure to hPa if Pa
    def _to_hpa(arr: np.ndarray | None) -> np.ndarray | None:
        if arr is None:
            return None
        med = float(np.nanmedian(arr)) if np.any(np.isfinite(arr)) else 101300.0
        return arr / 100.0 if med > 2000.0 else arr

    a_t2m_f = _to_f(a_t2m)
    a_mslp_hpa = _to_hpa(a_mslp)

    # Compute 4-point regional geostrophic wind & thermal gradient
    n_init = len(sel_init_ts)
    n_lead = len(sel_lead_h)
    geo_u = np.full((n_init, n_lead), np.nan)
    geo_v = np.full((n_init, n_lead), np.nan)
    geo_wspd = np.full((n_init, n_lead), np.nan)
    geo_wdir = np.full((n_init, n_lead), np.nan)
    geo_grad_t = np.full((n_init, n_lead), np.nan)

    iy_n, ix_n = idx_map["_GEO_N"][0] - y0, idx_map["_GEO_N"][1] - x0
    iy_s, ix_s = idx_map["_GEO_S"][0] - y0, idx_map["_GEO_S"][1] - x0
    iy_e, ix_e = idx_map["_GEO_E"][0] - y0, idx_map["_GEO_E"][1] - x0
    iy_w, ix_w = idx_map["_GEO_W"][0] - y0, idx_map["_GEO_W"][1] - x0

    dy_m = 2.0 * GEO_DLAT * 111320.0
    dx_m = 2.0 * GEO_DLON * 111320.0 * math.cos(math.radians(GEO_CENTER_LAT))
    f_cor = 2.0 * 7.2921e-5 * math.sin(math.radians(GEO_CENTER_LAT))
    rho = 1.05  # ~700-800 hPa plateau density proxy

    if a_mslp_hpa is not None:
        dp_dy = (a_mslp_hpa[:, :, iy_n, ix_n] - a_mslp_hpa[:, :, iy_s, ix_s]) * 100.0 / dy_m
        dp_dx = (a_mslp_hpa[:, :, iy_e, ix_e] - a_mslp_hpa[:, :, iy_w, ix_w]) * 100.0 / dx_m
        ug_mps = -dp_dy / (rho * f_cor)
        vg_mps = dp_dx / (rho * f_cor)
        geo_u = ug_mps * MPS_TO_MPH
        geo_v = vg_mps * MPS_TO_MPH
        geo_wspd = np.hypot(geo_u, geo_v)
        geo_wdir = (np.degrees(np.arctan2(-geo_u, -geo_v)) + 360.0) % 360.0

    if a_t2m_f is not None:
        dt_dy = (a_t2m_f[:, :, iy_n, ix_n] - a_t2m_f[:, :, iy_s, ix_s]) / (dy_m / 1e5)
        dt_dx = (a_t2m_f[:, :, iy_e, ix_e] - a_t2m_f[:, :, iy_w, ix_w]) / (dx_m / 1e5)
        geo_grad_t = np.hypot(dt_dx, dt_dy)

    a_spd10 = np.hypot(a_u10, a_v10) * MPS_TO_MPH
    a_spd80 = np.hypot(a_u80, a_v80) * MPS_TO_MPH if (a_u80 is not None and a_v80 is not None) else a_spd10
    a_gust_mph = (a_gust * MPS_TO_MPH) if a_gust is not None else a_spd10
    has_raw_gust = 1.0 if a_gust is not None else 0.0

    rows: list[dict[str, Any]] = []
    for st in stations:
        sid = st["id"]
        iy = idx_map[sid][0] - y0
        ix = idx_map[sid][1] - x0
        ny0, ny1 = max(0, iy - nbhd_h), min(a_spd10.shape[2], iy + nbhd_h + 1)
        nx0, nx1 = max(0, ix - nbhd_h), min(a_spd10.shape[3], ix + nbhd_h + 1)

        nbhd_gust_max = np.nanmax(a_gust_mph[:, :, ny0:ny1, nx0:nx1], axis=(2, 3))
        nbhd_gust_min = np.nanmin(a_gust_mph[:, :, ny0:ny1, nx0:nx1], axis=(2, 3))
        nbhd_spd80_max = np.nanmax(a_spd80[:, :, ny0:ny1, nx0:nx1], axis=(2, 3))

        u10_pt = a_u10[:, :, iy, ix] * MPS_TO_MPH
        v10_pt = a_v10[:, :, iy, ix] * MPS_TO_MPH
        dir10_pt = (np.degrees(np.arctan2(-u10_pt, -v10_pt)) + 360.0) % 360.0

        for ii, init_ts in enumerate(sel_init_ts):
            for li, lh in enumerate(sel_lead_h):
                g_val = float(a_gust_mph[ii, li, iy, ix])
                if not np.isfinite(g_val):
                    continue
                rows.append(
                    {
                        "station_id": sid,
                        "init_time_utc": init_ts,
                        "lead_hours": float(lh),
                        "valid_time_utc": init_ts + pd.Timedelta(hours=float(lh)),
                        "nwp_gust_10m": g_val,
                        "nwp_speed_10m": float(a_spd10[ii, li, iy, ix]),
                        "nwp_dir_10m": float(dir10_pt[ii, li]),
                        "nwp_speed_80m": float(a_spd80[ii, li, iy, ix]),
                        "nwp_temp_2m": float(a_t2m_f[ii, li, iy, ix]) if a_t2m_f is not None else np.nan,
                        "nwp_mslp": float(a_mslp_hpa[ii, li, iy, ix]) if a_mslp_hpa is not None else np.nan,
                        "nwp_dlwrf": float(a_dlwrf[ii, li, iy, ix]) if a_dlwrf is not None else np.nan,
                        "nwp_has_raw_gust": has_raw_gust,
                        "nwp_gust_nbhd_max": float(nbhd_gust_max[ii, li]),
                        "nwp_gust_nbhd_spread": float(nbhd_gust_max[ii, li] - nbhd_gust_min[ii, li]),
                        "nwp_spd80_nbhd_max": float(nbhd_spd80_max[ii, li]),
                        "geo_u_mph": float(geo_u[ii, li]),
                        "geo_v_mph": float(geo_v[ii, li]),
                        "geo_wspd_mph": float(geo_wspd[ii, li]),
                        "geo_wdir_deg": float(geo_wdir[ii, li]),
                        "geo_grad_t2m_f_per_100km": float(geo_grad_t[ii, li]),
                    }
                )
    return pd.DataFrame(rows)


def sync_nwp(
    stations: list[dict],
    model_key: str,
    days: int = 730,
    train_init_step_hours: int = 12,
    lead_stride_hours: int = 3,
    replay_days: int = 14,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Incrementally sync historical HRRR/GFS Zarr runs and persist to cache/{model}_hist.parquet."""
    spec = MODEL_SPECS[model_key]
    cache_name = f"{model_key}_hist"
    cache_df = load_cache(cache_name, force_refresh=force_refresh)
    stids = {s["id"] for s in stations}

    now_utc = pd.Timestamp(datetime.now(timezone.utc)).floor("6h")
    cutoff_start = now_utc - pd.Timedelta(days=int(days))
    replay_start = now_utc - pd.Timedelta(days=int(replay_days))
    retention_cutoff = now_utc - pd.Timedelta(days=max(int(days) + 7, 740))

    # Build desired init cycles: 6-hourly in replay window, train_init_step_hours before that
    old_inits = list(pd.date_range(cutoff_start, replay_start - pd.Timedelta(hours=6), freq=f"{int(train_init_step_hours)}h", tz="UTC"))
    rec_inits = list(pd.date_range(replay_start, now_utc - pd.Timedelta(hours=6), freq="6h", tz="UTC"))

    cached_full_inits: set[pd.Timestamp] = set()
    cached_any_inits: set[pd.Timestamp] = set()
    if not cache_df.empty and stids.issubset(set(cache_df["station_id"].unique())):
        grp_counts = cache_df.groupby("init_time_utc")["lead_hours"].nunique()
        cached_any_inits = set(grp_counts.index)
        min_hourly = 36 if model_key == "hrrr" else 72
        cached_full_inits = set(grp_counts[grp_counts >= min_hourly].index)

    missing_old = [ts for ts in old_inits if ts not in cached_any_inits]
    missing_rec = [ts for ts in rec_inits if ts not in cached_full_inits]

    if not missing_old and not missing_rec and not cache_df.empty:
        print(f"[{model_key.upper()}_HIST] 100% cache hit: {len(cache_df):,} rows across {cache_df['init_time_utc'].nunique()} cycles.", flush=True)
        return cache_df[cache_df["station_id"].isin(stids) & (cache_df["init_time_utc"] >= cutoff_start)].reset_index(drop=True)

    print(
        f"[{model_key.upper()}_HIST] Opening Zarr ({len(missing_old)} train cycles + {len(missing_rec)} replay cycles to fetch)...",
        flush=True,
    )
    ds = _open_zarr_store(spec["zarr_url"])
    max_h = int(spec["max_lead_hours"])
    old_leads = list(range(0, max_h + 1, max(1, int(lead_stride_hours))))
    rec_leads = list(range(0, max_h + 1, 1))

    new_parts: list[pd.DataFrame] = []
    batch_sz = 16
    for i in range(0, len(missing_old), batch_sz):
        part = _extract_zarr_batch(ds, model_key, stations, missing_old[i : i + batch_sz], old_leads)
        if not part.empty:
            new_parts.append(part)
    for i in range(0, len(missing_rec), 8):
        part = _extract_zarr_batch(ds, model_key, stations, missing_rec[i : i + 8], rec_leads)
        if not part.empty:
            new_parts.append(part)

    merged = merge_and_trim(
        cache_df,
        new_parts,
        key_cols=["station_id", "init_time_utc", "lead_hours"],
        time_col="init_time_utc",
        cutoff_utc=retention_cutoff,
        sort_cols=["station_id", "init_time_utc", "lead_hours"],
    )
    if new_parts:
        save_cache(cache_name, merged)
        print(f"[{model_key.upper()}_HIST] Saved {len(merged):,} cached rows.", flush=True)

    return merged[merged["station_id"].isin(stids) & (merged["init_time_utc"] >= cutoff_start)].reset_index(drop=True)


def fetch_live_model(stations: list[dict], model_key: str) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fetch the latest complete 48h HRRR or 96h GFS operational cycle from NOAA Zarr."""
    spec = MODEL_SPECS[model_key]
    max_h = int(spec["max_lead_hours"])
    probe_h = 36 if model_key == "hrrr" else 72
    ds = _open_zarr_store(spec["zarr_url"])

    init_coord = pd.to_datetime(ds["init_time"].values, utc=True)
    # Only consider 6-hourly synoptic runs for HRRR (48h) and GFS
    syn_inits = [ts for ts in sorted(init_coord, reverse=True) if ts.hour % 6 == 0][:12]

    chosen_init = None
    for ts in syn_inits:
        probe = _extract_zarr_batch(ds, model_key, [stations[0]], [ts], [probe_h])
        if not probe.empty:
            chosen_init = ts
            break

    if chosen_init is None:
        raise RuntimeError(f"Could not find a complete live {model_key.upper()} synoptic run in Zarr.")

    leads = list(range(0, max_h + 1, 1))
    fc_df = _extract_zarr_batch(ds, model_key, stations, [chosen_init], leads)
    meta = {
        "model_key": model_key,
        "run_init_utc": chosen_init.isoformat(),
        "run_cycle_z": f"{chosen_init.hour:02d}Z",
        "horizon_hours": int(fc_df["lead_hours"].max()) if not fc_df.empty else max_h,
        "raw_gust_label": spec["raw_gust_label"],
        "bufkit_matched": False,
    }
    print(f"[{model_key.upper()}_LIVE] Selected {meta['run_cycle_z']} ({chosen_init:%Y-%m-%d %H:%M}Z) | {len(fc_df)} rows.", flush=True)
    return fc_df, meta


# =============================================================================
# KFLG BUFKIT Vertical Soundings (48h-Only HRRR + NaN Fallback)
# =============================================================================
def _download_bufkit_text(model_key: str, init_utc: pd.Timestamp, allow_live_fallbacks: bool = False) -> str | None:
    """
    Download raw KFLG BUFKIT text from Iowa State MTArchive (primary)
    and Iowa State / Penn State live feeds (fallback when allow_live_fallbacks=True).
    """
    y, m, d, hh = init_utc.strftime("%Y"), init_utc.strftime("%m"), init_utc.strftime("%d"), init_utc.strftime("%H")
    urls: list[str] = []

    if model_key == "hrrr":
        urls.extend([
            f"https://mtarchive.geol.iastate.edu/{y}/{m}/{d}/bufkit/{hh}/hrrr/hrrr_kflg.buf",
            f"https://mtarchive.geol.iastate.edu/{y}/{m}/{d}/bufkit/{hh}/hrrr/hrrr_flg.buf",
        ])
        if allow_live_fallbacks:
            urls.extend([
                f"https://meteor.geol.iastate.edu/~ckarsten/bufkit/data/hrrr/hrrr_kflg.buf",
                f"ftp://ftp.meteo.psu.edu/pub/bufkit/HRRR/{hh}/hrrr_kflg.buf",
            ])
    else:
        urls.extend([
            f"https://mtarchive.geol.iastate.edu/{y}/{m}/{d}/bufkit/{hh}/gfs/gfs3_kflg.buf",
            f"https://mtarchive.geol.iastate.edu/{y}/{m}/{d}/bufkit/{hh}/gfs/gfs_kflg.buf",
        ])
        if allow_live_fallbacks:
            urls.extend([
                f"https://meteor.geol.iastate.edu/~ckarsten/bufkit/data/gfs/gfs3_kflg.buf",
                f"ftp://ftp.meteo.psu.edu/pub/bufkit/GFS/{hh}/gfs3_kflg.buf",
            ])

    for url in urls:
        try:
            if url.startswith("ftp://"):
                with urllib.request.urlopen(url, timeout=20) as resp:
                    text = resp.read().decode("utf-8", errors="ignore")
            else:
                r = requests.get(url, timeout=20)
                if r.status_code != 200:
                    continue
                text = r.text
            if text and "SNPARM" in text and "TIME =" in text:
                return text
        except Exception:
            continue
    return None


def _parse_bufkit_blocks(raw_text: str) -> tuple[pd.Timestamp | None, list[tuple[pd.Timestamp, pd.DataFrame]]]:
    """Parse native vertical sounding tables (PRES, TMPC, DWPC, DRCT, SKNT, HGHT) from a BUFKIT file."""
    snparm_m = re.search(r"SNPARM\s*=\s*([^\r\n]+)", raw_text)
    if not snparm_m:
        return None, []
    cols = [c.strip().upper() for c in snparm_m.group(1).split(";") if c.strip()]
    n_cols = len(cols)
    if n_cols < 5:
        return None, []

    needed = {"PRES", "TMPC", "HGHT", "DRCT", "SKNT"}
    if not needed.issubset(set(cols)):
        return None, []

    idx_map = {c: i for i, c in enumerate(cols)}
    has_dwpc = "DWPC" in idx_map

    # Split at each profile timestamp header: "STID = ... TIME = YYMMDD/HHMM"
    time_re = re.compile(r"TIME\s*=\s*(\d{6})/(\d{4})")
    matches = list(time_re.finditer(raw_text))
    if not matches:
        return None, []

    profiles: list[tuple[pd.Timestamp, pd.DataFrame]] = []
    init_ts: pd.Timestamp | None = None

    for mi, m in enumerate(matches):
        yy_mm_dd, hh_mm = m.group(1), m.group(2)
        try:
            valid_ts = pd.to_datetime(f"20{yy_mm_dd}{hh_mm}", format="%Y%m%d%H%M", utc=True)
        except Exception:
            continue
        if init_ts is None:
            init_ts = valid_ts

        seg_start = m.end()
        seg_end = matches[mi + 1].start() if mi + 1 < len(matches) else len(raw_text)
        seg = raw_text[seg_start:seg_end]

        # Stop before surface block if present
        sfc_cut = seg.find("STN YYMMDD/HHMM")
        if sfc_cut != -1:
            seg = seg[:sfc_cut]

        # Skip until header line containing PRES
        pres_pos = seg.find("PRES")
        if pres_pos == -1:
            continue
        nl_pos = seg.find("\n", pres_pos)
        if nl_pos == -1:
            continue
        data_str = seg[nl_pos + 1 :]

        nums = re.findall(r"[-+]?\d*\.?\d+(?:[Ee][-+]?\d+)?", data_str)
        n_rows = len(nums) // n_cols
        if n_rows < 8:
            continue

        arr = np.asarray(nums[: n_rows * n_cols], dtype=float).reshape(n_rows, n_cols)
        pres = arr[:, idx_map["PRES"]]
        tmpc = arr[:, idx_map["TMPC"]]
        dwpc = arr[:, idx_map["DWPC"]] if has_dwpc else np.full(n_rows, np.nan)
        drct = arr[:, idx_map["DRCT"]]
        sknt = arr[:, idx_map["SKNT"]]
        hght = arr[:, idx_map["HGHT"]]

        valid_mask = (
            np.isfinite(pres) & (pres > 50.0) & (pres < 1100.0)
            & np.isfinite(tmpc) & (tmpc > -95.0) & (tmpc < 60.0)
            & np.isfinite(hght) & (hght > 500.0) & (hght < 25000.0)
            & np.isfinite(sknt) & (sknt >= 0.0) & (sknt < 300.0)
            & np.isfinite(drct) & (drct >= 0.0) & (drct <= 360.0)
        )
        if int(valid_mask.sum()) < 8:
            continue

        df_p = pd.DataFrame({
            "PRES": pres[valid_mask],
            "TMPC": tmpc[valid_mask],
            "DWPC": np.where((dwpc[valid_mask] > -95.0) & (dwpc[valid_mask] < 60.0), dwpc[valid_mask], np.nan),
            "DRCT": drct[valid_mask],
            "SKNT": sknt[valid_mask],
            "HGHT": hght[valid_mask],
        }).sort_values("HGHT").drop_duplicates(subset=["HGHT"]).reset_index(drop=True)

        if float(df_p["HGHT"].max()) < 5400.0:
            continue
        profiles.append((valid_ts, df_p))

    return init_ts, profiles


def _interp_wind(z: np.ndarray, spd_mph: np.ndarray, dir_deg: np.ndarray, target_z: float) -> tuple[float, float, float]:
    """Interpolate wind speed (mph) and direction (deg) via u/v components at target_z."""
    rad = np.radians(dir_deg)
    u = -spd_mph * np.sin(rad)
    v = -spd_mph * np.cos(rad)
    ui = float(np.interp(target_z, z, u))
    vi = float(np.interp(target_z, z, v))
    spd = float(math.hypot(ui, vi))
    wdir = float((math.degrees(math.atan2(-ui, -vi)) + 360.0) % 360.0)
    return spd, wdir, ui


def _cross_axis_mph(spd_mph: float, dir_deg: float, axis_from_deg: float) -> float:
    return float(spd_mph * math.cos(math.radians(dir_deg - axis_from_deg)))


def _sounding_metrics(df_p: pd.DataFrame) -> dict[str, float]:
    """Compute all 43+ mountain-wave, stability-cap, 4-quadrant crest, and Froude/Scorer features."""
    z = df_p["HGHT"].to_numpy(dtype=float)
    p = df_p["PRES"].to_numpy(dtype=float)
    t_c = df_p["TMPC"].to_numpy(dtype=float)
    sknt = df_p["SKNT"].to_numpy(dtype=float)
    drct = df_p["DRCT"].to_numpy(dtype=float)

    spd_mph = sknt * KT_TO_MPH
    theta = (t_c + 273.15) * np.power(1000.0 / p, 0.2854)

    # 1. BUFKIT PBL momentum-transfer gust proxy
    z_sfc = float(z[0])
    th_sfc = float(theta[0])
    pbl_mask = (z <= z_sfc + 850.0) & (theta <= th_sfc + 1.8)
    bufkit_gust_mph = float(np.nanmax(spd_mph[pbl_mask])) if np.any(pbl_mask) else float(spd_mph[0])

    # 2. Interpolated crest & mid-tropospheric winds
    w3500, d3500, _ = _interp_wind(z, spd_mph, drct, 3500.0)
    w3850, d3850, _ = _interp_wind(z, spd_mph, drct, 3850.0)
    w4200, d4200, _ = _interp_wind(z, spd_mph, drct, 4200.0)
    w5500, d5500, _ = _interp_wind(z, spd_mph, drct, 5500.0)

    u_ne_3500 = _cross_axis_mph(w3500, d3500, 35.0)
    u_ne_3850 = _cross_axis_mph(w3850, d3850, 35.0)
    u_ne_4200 = _cross_axis_mph(w4200, d4200, 35.0)
    u_ne_5500 = _cross_axis_mph(w5500, d5500, 35.0)

    crest_mask = (z >= 3200.0) & (z <= 4400.0)
    max_wspd_crest = float(np.nanmax(spd_mph[crest_mask])) if np.any(crest_mask) else w3850
    ne_proj_all = spd_mph * np.cos(np.radians(drct - 35.0))
    ne_band = (z >= 3200.0) & (z <= 4500.0)
    ne_max_crest = float(np.nanmax(ne_proj_all[ne_band])) if np.any(ne_band) else u_ne_3850

    crest_nne = max(0.0, _cross_axis_mph(w3850, d3850, 35.0))
    crest_se = max(0.0, _cross_axis_mph(w3850, d3850, 125.0))
    crest_sw = max(0.0, _cross_axis_mph(w3850, d3850, 215.0))
    crest_nw = max(0.0, _cross_axis_mph(w3850, d3850, 305.0))

    # 3. Elevated inversion detection (2,600 - 5,500 m MSL)
    dz = np.diff(z)
    valid_dz = dz > 5.0
    z_mid = 0.5 * (z[:-1] + z[1:])
    dtdz_km = np.where(valid_dz, (np.diff(t_c) / np.maximum(dz, 1.0)) * 1000.0, np.nan)
    dth = np.diff(theta)
    th_mid = 0.5 * (theta[:-1] + theta[1:])
    n2 = np.where(valid_dz, (G_ACCEL / np.maximum(th_mid, 180.0)) * (dth / np.maximum(dz, 1.0)), np.nan)

    band_idx = np.where((z_mid >= 2600.0) & (z_mid <= 5500.0) & np.isfinite(dtdz_km) & np.isfinite(n2))[0]
    inv_base = HUMPHREYS_CREST_M
    inv_top = HUMPHREYS_CREST_M + 300.0
    inv_dtheta = 0.0
    inv_max_dtdz = float(np.nanmax(dtdz_km[band_idx])) if len(band_idx) else -6.5
    inv_max_n2 = float(np.nanmax(n2[band_idx])) if len(band_idx) else 1e-4

    if len(band_idx):
        # Group contiguous dT/dz > 0 inversion layers
        pos_idx = [int(i) for i in band_idx if dtdz_km[i] > 0.0]
        if pos_idx:
            groups: list[list[int]] = [[pos_idx[0]]]
            for idx_i in pos_idx[1:]:
                if idx_i == groups[-1][-1] + 1:
                    groups[-1].append(idx_i)
                else:
                    groups.append([idx_i])
            best_score = -1.0
            for grp in groups:
                b_z = float(z[grp[0]])
                t_z = float(z[grp[-1] + 1])
                dt_k = float(max(0.0, theta[grp[-1] + 1] - theta[grp[0]]))
                w_crest = math.exp(-(((b_z - HUMPHREYS_CREST_M) / 650.0) ** 2))
                score = dt_k * (0.35 + 0.65 * w_crest)
                if score > best_score:
                    best_score = score
                    inv_base, inv_top, inv_dtheta = b_z, t_z, dt_k
        else:
            best_i = int(band_idx[int(np.nanargmax(n2[band_idx]))])
            inv_base = float(z[best_i])
            inv_top = float(z[best_i + 1])
            inv_dtheta = float(max(0.0, dth[best_i]))

    inv_rel_crest = inv_base - HUMPHREYS_CREST_M
    inv_at_crest_score = math.exp(-(((inv_base - HUMPHREYS_CREST_M) / 650.0) ** 2)) * max(0.0, inv_dtheta)

    # 4. Sliding 500 m stability slab scan (2,800 - 5,000 m MSL)
    slab_bases = np.arange(2800.0, 5050.0, 100.0)
    slab_dths = np.interp(slab_bases + 500.0, z, theta) - np.interp(slab_bases, z, theta)
    best_slab_i = int(np.nanargmax(slab_dths))
    slab_base = float(slab_bases[best_slab_i])
    slab_dtheta = float(max(0.0, slab_dths[best_slab_i]))
    slab_rel_crest = slab_base - HUMPHREYS_CREST_M
    slab_at_crest_score = math.exp(-(((slab_base - HUMPHREYS_CREST_M) / 600.0) ** 2)) * slab_dtheta

    # 5. Klemp-Lilly 3-layer stability sandwich (Brunt-Vaisala N)
    def _layer_n(zlo: float, zhi: float) -> float:
        th_lo = float(np.interp(zlo, z, theta))
        th_hi = float(np.interp(zhi, z, theta))
        n2_val = (G_ACCEL / max(180.0, 0.5 * (th_lo + th_hi))) * ((th_hi - th_lo) / max(1.0, zhi - zlo))
        return float(math.sqrt(max(1e-6, n2_val)))

    n_below = _layer_n(2400.0, 3300.0)
    n_crest = _layer_n(3300.0, 4300.0)
    n_above = _layer_n(4300.0, 5800.0)
    stab_crest_to_below = n_crest / max(0.003, n_below)
    stab_crest_to_above = n_crest / max(0.003, n_above)

    # 6. Downslope windstorm nondimensional indices
    u_crest_mps = max(1.5, w3850 * MPH_TO_MPS)
    eff_cap_k = max(0.5, max(inv_dtheta, slab_dtheta))
    th0 = float(np.interp(HUMPHREYS_CREST_M, z, theta))
    g_prime = G_ACCEL * eff_cap_k / max(200.0, th0)
    zi_agl = max(300.0, slab_base - KFLG_ELEV_M)
    vosper_fi = float(min(10.0, u_crest_mps / math.sqrt(max(1e-3, g_prime * zi_agl))))
    nd_mtn_h = float(min(15.0, (n_crest * PEAK_PROMINENCE_M) / max(2.0, u_crest_mps)))

    # Scorer parameter ratio: l_upper^2 / l_lower^2
    u_low_mps = max(2.0, 0.5 * (w3500 + w4200) * MPH_TO_MPS)
    u_upp_mps = max(2.0, w5500 * MPH_TO_MPS)
    l2_low = (n_crest ** 2) / (u_low_mps ** 2)
    l2_upp = (n_above ** 2) / (u_upp_mps ** 2)
    scorer_ratio = float(min(10.0, l2_upp / max(1e-9, l2_low)))

    # Characteristic impedance ratio & critical layer / reverse shear
    cir = float(min(10.0, (n_above * u_upp_mps) / max(1e-4, n_crest * u_low_mps)))
    ne_shear = u_ne_5500 - u_ne_3850
    reverse_shear_flag = 1.0 if (u_ne_3850 >= 10.0 and u_ne_5500 <= 0.0) else 0.0

    # Critical level height above crest where cross-barrier wind reverses
    crit_rel_crest = 3500.0
    above_crest_idx = np.where(z >= HUMPHREYS_CREST_M)[0]
    if u_ne_3850 > 5.0 and len(above_crest_idx):
        for ci in above_crest_idx:
            if ne_proj_all[ci] <= 0.0:
                crit_rel_crest = float(z[ci] - HUMPHREYS_CREST_M)
                break

    # Directional veer from 3,500 m to 5,500 m (-180..+180 deg)
    veer_deg = float(((d5500 - d3500 + 540.0) % 360.0) - 180.0)

    # Composite wave-breaking & trapped-wave interaction indices
    eff_crest_cap = max(inv_at_crest_score, slab_at_crest_score)
    ne_wave_break = max(0.0, u_ne_3850) * eff_crest_cap
    trap_boost = 1.0 + (0.6 if reverse_shear_flag > 0.5 else 0.0) + (0.5 if scorer_ratio < 0.8 else 0.0)
    ne_trapped_wave = ne_wave_break * trap_boost
    any_wave_amp = max_wspd_crest * eff_crest_cap * min(3.0, stab_crest_to_above)

    return {
        "snd_bufkit_gust_mph": bufkit_gust_mph,
        "snd_wspd_3500m": w3500,
        "snd_wspd_3850m": w3850,
        "snd_wspd_4200m": w4200,
        "snd_wspd_5500m": w5500,
        "snd_wdir_3850m_deg": d3850,
        "snd_wdir_3850m_sin": math.sin(math.radians(d3850)),
        "snd_wdir_3850m_cos": math.cos(math.radians(d3850)),
        "snd_u_ne_3500m": u_ne_3500,
        "snd_u_ne_3850m": u_ne_3850,
        "snd_u_ne_4200m": u_ne_4200,
        "snd_ne_flow_max_3200_4500m": ne_max_crest,
        "snd_crest_nne_mph": crest_nne,
        "snd_crest_se_mph": crest_se,
        "snd_crest_sw_mph": crest_sw,
        "snd_crest_nw_mph": crest_nw,
        "snd_max_wspd_3200_4400m": max_wspd_crest,
        "snd_inv_base_msl_m": inv_base,
        "snd_inv_top_msl_m": inv_top,
        "snd_inv_rel_crest_m": inv_rel_crest,
        "snd_inv_strength_dtheta_k": inv_dtheta,
        "snd_inv_max_dtdz_k_km": inv_max_dtdz,
        "snd_inv_max_n2": inv_max_n2,
        "snd_inv_at_crest_score": inv_at_crest_score,
        "snd_slab_base_msl_m": slab_base,
        "snd_slab_rel_crest_m": slab_rel_crest,
        "snd_slab_dtheta_500m_k": slab_dtheta,
        "snd_slab_at_crest_score": slab_at_crest_score,
        "snd_n_below_crest": n_below,
        "snd_n_at_crest": n_crest,
        "snd_n_above_crest": n_above,
        "snd_stab_crest_to_below": stab_crest_to_below,
        "snd_stab_crest_to_above": stab_crest_to_above,
        "snd_vosper_fi": vosper_fi,
        "snd_nd_mtn_height": nd_mtn_h,
        "snd_scorer_ratio": scorer_ratio,
        "snd_crit_layer_rel_crest_m": crit_rel_crest,
        "snd_reverse_shear_flag": reverse_shear_flag,
        "snd_ne_shear_5500_3850": ne_shear,
        "snd_veer_5500_3500_deg": veer_deg,
        "snd_cir": cir,
        "snd_ne_wave_break_idx": ne_wave_break,
        "snd_ne_trapped_wave_idx": ne_trapped_wave,
        "snd_any_wave_amp_idx": any_wave_amp,
    }


def _extract_profile_record(df_p: pd.DataFrame, metrics: dict[str, float]) -> dict[str, Any]:
    """Interpolate vertical profile onto the 26-level SOUNDING_LEVELS_M grid for dashboard JSONs."""
    z = df_p["HGHT"].to_numpy(dtype=float)
    p = df_p["PRES"].to_numpy(dtype=float)
    t_c = df_p["TMPC"].to_numpy(dtype=float)
    td_c = df_p["DWPC"].to_numpy(dtype=float)
    sknt = df_p["SKNT"].to_numpy(dtype=float)
    drct = df_p["DRCT"].to_numpy(dtype=float)

    rad = np.radians(drct)
    u = -sknt * np.sin(rad)
    v = -sknt * np.cos(rad)

    z_min, z_max = float(z[0]), float(z[-1])
    p_out, t_out, td_out, kt_out, d_out = [], [], [], [], []
    td_valid = np.isfinite(td_c)

    for lvl in SOUNDING_LEVELS_M:
        if lvl < z_min - 50.0 or lvl > z_max + 50.0:
            p_out.append(None)
            t_out.append(None)
            td_out.append(None)
            kt_out.append(None)
            d_out.append(None)
            continue
        p_out.append(round(float(np.interp(lvl, z, p)), 1))
        t_out.append(round(float(np.interp(lvl, z, t_c)), 1))
        if np.any(td_valid):
            td_out.append(round(float(np.interp(lvl, z[td_valid], td_c[td_valid])), 1))
        else:
            td_out.append(None)
        ui = float(np.interp(lvl, z, u))
        vi = float(np.interp(lvl, z, v))
        kt_out.append(round(math.hypot(ui, vi), 1))
        d_out.append(round((math.degrees(math.atan2(-ui, -vi)) + 360.0) % 360.0, 0))

    return {
        "p": p_out,
        "t": t_out,
        "td": td_out,
        "kt": kt_out,
        "d": d_out,
        "meta": {
            "w38": round(metrics["snd_wspd_3850m"], 1),
            "dth": round(metrics["snd_slab_dtheta_500m_k"], 1),
            "fi": round(metrics["snd_vosper_fi"], 2),
            "sr": round(metrics["snd_scorer_ratio"], 2),
            "inv_base": round(metrics["snd_inv_base_msl_m"], 0),
        },
    }


def _passes_bufkit_horizon(rows: list[dict], model_key: str) -> bool:
    """Reject HRRR BUFKIT files that stop at 18h (require >= 36h); GFS always passes if non-empty."""
    if not rows:
        return False
    if model_key != "hrrr":
        return True
    leads = [float(r["lead_hours"]) for r in rows if r.get("lead_hours") is not None]
    return bool(leads) and max(leads) >= HRRR_MIN_EXTENDED_LEAD_H


def _fetch_bufkit_cycle_48h(
    model_key: str,
    init_ts: pd.Timestamp,
    max_lead_hours: float,
    allow_live_fallbacks: bool = False,
    extract_profiles: bool = False,
) -> list[dict[str, Any]]:
    """
    Fetch and parse one KFLG BUFKIT cycle.
    For HRRR, only synoptic 6-hourly cycles (00Z/06Z/12Z/18Z) spanning >= 36h are accepted;
    18h intermediate runs are rejected so callers fall back to NaN cleanly.
    """
    init_utc = pd.Timestamp(init_ts)
    init_utc = init_utc.tz_convert("UTC") if init_utc.tzinfo else init_utc.tz_localize("UTC")

    if model_key == "hrrr" and (init_utc.hour % 6 != 0) and not allow_live_fallbacks:
        return []

    lags = (0, 6) if (allow_live_fallbacks and model_key == "hrrr") else ((0, 6, 12) if allow_live_fallbacks else (0,))

    for lag_h in lags:
        probe_ts = init_utc - pd.Timedelta(hours=lag_h)
        if model_key == "hrrr" and (probe_ts.hour % 6 != 0):
            continue

        raw_text = _download_bufkit_text(model_key, probe_ts, allow_live_fallbacks=allow_live_fallbacks)
        if not raw_text:
            continue

        file_init_ts, profiles = _parse_bufkit_blocks(raw_text)
        if file_init_ts is None or not profiles:
            continue

        # In historical mode, verify the file header matches the requested cycle
        if not allow_live_fallbacks and abs((file_init_ts - probe_ts).total_seconds()) > 3600:
            continue
        # In live HRRR mode, reject non-synoptic rolling files (e.g., 01Z/02Z 18h runs)
        if model_key == "hrrr" and (file_init_ts.hour % 6 != 0):
            continue

        rows: list[dict[str, Any]] = []
        for valid_ts, df_p in profiles:
            lead_h = (valid_ts - file_init_ts).total_seconds() / 3600.0
            if lead_h < -0.1 or lead_h > max_lead_hours + 0.1:
                continue
            metrics = _sounding_metrics(df_p)
            if extract_profiles:
                rec = _extract_profile_record(df_p, metrics)
                rows.append({
                    "init_time_utc": file_init_ts,
                    "lead_hours": float(round(lead_h)),
                    "valid_time_utc": valid_ts,
                    "profile_json": json.dumps(rec, separators=(",", ":")),
                })
            else:
                rows.append({
                    "init_time_utc": file_init_ts,
                    "lead_hours": float(round(lead_h)),
                    "valid_time_utc": valid_ts,
                    **metrics,
                })

        if _passes_bufkit_horizon(rows, model_key):
            return rows

    return []


def sync_bufkit(
    model_key: str,
    target_inits: list[pd.Timestamp],
    retention_cutoff_utc: pd.Timestamp,
    force_refresh: bool = False,
    max_workers: int = 6,
) -> pd.DataFrame:
    """Incrementally sync KFLG BUFKIT sounding features (48h-only for HRRR)."""
    cache_name = f"bufkit_{model_key}_{BUFKIT_FEAT_CACHE_VER}"
    bk_cache = load_cache(cache_name, force_refresh=force_refresh)

    clean_inits = sorted({pd.Timestamp(ts).tz_convert("UTC") if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts, tz="UTC") for ts in target_inits})
    if model_key == "hrrr":
        clean_inits = [ts for ts in clean_inits if ts.hour % 6 == 0]
    if not clean_inits:
        return bk_cache

    if not bk_cache.empty and "init_time_utc" in bk_cache.columns:
        cached_inits = set(pd.to_datetime(bk_cache["init_time_utc"], utc=True).dropna().unique())
        bk_min, bk_max = min(cached_inits), max(cached_inits)
        missing = [
            ts for ts in clean_inits
            if ts not in cached_inits
            and (ts >= bk_max - pd.Timedelta(hours=12) or ts <= bk_min - pd.Timedelta(hours=12))
        ]
    else:
        missing = clean_inits

    if not missing and not bk_cache.empty:
        print(
            f"[{model_key.upper()}_BUFKIT] 100% cache hit ({cache_name}): {len(bk_cache):,} rows across "
            f"{bk_cache['init_time_utc'].nunique()} cycles.",
            flush=True,
        )
        return bk_cache

    max_lead = float(MODEL_SPECS[model_key]["max_lead_hours"])
    all_rows: list[dict[str, Any]] = []
    matched = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_bufkit_cycle_48h, model_key, ts, max_lead, False, False): ts for ts in missing}
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                matched += 1
                all_rows.extend(res)

    print(
        f"[{model_key.upper()}_BUFKIT] Fetched {matched}/{len(missing)} extended cycles ({len(all_rows):,} sounding-hours).",
        flush=True,
    )
    new_df = pd.DataFrame(all_rows)
    merged = merge_and_trim(
        bk_cache,
        [new_df] if not new_df.empty else [],
        key_cols=["init_time_utc", "lead_hours"],
        time_col="init_time_utc",
        cutoff_utc=retention_cutoff_utc,
        sort_cols=["init_time_utc", "lead_hours"],
    )
    if not merged.empty and not new_df.empty:
        save_cache(cache_name, merged)
    return merged


def fetch_live_bufkit(model_key: str, init_ts: pd.Timestamp) -> pd.DataFrame:
    max_lead = float(MODEL_SPECS[model_key]["max_lead_hours"])
    rows = _fetch_bufkit_cycle_48h(model_key, init_ts, max_lead, allow_live_fallbacks=True, extract_profiles=False)
    return pd.DataFrame(rows)


def sync_bufkit_profiles(
    model_key: str,
    target_inits: list[pd.Timestamp],
    retention_cutoff_utc: pd.Timestamp,
    force_refresh: bool = False,
    max_workers: int = 6,
) -> pd.DataFrame:
    """Incrementally sync 26-level KFLG BUFKIT visualization profiles for 14-day replay."""
    cache_name = f"bufkit_profiles_{model_key}_{BUFKIT_PROF_CACHE_VER}"
    prof_cache = load_cache(cache_name, force_refresh=force_refresh)

    clean_inits = sorted({pd.Timestamp(ts).tz_convert("UTC") if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts, tz="UTC") for ts in target_inits})
    if model_key == "hrrr":
        clean_inits = [ts for ts in clean_inits if ts.hour % 6 == 0]
    if not clean_inits:
        return prof_cache

    cached_inits = set(pd.to_datetime(prof_cache["init_time_utc"], utc=True).dropna().unique()) if not prof_cache.empty else set()
    missing = [ts for ts in clean_inits if ts not in cached_inits]

    if not missing and not prof_cache.empty:
        return prof_cache

    max_lead = float(MODEL_SPECS[model_key]["max_lead_hours"])
    all_rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_bufkit_cycle_48h, model_key, ts, max_lead, False, True): ts for ts in missing}
        for fut in as_completed(futs):
            res = fut.result()
            if res:
                all_rows.extend(res)

    new_df = pd.DataFrame(all_rows)
    merged = merge_and_trim(
        prof_cache,
        [new_df] if not new_df.empty else [],
        key_cols=["init_time_utc", "lead_hours"],
        time_col="init_time_utc",
        cutoff_utc=retention_cutoff_utc,
        sort_cols=["init_time_utc", "lead_hours"],
    )
    if not merged.empty and not new_df.empty:
        save_cache(cache_name, merged)
    return merged


def fetch_live_bufkit_profiles(model_key: str, init_ts: pd.Timestamp) -> pd.DataFrame:
    max_lead = float(MODEL_SPECS[model_key]["max_lead_hours"])
    rows = _fetch_bufkit_cycle_48h(model_key, init_ts, max_lead, allow_live_fallbacks=True, extract_profiles=True)
    return pd.DataFrame(rows)


def join_bufkit(
    nwp_df: pd.DataFrame,
    bk_df: pd.DataFrame,
    model_key: str,
    is_live: bool = False,
) -> pd.DataFrame:
    """
    Join KFLG BUFKIT sounding features onto NWP rows by (init_time_utc, lead_int)
    or valid_time_utc (live 6h-lagged synoptic fallback).
    Interpolates ONLY short interior gaps (<= 3h); never forward-fills past the end of a sounding.
    Missing hours remain NaN for native LightGBM handling.
    """
    out = nwp_df.copy()
    if bk_df is None or bk_df.empty:
        out["has_bufkit_sounding"] = 0.0
        return out

    bk = bk_df.copy()
    bk["init_time_utc"] = pd.to_datetime(bk["init_time_utc"], utc=True, errors="coerce")
    bk["lead_int"] = pd.to_numeric(bk["lead_hours"], errors="coerce").round().astype("Int64")
    bk = bk.dropna(subset=["init_time_utc", "lead_int"]).drop_duplicates(subset=["init_time_utc", "lead_int"])

    # Guardrail: drop any <36h HRRR cycles even if present
    if model_key == "hrrr" and not bk.empty:
        max_lead_per_init = bk.groupby("init_time_utc")["lead_int"].transform("max")
        bk = bk[max_lead_per_init >= int(HRRR_MIN_EXTENDED_LEAD_H)].copy()

    snd_cols = [c for c in bk.columns if c.startswith("snd_")]
    if bk.empty or not snd_cols:
        out["has_bufkit_sounding"] = 0.0
        return out

    out["init_time_utc"] = pd.to_datetime(out["init_time_utc"], utc=True, errors="coerce")
    out["valid_time_utc"] = pd.to_datetime(out["valid_time_utc"], utc=True, errors="coerce")
    out["lead_int"] = pd.to_numeric(out["lead_hours"], errors="coerce").round().astype("Int64")

    existing_snd = [c for c in out.columns if c.startswith("snd_") or c == "has_bufkit_sounding"]
    if existing_snd:
        out = out.drop(columns=existing_snd)

    merged = out.merge(
        bk[["init_time_utc", "lead_int"] + snd_cols],
        on=["init_time_utc", "lead_int"],
        how="left",
    )

    match_rate = float(merged["snd_wspd_3850m"].notna().mean()) if "snd_wspd_3850m" in merged.columns else 0.0
    if is_live and match_rate < 0.50:
        bk["valid_time_utc"] = bk["init_time_utc"] + pd.to_timedelta(bk["lead_int"].astype(float), unit="h")
        bk_valid = (
            bk.sort_values(["valid_time_utc", "init_time_utc"])
            .drop_duplicates(subset=["valid_time_utc"], keep="last")
        )
        merged = out.merge(
            bk_valid[["valid_time_utc"] + snd_cols],
            on="valid_time_utc",
            how="left",
        )

    merged = merged.sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)
    grp = merged.groupby(["station_id", "init_time_utc"], sort=False)
    for col in snd_cols:
        merged[col] = grp[col].transform(
            lambda s: s.interpolate(method="linear", limit=3, limit_area="inside")
        )

    merged["has_bufkit_sounding"] = (
        merged["snd_wspd_3850m"].notna().astype(float)
        if "snd_wspd_3850m" in merged.columns
        else 0.0
    )
    final_cov = float(merged["has_bufkit_sounding"].mean()) * 100.0
    print(f"[{model_key.upper()}_BUFKIT_JOIN] is_live={is_live} | Sounding coverage={final_cov:.1f}%", flush=True)
    return merged.drop(columns=["lead_int"], errors="ignore")
