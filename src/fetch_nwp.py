import time
from datetime import datetime, timedelta, timezone
import dynamical_catalog
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from pyproj import CRS, Transformer

MPS_TO_MPH = 2.23693629

# Keep Zarr async HTTP concurrency polite for public AWS Open Data buckets
try:
    zarr.config.set({"async.concurrency": 8})
except Exception:
    pass

MODEL_SPECS = {
    "hrrr": {
        "core_dataset": "noaa-hrrr-forecast-48-hour",
        "virtual_dataset": "noaa-hrrr-forecast-48-hour-virtual",
        "max_lead_hours": 48,
        "projected_xy": True,
        "init_batch_core": 32,
        "init_batch_virtual": 8,
    },
    "gfs": {
        "core_dataset": "noaa-gfs-forecast",
        "virtual_dataset": "noaa-gfs-forecast-virtual",
        "max_lead_hours": 120,  # Purely hourly 0..120h (5 days)
        "projected_xy": False,
        "init_batch_core": 40,
        "init_batch_virtual": 8,
    },
}

CORE_VAR_CANDIDATES = {
    "gust_sfc": ["wind_gust_surface"],
    "u10": ["wind_u_10m"],
    "v10": ["wind_v_10m"],
    "u80": ["wind_u_80m", "wind_u_100m"],
    "v80": ["wind_v_80m", "wind_v_100m"],
    "t2m": ["temperature_2m"],
    "td2m": ["dew_point_temperature_2m"],
    "mslp": ["pressure_reduced_to_mean_sea_level", "pressure_surface"],
    "swrad": ["downward_short_wave_radiation_flux_surface"],
    "pbl": ["planetary_boundary_layer_height_surface", "boundary_layer_height_surface", "boundary_layer_height"],
    "cape": [
        "convective_available_potential_energy_surface",
        "convective_available_potential_energy_180_0mb",
        "convective_available_potential_energy_255_0mb",
    ],
}

PL_LEVELS_HPA = (850, 700, 600, 500)


def _open_catalog_dataset(dataset_id: str, group: str | None = None) -> xr.Dataset:
    """Open an Icechunk dataset via dynamical-catalog once with retries and polite kwargs."""
    kwargs = {"chunks": None}
    if group is not None:
        kwargs["group"] = group

    delay = 2.0
    for attempt in range(4):
        try:
            try:
                return dynamical_catalog.open(dataset_id, **kwargs)
            except TypeError:
                kwargs.pop("chunks", None)
                return dynamical_catalog.open(dataset_id, **kwargs)
        except Exception as exc:
            if attempt == 3:
                raise
            print(
                f"[NWP] Open retry {attempt + 1}/4 for '{dataset_id}' (group={group}): {exc} -> sleeping {delay:.1f}s",
                flush=True,
            )
            time.sleep(delay)
            delay *= 2.0
    raise RuntimeError(f"Failed to open {dataset_id}")


def _load_slice_with_retry(ds_slice: xr.Dataset, label: str, max_retries: int = 4) -> xr.Dataset:
    delay = 2.0
    for attempt in range(max_retries):
        try:
            return ds_slice.load()
        except Exception as exc:
            if attempt + 1 == max_retries:
                raise RuntimeError(f"[{label}] Zarr load failed after {max_retries} attempts: {exc}") from exc
            print(
                f"[{label}] Transient read error (attempt {attempt + 1}/{max_retries}): {exc}; retrying in {delay:.1f}s...",
                flush=True,
            )
            time.sleep(delay)
            delay *= 2.0
    return ds_slice


def _build_station_selector(ds: xr.Dataset, stations: list[dict], projected_xy: bool) -> tuple[dict, np.ndarray]:
    """
    Build vectorized 1D station indexers so xarray extracts (init_time, lead_time, station)
    directly from the single shared spatial chunk, plus grid->Earth rotation angles (radians).
    """
    sids = [s["id"] for s in stations]
    rot_angles = np.zeros(len(stations), dtype=float)

    if projected_xy:
        crs_wkt = None
        if "spatial_ref" in ds:
            crs_wkt = ds["spatial_ref"].attrs.get("crs_wkt") or ds["spatial_ref"].attrs.get("spatial_ref")
        if crs_wkt:
            grid_crs = CRS.from_wkt(crs_wkt)
        else:
            # Standard NOAA HRRR Lambert Conformal Conic fallback
            grid_crs = CRS.from_proj4(
                "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"
            )

        fwd = Transformer.from_crs("EPSG:4326", grid_crs, always_xy=True)
        inv = Transformer.from_crs(grid_crs, "EPSG:4326", always_xy=True)

        x_vals = ds.coords["x"].to_numpy(dtype=float)
        y_vals = ds.coords["y"].to_numpy(dtype=float)
        ix_list, iy_list = [], []

        for idx, st in enumerate(stations):
            sx, sy = fwd.transform(float(st["lon"]), float(st["lat"]))
            ix = int(np.argmin(np.abs(x_vals - sx)))
            iy = int(np.argmin(np.abs(y_vals - sy)))
            ix_list.append(ix)
            iy_list.append(iy)

            # Compute clockwise azimuth of grid +y relative to true North at this grid cell
            gx, gy = x_vals[ix], y_vals[iy]
            lon0, lat0 = inv.transform(gx, gy)
            lon1, lat1 = inv.transform(gx, gy + 1000.0)
            dx_east = (lon1 - lon0) * np.cos(np.deg2rad(lat0))
            dy_north = lat1 - lat0
            rot_angles[idx] = float(np.arctan2(dx_east, dy_north))

        indexer = {
            "x": xr.DataArray(ix_list, dims="station", coords={"station": sids}),
            "y": xr.DataArray(iy_list, dims="station", coords={"station": sids}),
        }
        return indexer, rot_angles

    # Geographic lat/lon grid (GFS)
    lat_vals = ds.coords["latitude"].to_numpy(dtype=float)
    lon_vals = ds.coords["longitude"].to_numpy(dtype=float)
    lon_0_360 = bool(np.nanmax(lon_vals) > 185.0)

    ilat_list, ilon_list = [], []
    for st in stations:
        slat = float(st["lat"])
        slon = float(st["lon"])
        if lon_0_360 and slon < 0.0:
            slon = slon + 360.0
        ilat_list.append(int(np.argmin(np.abs(lat_vals - slat))))
        ilon_list.append(int(np.argmin(np.abs(lon_vals - slon))))

    indexer = {
        "latitude": xr.DataArray(ilat_list, dims="station", coords={"station": sids}),
        "longitude": xr.DataArray(ilon_list, dims="station", coords={"station": sids}),
    }
    return indexer, rot_angles


def _lead_coord_to_hours(lead_coord: xr.DataArray) -> np.ndarray:
    vals = lead_coord.values
    if np.issubdtype(vals.dtype, np.timedelta64):
        return (vals / np.timedelta64(1, "h")).astype(float)
    return vals.astype(float)


def _to_fahrenheit(arr: np.ndarray, units_attr: str | None = None) -> np.ndarray:
    u = (units_attr or "").lower()
    if "kelvin" in u or u == "k" or (np.isfinite(arr).any() and float(np.nanmedian(arr)) > 170.0):
        c = arr - 273.15
    else:
        c = arr
    return c * 1.8 + 32.0


def _uv_to_speed_dir_mph(
    u_mps: np.ndarray,
    v_mps: np.ndarray,
    rot_angle_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert (u, v) in m/s with shape (..., station) to speed (mph) and true meteorological
    compass direction (degrees from which wind blows, 0=N, 90=E).
    """
    spd_mph = np.hypot(u_mps, v_mps) * MPS_TO_MPH
    cos_a = np.cos(rot_angle_rad)
    sin_a = np.sin(rot_angle_rad)
    u_earth = u_mps * cos_a + v_mps * sin_a
    v_earth = -u_mps * sin_a + v_mps * cos_a
    wdir_deg = (np.rad2deg(np.arctan2(-u_earth, -v_earth)) + 360.0) % 360.0
    return spd_mph, wdir_deg


def _pick_first_var(ds: xr.Dataset, candidates: list[str]) -> str | None:
    for name in candidates:
        if name in ds.data_vars:
            return name
    return None


def _extract_core_batches(
    ds_core: xr.Dataset,
    stations: list[dict],
    model_key: str,
    init_values: np.ndarray,
    lead_indices: np.ndarray,
    batch_size: int,
) -> tuple[pd.DataFrame, dict[str, str]]:
    spec = MODEL_SPECS[model_key]
    spatial_idx, rot_angles = _build_station_selector(ds_core, stations, projected_xy=spec["projected_xy"])
    sids = [s["id"] for s in stations]

    resolved_vars: dict[str, str] = {}
    for logical, cands in CORE_VAR_CANDIDATES.items():
        found = _pick_first_var(ds_core, cands)
        if found:
            resolved_vars[logical] = found

    var_list = sorted(set(resolved_vars.values()))
    lead_hours_all = _lead_coord_to_hours(ds_core.coords["lead_time"])[lead_indices]

    frames = []
    for b_start in range(0, len(init_values), batch_size):
        b_inits = init_values[b_start : b_start + batch_size]
        sub = ds_core[var_list].sel(init_time=b_inits).isel(lead_time=lead_indices).isel(**spatial_idx)
        loaded = _load_slice_with_retry(sub, label=f"{model_key.upper()}_CORE")

        # Ensure standard dimension order: (init_time, lead_time, station)
        loaded = loaded.transpose("init_time", "lead_time", "station")
        ni, nl, ns = len(b_inits), len(lead_hours_all), len(sids)

        init_utc = pd.to_datetime(b_inits, utc=True)
        init_grid = np.repeat(init_utc.values, nl * ns)
        lead_grid = np.tile(np.repeat(lead_hours_all, ns), ni)
        sid_grid = np.tile(np.asarray(sids, dtype=object), ni * nl)

        data: dict[str, np.ndarray | str] = {
            "station_id": sid_grid,
            "nwp_model": model_key,
            "init_time_utc": pd.to_datetime(init_grid, utc=True),
            "lead_hours": lead_grid.astype(float),
        }

        u10 = loaded[resolved_vars["u10"]].to_numpy(dtype=float) if "u10" in resolved_vars else np.zeros((ni, nl, ns))
        v10 = loaded[resolved_vars["v10"]].to_numpy(dtype=float) if "v10" in resolved_vars else np.zeros((ni, nl, ns))
        spd10, dir10 = _uv_to_speed_dir_mph(u10, v10, rot_angles)
        data["nwp_speed_10m"] = spd10.reshape(-1)
        data["nwp_dir_10m"] = dir10.reshape(-1)

        if "gust_sfc" in resolved_vars:
            gust_mph = loaded[resolved_vars["gust_sfc"]].to_numpy(dtype=float) * MPS_TO_MPH
            data["nwp_gust_surface"] = gust_mph.reshape(-1)
        else:
            data["nwp_gust_surface"] = spd10.reshape(-1)

        if "u80" in resolved_vars and "v80" in resolved_vars:
            u80 = loaded[resolved_vars["u80"]].to_numpy(dtype=float)
            v80 = loaded[resolved_vars["v80"]].to_numpy(dtype=float)
            spd80, _ = _uv_to_speed_dir_mph(u80, v80, rot_angles)
            data["nwp_speed_80m"] = spd80.reshape(-1)
        else:
            data["nwp_speed_80m"] = spd10.reshape(-1)

        if "t2m" in resolved_vars:
            da_t = loaded[resolved_vars["t2m"]]
            data["nwp_temp_2m"] = _to_fahrenheit(da_t.to_numpy(dtype=float), da_t.attrs.get("units")).reshape(-1)
        else:
            data["nwp_temp_2m"] = np.full(ni * nl * ns, np.nan)

        if "td2m" in resolved_vars:
            da_td = loaded[resolved_vars["td2m"]]
            data["nwp_dewpoint_2m"] = _to_fahrenheit(da_td.to_numpy(dtype=float), da_td.attrs.get("units")).reshape(-1)
        else:
            data["nwp_dewpoint_2m"] = np.full(ni * nl * ns, np.nan)

        if "mslp" in resolved_vars:
            mslp_raw = loaded[resolved_vars["mslp"]].to_numpy(dtype=float)
            mslp_hpa = np.where(mslp_raw > 2000.0, mslp_raw / 100.0, mslp_raw)
            data["nwp_mslp"] = mslp_hpa.reshape(-1)
        else:
            data["nwp_mslp"] = np.full(ni * nl * ns, 1013.25)

        if "swrad" in resolved_vars:
            sw = np.clip(loaded[resolved_vars["swrad"]].to_numpy(dtype=float), 0.0, 1365.0)
            data["nwp_swrad"] = sw.reshape(-1)
        else:
            data["nwp_swrad"] = np.zeros(ni * nl * ns)

        if "pbl" in resolved_vars:
            data["nwp_pbl_h_m"] = loaded[resolved_vars["pbl"]].to_numpy(dtype=float).reshape(-1)
        if "cape" in resolved_vars:
            data["nwp_cape"] = loaded[resolved_vars["cape"]].to_numpy(dtype=float).reshape(-1)

        frames.append(pd.DataFrame(data))
        if b_start + batch_size < len(init_values):
            time.sleep(0.2)

    out = pd.concat(frames, ignore_index=True)
    out["valid_time_utc"] = out["init_time_utc"] + pd.to_timedelta(out["lead_hours"], unit="h")
    return out, resolved_vars


def _attach_virtual_upper_air(
    core_df: pd.DataFrame,
    stations: list[dict],
    model_key: str,
    init_values: np.ndarray,
    upper_air_stride_hours: int = 3,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Pull 850/700/600/500 hPa winds, temps, heights, and RH from the virtual pressure_level group.
    Uses a polite lead stride (default 3h) and linearly interpolates along lead_hours within each
    (station_id, init_time_utc) trajectory so zero future init runs ever leak.
    """
    spec = MODEL_SPECS[model_key]
    v_id = spec["virtual_dataset"]
    pulled_cols: list[str] = []

    try:
        ds_pl = _open_catalog_dataset(v_id, group="pressure_level")
    except Exception as exc:
        print(f"[{model_key.upper()}_PL] Virtual pressure_level store unavailable ({exc}); using surface/80m fallbacks.", flush=True)
        return core_df, pulled_cols

    try:
        # Match available init_times in the virtual store
        avail_inits = pd.Index(ds_pl.coords["init_time"].values)
        common_inits = avail_inits.intersection(pd.Index(init_values)).values
        if len(common_inits) == 0:
            return core_df, pulled_cols

        # Determine pressure_level coordinate units (hPa vs Pa)
        pl_coord_name = "pressure_level" if "pressure_level" in ds_pl.coords else next(
            (c for c in ds_pl.coords if "pressure" in c or "isobaric" in c), None
        )
        if pl_coord_name is None:
            return core_df, pulled_cols

        pl_raw = ds_pl.coords[pl_coord_name].to_numpy(dtype=float)
        is_pa = float(np.nanmax(pl_raw)) > 2000.0
        target_Map = {}
        for hpa in PL_LEVELS_HPA:
            target_val = float(hpa * 100.0) if is_pa else float(hpa)
            idx_pl = int(np.argmin(np.abs(pl_raw - target_val)))
            tol = 2500.0 if is_pa else 25.0
            if abs(pl_raw[idx_pl] - target_val) <= tol:
                target_Map[hpa] = idx_pl
        if not target_Map:
            return core_df, pulled_cols

        lead_all = _lead_coord_to_hours(ds_pl.coords["lead_time"])
        max_lead = float(spec["max_lead_hours"])
        stride = max(1, int(upper_air_stride_hours))
        pl_lead_idx = np.where((lead_all >= 0.0) & (lead_all <= max_lead) & (np.rint(lead_all).astype(int) % stride == 0))[0]
        pl_leads = lead_all[pl_lead_idx]

        spatial_idx, rot_angles = _build_station_selector(ds_pl, stations, projected_xy=spec["projected_xy"])
        sids = [s["id"] for s in stations]

        pl_vars = [v for v in ("wind_u", "wind_v", "temperature", "geopotential_height", "relative_humidity") if v in ds_pl.data_vars]
        if not pl_vars:
            return core_df, pulled_cols

        sel_pl_indices = [target_Map[h] for h in sorted(target_Map.keys())]
        sel_hpas = sorted(target_Map.keys())
        batch_sz = int(spec["init_batch_virtual"])

        pl_frames = []
        for b_start in range(0, len(common_inits), batch_sz):
            b_inits = common_inits[b_start : b_start + batch_sz]
            sub = (
                ds_pl[pl_vars]
                .sel(init_time=b_inits)
                .isel(lead_time=pl_lead_idx, **{pl_coord_name: sel_pl_indices})
                .isel(**spatial_idx)
            )
            loaded = _load_slice_with_retry(sub, label=f"{model_key.upper()}_PL")
            loaded = loaded.transpose("init_time", "lead_time", "station", pl_coord_name)

            ni, nl, ns = len(b_inits), len(pl_leads), len(sids)
            row_dict: dict[str, np.ndarray] = {
                "station_id": np.tile(np.asarray(sids, dtype=object), ni * nl),
                "init_time_utc": pd.to_datetime(np.repeat(pd.to_datetime(b_inits, utc=True).values, nl * ns), utc=True),
                "lead_hours": np.tile(np.repeat(pl_leads, ns), ni).astype(float),
            }

            u_all = loaded["wind_u"].to_numpy(dtype=float) if "wind_u" in pl_vars else None
            v_all = loaded["wind_v"].to_numpy(dtype=float) if "wind_v" in pl_vars else None
            t_all = loaded["temperature"].to_numpy(dtype=float) if "temperature" in pl_vars else None
            t_units = loaded["temperature"].attrs.get("units") if "temperature" in pl_vars else None
            gh_all = loaded["geopotential_height"].to_numpy(dtype=float) if "geopotential_height" in pl_vars else None
            rh_all = loaded["relative_humidity"].to_numpy(dtype=float) if "relative_humidity" in pl_vars else None

            for p_pos, hpa in enumerate(sel_hpas):
                if u_all is not None and v_all is not None:
                    wspd, wdir = _uv_to_speed_dir_mph(u_all[..., p_pos], v_all[..., p_pos], rot_angles)
                    row_dict[f"nwp_wspd_{hpa}"] = wspd.reshape(-1)
                    row_dict[f"nwp_wdir_{hpa}"] = wdir.reshape(-1)
                if t_all is not None:
                    row_dict[f"nwp_temp_{hpa}"] = _to_fahrenheit(t_all[..., p_pos], t_units).reshape(-1)
                if gh_all is not None and hpa in {700, 500}:
                    row_dict[f"nwp_gph_{hpa}"] = gh_all[..., p_pos].reshape(-1)
                if rh_all is not None and hpa == 700:
                    row_dict["nwp_rh_700"] = rh_all[..., p_pos].reshape(-1)

            pl_frames.append(pd.DataFrame(row_dict))
            if b_start + batch_sz < len(common_inits):
                time.sleep(0.25)

        if not pl_frames:
            return core_df, pulled_cols

        pl_df = pd.concat(pl_frames, ignore_index=True)
        pulled_cols = [c for c in pl_df.columns if c.startswith("nwp_")]

        merged = pd.merge(
            core_df,
            pl_df,
            on=["station_id", "init_time_utc", "lead_hours"],
            how="left",
        ).sort_values(["station_id", "init_time_utc", "lead_hours"]).reset_index(drop=True)

        # Interpolate smoothly along lead_hours strictly inside each (station_id, init_time_utc) forecast run
        if stride > 1 and pulled_cols:
            wdir_cols = [c for c in pulled_cols if "_wdir_" in c]
            scalar_cols = [c for c in pulled_cols if c not in wdir_cols]
            if scalar_cols:
                merged[scalar_cols] = (
                    merged.groupby(["station_id", "init_time_utc"], sort=False)[scalar_cols]
                    .transform(lambda g: g.interpolate(method="linear", limit_direction="both"))
                )
            for dc in wdir_cols:
                rad = np.deg2rad(merged[dc].to_numpy(dtype=float))
                merged["_s"] = np.sin(rad)
                merged["_c"] = np.cos(rad)
                s_i = merged.groupby(["station_id", "init_time_utc"], sort=False)["_s"].transform(
                    lambda s: s.interpolate(method="linear", limit_direction="both")
                )
                c_i = merged.groupby(["station_id", "init_time_utc"], sort=False)["_c"].transform(
                    lambda s: s.interpolate(method="linear", limit_direction="both")
                )
                merged[dc] = (np.rad2deg(np.arctan2(s_i, c_i)) + 360.0) % 360.0
            merged = merged.drop(columns=["_s", "_c"], errors="ignore")

        return merged, pulled_cols
    except Exception as exc:
        print(f"[{model_key.upper()}_PL] Upper-air extraction skipped due to error ({exc}); continuing with core vars.", flush=True)
        return core_df, []


def _log_nwp_diagnostics(df: pd.DataFrame, model_key: str, elapsed_s: float, label: str) -> None:
    nwp_cols = sorted(c for c in df.columns if c.startswith("nwp_") and c != "nwp_model")
    miss_summary = {
        c: f"{100.0 * float(df[c].isna().mean()):.1f}%"
        for c in nwp_cols
        if df[c].isna().any()
    }
    n_inits = int(df["init_time_utc"].nunique()) if not df.empty else 0
    print(
        f"[{model_key.upper()}_{label}] Extracted shape={df.shape} across {n_inits} init cycles in {elapsed_s:.1f}s "
        f"| vars({len(nwp_cols)})={nwp_cols} | missing={miss_summary or '0%'}",
        flush=True,
    )


def fetch_historical_nwp(
    stations: list[dict],
    model_key: str,
    days_back: int = 60,
    lead_stride_hours: int = 3,
    recent_full_hourly_days: int = 14,
    include_upper_air: bool = True,
    upper_air_stride_hours: int = 6,
) -> pd.DataFrame:
    """
    Fetch true (init_time, lead_time) historical forecast runs from NOAA AWS via dynamical-catalog.
    - Older training runs use `lead_stride_hours` (default 3h) to keep pilot memory small and fast.
    - The most recent `recent_full_hourly_days` (default 14d) are pulled at full 1-hour resolution so the
      dashboard's Historical Init Replay has crisp hourly trajectories with zero extra API passes.
    """
    key = model_key.strip().lower()
    if key not in MODEL_SPECS:
        raise ValueError(f"Unsupported model_key '{model_key}'.")
    spec = MODEL_SPECS[key]
    t0 = time.monotonic()

    ds_core = _open_catalog_dataset(spec["core_dataset"])
    all_inits = pd.to_datetime(ds_core.coords["init_time"].values, utc=True)

    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    start_utc = now_utc - pd.Timedelta(days=max(2, int(days_back)))
    # Restrict strictly to 6-hourly synoptic cycles (00Z / 06Z / 12Z / 18Z)
    mask = (all_inits >= start_utc) & (all_inits <= now_utc) & ((all_inits.hour % 6) == 0)
    sel_inits_pd = all_inits[mask]
    if len(sel_inits_pd) == 0:
        raise RuntimeError(f"No {key.upper()} init cycles found between {start_utc} and {now_utc}.")

    lead_all = _lead_coord_to_hours(ds_core.coords["lead_time"])
    max_lead = float(spec["max_lead_hours"])
    idx_1h = np.where((lead_all >= 0.0) & (lead_all <= max_lead) & (np.rint(lead_all).astype(int) % 1 == 0))[0]
    stride = max(1, int(lead_stride_hours))
    idx_strided = np.where((lead_all >= 0.0) & (lead_all <= max_lead) & (np.rint(lead_all).astype(int) % stride == 0))[0]

    replay_cutoff = now_utc - pd.Timedelta(days=max(0, int(recent_full_hourly_days)))
    older_mask = sel_inits_pd < replay_cutoff
    recent_mask = ~older_mask

    raw_inits = ds_core.coords["init_time"].values[mask]
    parts = []
    if older_mask.any():
        df_old, _ = _extract_core_batches(
            ds_core, stations, key, raw_inits[older_mask], idx_strided, batch_size=spec["init_batch_core"]
        )
        parts.append(df_old)
    if recent_mask.any():
        df_rec, _ = _extract_core_batches(
            ds_core, stations, key, raw_inits[recent_mask], idx_1h, batch_size=spec["init_batch_core"]
        )
        parts.append(df_rec)

    df = pd.concat(parts, ignore_index=True)

    if include_upper_air:
        df, _ = _attach_virtual_upper_air(
            df,
            stations=stations,
            model_key=key,
            init_values=raw_inits,
            upper_air_stride_hours=upper_air_stride_hours,
        )

    # Drop completely unpopulated trailing cycles (e.g., an in-progress ingest cycle of all NaNs)
    df = df.dropna(subset=["nwp_gust_surface", "nwp_speed_10m"]).sort_values(
        ["station_id", "init_time_utc", "lead_hours"]
    ).reset_index(drop=True)

    _log_nwp_diagnostics(df, key, time.monotonic() - t0, label="HIST")
    return df


def fetch_live_nwp(
    stations: list[dict],
    model_key: str,
    include_upper_air: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    Fetch the latest complete 0..48h (HRRR) or 0..120h (GFS) forecast run from NOAA AWS Zarr.
    Checks the low-latency virtual store first so operational forecasts reflect the freshest NOAA cycle,
    falling back seamlessly to the time-optimized store if needed.
    """
    key = model_key.strip().lower()
    spec = MODEL_SPECS[key]
    t0 = time.monotonic()
    min_valid_steps = 24 if key == "hrrr" else 48

    ds_candidates = []
    try:
        ds_candidates.append(("virtual", _open_catalog_dataset(spec["virtual_dataset"])))
    except Exception:
        pass
    ds_candidates.append(("core", _open_catalog_dataset(spec["core_dataset"])))

    chosen_df = pd.DataFrame()
    chosen_init_utc: pd.Timestamp | None = None
    chosen_source = "core"

    for src_name, ds in ds_candidates:
        all_inits_raw = ds.coords["init_time"].values
        all_inits_pd = pd.to_datetime(all_inits_raw, utc=True)
        syn_mask = (all_inits_pd.hour % 6) == 0 if key == "gfs" else np.ones(len(all_inits_pd), dtype=bool)
        cand_raw = all_inits_raw[syn_mask][-6:]  # Inspect up to the last 6 cycles from newest backwards

        lead_all = _lead_coord_to_hours(ds.coords["lead_time"])
        idx_1h = np.where((lead_all >= 0.0) & (lead_all <= float(spec["max_lead_hours"])))[0]

        for raw_init in reversed(cand_raw):
            try:
                sub_df, _ = _extract_core_batches(ds, stations, key, np.asarray([raw_init]), idx_1h, batch_size=1)
                valid_sub = sub_df.dropna(subset=["nwp_gust_surface", "nwp_speed_10m"])
                steps_per_st = valid_sub.groupby("station_id")["lead_hours"].count()
                if not steps_per_st.empty and int(steps_per_st.min()) >= min_valid_steps:
                    init_ts = pd.Timestamp(pd.to_datetime(raw_init, utc=True))
                    if chosen_init_utc is None or init_ts > chosen_init_utc:
                        chosen_init_utc = init_ts
                        chosen_df = valid_sub.copy()
                        chosen_source = src_name
                    break
            except Exception:
                continue
        if chosen_init_utc is not None and src_name == "virtual":
            break

    if chosen_df.empty or chosen_init_utc is None:
        raise RuntimeError(f"Could not locate a valid recent {key.upper()} forecast cycle.")

    if include_upper_air:
        raw_arr = np.asarray([chosen_init_utc.tz_localize(None).to_datetime64()])
        chosen_df, _ = _attach_virtual_upper_air(
            chosen_df,
            stations=stations,
            model_key=key,
            init_values=raw_arr,
            upper_air_stride_hours=3,
        )

    chosen_df = chosen_df.sort_values(["station_id", "lead_hours"]).reset_index(drop=True)
    meta = {
        "model_key": key,
        "source_tier": chosen_source,
        "run_init_utc": chosen_init_utc.isoformat(),
        "run_cycle_z": f"{chosen_init_utc.strftime('%H')}Z",
        "horizon_hours": int(chosen_df["lead_hours"].max()),
    }
    _log_nwp_diagnostics(chosen_df, key, time.monotonic() - t0, label=f"LIVE_{meta['run_cycle_z']}")
    return chosen_df, meta