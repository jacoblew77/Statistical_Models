import math
import time
from datetime import datetime, timezone
import dynamical_catalog
import numpy as np
import pandas as pd
import xarray as xr
import zarr
from pyproj import CRS, Transformer

from cache_utils import merge_and_trim_df
from progress import log_progress

MPS_TO_MPH = 2.23693629

# Regional 4-point geostrophic cross-stencil centered over Flagstaff / San Francisco Peaks
GEO_CENTER_LAT = 35.25
GEO_CENTER_LON = -111.68
GEO_DLAT_DEG = 1.25  # ~139 km half-spacing N/S
GEO_DLON_DEG = 1.50  # ~136 km half-spacing E/W at 35.25°N
GEO_OMEGA = 7.2921159e-5
GEO_F = 2.0 * GEO_OMEGA * math.sin(math.radians(GEO_CENTER_LAT))
GEO_RHO = 1.00  # Consistent ~2,100 m elevation density (kg/m^3) across train & live

# Modest async concurrency for public AWS Open Data buckets (with retry backoff below)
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
        "nbhd_radius": 2,  # 5x5 grid cells (~15x15 km)
        "single_lead_chunk": True,  # HRRR core chunks all 49 lead hours together
        "init_batch_core": 40,
        "init_batch_virtual": 8,
    },
    "gfs": {
        "core_dataset": "noaa-gfs-forecast",
        "virtual_dataset": "noaa-gfs-forecast-virtual",
        "max_lead_hours": 120,  # Purely hourly 0..120h (5 days)
        "live_probe_lead_hours": 48,
        "min_hourly_replay_steps": 90,
        "projected_xy": False,
        "nbhd_radius": 1,  # 3x3 grid cells (~75x75 km)
        "single_lead_chunk": False,
        "init_batch_core": 48,
        "init_batch_virtual": 8,
    },
}

# Only fast variables from the time-optimized core stores (excludes virtual-only pbl/cape)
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

MODEL_ALLOWED_CORE_KEYS = {
    "hrrr": {
        "gust_sfc",
        "u10",
        "v10",
        "u80",
        "v80",
        "t2m",
        "td2m",
        "rh2m",
        "mslp",
        "swrad",
        "dlwrf",
        "tcc",
        "ceiling",
    },
    "gfs": {
        "gust_sfc",
        "u10",
        "v10",
        "u80",
        "v80",
        "u100",
        "v100",
        "t2m",
        "rh2m",
        "mslp",
        "swrad",
        "dlwrf",
        "tcc",
        "ceiling",
        "t80",
        "p80",
        "pwat",
    },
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


def _get_hrrr_transformers(ds: xr.Dataset) -> tuple[Transformer, Transformer]:
    crs_wkt = None
    if "spatial_ref" in ds:
        crs_wkt = ds["spatial_ref"].attrs.get("crs_wkt") or ds["spatial_ref"].attrs.get("spatial_ref")
    if crs_wkt:
        grid_crs = CRS.from_wkt(crs_wkt)
    else:
        grid_crs = CRS.from_proj4(
            "+proj=lcc +lat_1=38.5 +lat_2=38.5 +lat_0=38.5 +lon_0=-97.5 +x_0=0 +y_0=0 +R=6371229 +units=m +no_defs"
        )
    fwd = Transformer.from_crs("EPSG:4326", grid_crs, always_xy=True)
    inv = Transformer.from_crs(grid_crs, "EPSG:4326", always_xy=True)
    return fwd, inv


def _build_station_geometry(
    ds: xr.Dataset,
    stations: list[dict],
    projected_xy: bool,
    nbhd_radius: int,
) -> dict:
    """
    Build both:
      1. A single contiguous bounding-box slice covering all stations + their local neighborhood halos.
      2. Relative `(row, col)` indices inside that box + grid->Earth wind rotation angles (radians).
    """
    sids = [s["id"] for s in stations]
    rot_angles = np.zeros(len(stations), dtype=float)
    row_indices: list[int] = []
    col_indices: list[int] = []

    if projected_xy:
        row_dim, col_dim = "y", "x"
        fwd, inv = _get_hrrr_transformers(ds)
        x_vals = ds.coords["x"].to_numpy().astype(float)
        y_vals = ds.coords["y"].to_numpy().astype(float)
        n_rows, n_cols = len(y_vals), len(x_vals)

        for idx, st in enumerate(stations):
            sx, sy = fwd.transform(float(st["lon"]), float(st["lat"]))
            ix = int(np.argmin(np.abs(x_vals - sx)))
            iy = int(np.argmin(np.abs(y_vals - sy)))
            col_indices.append(ix)
            row_indices.append(iy)

            gx, gy = x_vals[ix], y_vals[iy]
            lon0, lat0 = inv.transform(gx, gy)
            lon1, lat1 = inv.transform(gx, gy + 1000.0)
            dx_east = (lon1 - lon0) * np.cos(np.deg2rad(lat0))
            dy_north = lat1 - lat0
            rot_angles[idx] = float(np.arctan2(dx_east, dy_north))
    else:
        row_dim, col_dim = "latitude", "longitude"
        lat_vals = ds.coords["latitude"].to_numpy().astype(float)
        lon_vals = ds.coords["longitude"].to_numpy().astype(float)
        n_rows, n_cols = len(lat_vals), len(lon_vals)
        lon_0_360 = bool(np.nanmax(lon_vals) > 185.0)

        for st in stations:
            slat = float(st["lat"])
            slon = float(st["lon"])
            if lon_0_360 and slon < 0.0:
                slon = slon + 360.0
            row_indices.append(int(np.argmin(np.abs(lat_vals - slat))))
            col_indices.append(int(np.argmin(np.abs(lon_vals - slon))))

    r = max(0, int(nbhd_radius))
    r_min = max(0, min(row_indices) - r)
    r_max = min(n_rows - 1, max(row_indices) + r)
    c_min = max(0, min(col_indices) - r)
    c_max = min(n_cols - 1, max(col_indices) + r)

    rel_rows = [ri - r_min for ri in row_indices]
    rel_cols = [ci - c_min for ci in col_indices]

    point_indexer = {
        row_dim: xr.DataArray(row_indices, dims="station", coords={"station": sids}),
        col_dim: xr.DataArray(col_indices, dims="station", coords={"station": sids}),
    }
    box_indexer = {
        row_dim: slice(r_min, r_max + 1),
        col_dim: slice(c_min, c_max + 1),
    }

    return {
        "sids": sids,
        "row_dim": row_dim,
        "col_dim": col_dim,
        "box_indexer": box_indexer,
        "point_indexer": point_indexer,
        "rel_rows": rel_rows,
        "rel_cols": rel_cols,
        "nbhd_radius": r,
        "rot_angles": rot_angles,
    }


def _build_geo_stencil(ds: xr.Dataset, projected_xy: bool) -> dict:
    """
    Build a 4-point regional N/S/E/W cross-stencil around Flagstaff (35.25°N, -111.68°W)
    with exact physical grid-center spacing (`dy_m`, `dx_m`) for geostrophic wind & thermal gradients.
    """
    labels = ["N", "S", "E", "W"]
    targets = [
        (GEO_CENTER_LAT + GEO_DLAT_DEG, GEO_CENTER_LON),
        (GEO_CENTER_LAT - GEO_DLAT_DEG, GEO_CENTER_LON),
        (GEO_CENTER_LAT, GEO_CENTER_LON + GEO_DLON_DEG),
        (GEO_CENTER_LAT, GEO_CENTER_LON - GEO_DLON_DEG),
    ]

    actual_lats: list[float] = []
    actual_lons: list[float] = []

    if projected_xy:
        fwd, inv = _get_hrrr_transformers(ds)
        x_vals = ds.coords["x"].to_numpy().astype(float)
        y_vals = ds.coords["y"].to_numpy().astype(float)
        ix_list, iy_list = [], []
        for t_lat, t_lon in targets:
            sx, sy = fwd.transform(t_lon, t_lat)
            ix = int(np.argmin(np.abs(x_vals - sx)))
            iy = int(np.argmin(np.abs(y_vals - sy)))
            ix_list.append(ix)
            iy_list.append(iy)
            glon, glat = inv.transform(x_vals[ix], y_vals[iy])
            actual_lons.append(float(glon))
            actual_lats.append(float(glat))
        indexer = {
            "x": xr.DataArray(ix_list, dims="stencil", coords={"stencil": labels}),
            "y": xr.DataArray(iy_list, dims="stencil", coords={"stencil": labels}),
        }
    else:
        lat_vals = ds.coords["latitude"].to_numpy().astype(float)
        lon_vals = ds.coords["longitude"].to_numpy().astype(float)
        lon_0_360 = bool(np.nanmax(lon_vals) > 185.0)
        ilat_list, ilon_list = [], []
        for t_lat, t_lon in targets:
            q_lon = t_lon + 360.0 if (lon_0_360 and t_lon < 0.0) else t_lon
            ilat = int(np.argmin(np.abs(lat_vals - t_lat)))
            ilon = int(np.argmin(np.abs(lon_vals - q_lon)))
            ilat_list.append(ilat)
            ilon_list.append(ilon)
            actual_lats.append(float(lat_vals[ilat]))
            glon = float(lon_vals[ilon])
            actual_lons.append(glon - 360.0 if glon > 180.0 else glon)
        indexer = {
            "latitude": xr.DataArray(ilat_list, dims="stencil", coords={"stencil": labels}),
            "longitude": xr.DataArray(ilon_list, dims="stencil", coords={"stencil": labels}),
        }

    dy_m = max(50_000.0, abs(actual_lats[0] - actual_lats[1]) * 111_320.0)
    dx_m = max(
        50_000.0,
        abs(actual_lons[2] - actual_lons[3]) * 111_320.0 * math.cos(math.radians(GEO_CENTER_LAT)),
    )
    return {"indexer": indexer, "dy_m": dy_m, "dx_m": dx_m}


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


def _to_percent(arr: np.ndarray) -> np.ndarray:
    if np.isfinite(arr).any() and float(np.nanmax(arr)) <= 1.5:
        out = arr * 100.0
    else:
        out = arr
    return np.clip(out, 0.0, 100.0)


def _magnus_dewpoint_f(temp_f: np.ndarray, rh_pct: np.ndarray) -> np.ndarray:
    """Compute 2m dewpoint (°F) from 2m temperature (°F) and relative humidity (%) via Magnus formula."""
    t_c = (temp_f - 32.0) * (5.0 / 9.0)
    rh = np.clip(rh_pct, 1.0, 100.0)
    a = 17.625
    b = 243.04
    with np.errstate(invalid="ignore", divide="ignore"):
        gamma = np.log(rh / 100.0) + (a * t_c) / (b + t_c)
        td_c = (b * gamma) / (a - gamma)
    td_f = td_c * 1.8 + 32.0
    return np.where(np.isfinite(t_c) & np.isfinite(rh), np.minimum(td_f, temp_f), np.nan)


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


def _nanmax_last2(arr_4d: np.ndarray) -> np.ndarray:
    """Compute nanmax over the last two spatial axes without all-NaN RuntimeWarnings."""
    flat = arr_4d.reshape(arr_4d.shape[0], arr_4d.shape[1], -1)
    valid = np.isfinite(flat)
    any_valid = valid.any(axis=-1)
    safe = np.where(valid, flat, -np.inf)
    mx = np.max(safe, axis=-1)
    return np.where(any_valid, mx, np.nan)


def _extract_points_from_box(arr_4d: np.ndarray, rel_rows: list[int], rel_cols: list[int]) -> np.ndarray:
    return arr_4d[:, :, rel_rows, rel_cols]


def _extract_nbhd_max_from_box(
    arr_4d: np.ndarray,
    rel_rows: list[int],
    rel_cols: list[int],
    radius: int,
) -> np.ndarray:
    ni, nl, nr, nc = arr_4d.shape
    ns = len(rel_rows)
    out = np.full((ni, nl, ns), np.nan, dtype=float)
    for k, (rk, ck) in enumerate(zip(rel_rows, rel_cols)):
        r0, r1 = max(0, rk - radius), min(nr, rk + radius + 1)
        c0, c1 = max(0, ck - radius), min(nc, ck + radius + 1)
        out[:, :, k] = _nanmax_last2(arr_4d[:, :, r0:r1, c0:c1])
    return out


def _resolve_core_vars(
    ds: xr.Dataset,
    model_key: str,
    allowed_logical_keys: set[str] | None = None,
) -> dict[str, str]:
    allowed = allowed_logical_keys if allowed_logical_keys is not None else MODEL_ALLOWED_CORE_KEYS[model_key]
    resolved: dict[str, str] = {}
    for logical, cands in CORE_VAR_CANDIDATES.items():
        if logical not in allowed:
            continue
        for name in cands:
            if name in ds.data_vars:
                resolved[logical] = name
                break
    return resolved


def _summarize_fallbacks(model_key: str, resolved_vars: dict[str, str]) -> list[str]:
    fallbacks: list[str] = []
    if "gust_sfc" not in resolved_vars:
        fallbacks.append("gust_sfc->nwp_speed_10m")
    if "u80" not in resolved_vars or "v80" not in resolved_vars:
        if "u100" in resolved_vars and "v100" in resolved_vars:
            fallbacks.append("wind_80m->wind_100m")
        else:
            fallbacks.append("wind_80m->wind_10m")
    if model_key == "gfs" or "td2m" not in resolved_vars:
        if "rh2m" in resolved_vars:
            fallbacks.append("td2m->magnus(t2m,rh2m)")
        else:
            fallbacks.append("td2m->NaN")
    missing_allowed = sorted(MODEL_ALLOWED_CORE_KEYS[model_key] - set(resolved_vars.keys()) - {"gust_sfc", "td2m"})
    for mk in missing_allowed:
        fallbacks.append(f"{mk}->absent")
    return fallbacks


def _extract_core_batches(
    ds_core: xr.Dataset,
    stations: list[dict],
    model_key: str,
    init_values: np.ndarray,
    lead_indices: np.ndarray,
    batch_size: int,
    allowed_logical_keys: set[str] | None = None,
    progress_ctx: dict | None = None,
) -> tuple[pd.DataFrame, dict[str, str], list[str]]:
    spec = MODEL_SPECS[model_key]
    geom = _build_station_geometry(
        ds_core,
        stations,
        projected_xy=spec["projected_xy"],
        nbhd_radius=spec["nbhd_radius"],
    )
    geo_stencil = _build_geo_stencil(ds_core, projected_xy=spec["projected_xy"])

    sids = geom["sids"]
    row_dim = geom["row_dim"]
    col_dim = geom["col_dim"]
    rel_rows = geom["rel_rows"]
    rel_cols = geom["rel_cols"]
    nbhd_r = geom["nbhd_radius"]
    rot_angles = geom["rot_angles"]

    resolved_vars = _resolve_core_vars(ds_core, model_key, allowed_logical_keys=allowed_logical_keys)
    fallback_vars = _summarize_fallbacks(model_key, resolved_vars)
    var_list = sorted(set(resolved_vars.values()))
    geo_var_list = sorted({resolved_vars[k] for k in ("mslp", "t2m") if k in resolved_vars})

    lead_all = _lead_coord_to_hours(ds_core.coords["lead_time"])
    use_contiguous_slice = bool(spec["single_lead_chunk"] and len(lead_indices) > 0)
    if use_contiguous_slice:
        slice_lo = int(lead_indices[0])
        slice_hi = int(lead_indices[-1]) + 1
        rel_lead_idx = lead_indices - slice_lo
        lead_hours_sel = lead_all[lead_indices]
    else:
        slice_lo = slice_hi = 0
        rel_lead_idx = None
        lead_hours_sel = lead_all[lead_indices]

    has_real_gust_flag = 1 if "gust_sfc" in resolved_vars else 0
    frames = []
    for b_start in range(0, len(init_values), batch_size):
        b_inits = init_values[b_start : b_start + batch_size]

        if use_contiguous_slice:
            sub_box = (
                ds_core[var_list]
                .sel(init_time=b_inits)
                .isel(lead_time=slice(slice_lo, slice_hi), **geom["box_indexer"])
            )
            loaded = _load_slice_with_retry(sub_box, label=f"{model_key.upper()}_CORE")
            if rel_lead_idx is not None and len(rel_lead_idx) != (slice_hi - slice_lo):
                loaded = loaded.isel(lead_time=rel_lead_idx)
        else:
            sub_box = (
                ds_core[var_list]
                .sel(init_time=b_inits)
                .isel(lead_time=lead_indices, **geom["box_indexer"])
            )
            loaded = _load_slice_with_retry(sub_box, label=f"{model_key.upper()}_CORE")

        loaded = loaded.transpose("init_time", "lead_time", row_dim, col_dim)

        loaded_geo = None
        if geo_var_list:
            if use_contiguous_slice:
                sub_geo = (
                    ds_core[geo_var_list]
                    .sel(init_time=b_inits)
                    .isel(lead_time=slice(slice_lo, slice_hi))
                    .isel(**geo_stencil["indexer"])
                )
                loaded_geo = _load_slice_with_retry(sub_geo, label=f"{model_key.upper()}_GEO")
                if rel_lead_idx is not None and len(rel_lead_idx) != (slice_hi - slice_lo):
                    loaded_geo = loaded_geo.isel(lead_time=rel_lead_idx)
            else:
                sub_geo = (
                    ds_core[geo_var_list]
                    .sel(init_time=b_inits)
                    .isel(lead_time=lead_indices)
                    .isel(**geo_stencil["indexer"])
                )
                loaded_geo = _load_slice_with_retry(sub_geo, label=f"{model_key.upper()}_GEO")
            loaded_geo = loaded_geo.transpose("init_time", "lead_time", "stencil")

        ni, nl, ns = len(b_inits), len(lead_hours_sel), len(sids)
        n_rows = ni * nl * ns

        init_utc = pd.to_datetime(b_inits, utc=True)
        init_grid = np.repeat(init_utc.values, nl * ns)
        lead_grid = np.tile(np.repeat(lead_hours_sel, ns), ni)
        sid_grid = np.tile(np.asarray(sids, dtype=object), ni * nl)

        data: dict[str, np.ndarray | str] = {
            "station_id": sid_grid,
            "nwp_model": model_key,
            "init_time_utc": pd.to_datetime(init_grid, utc=True),
            "lead_hours": lead_grid.astype(float),
            "nwp_has_raw_gust": np.full(n_rows, has_real_gust_flag, dtype=np.int8),
        }

        if "u10" in resolved_vars and "v10" in resolved_vars:
            u10_box = loaded[resolved_vars["u10"]].to_numpy().astype(float)
            v10_box = loaded[resolved_vars["v10"]].to_numpy().astype(float)
            u10 = _extract_points_from_box(u10_box, rel_rows, rel_cols)
            v10 = _extract_points_from_box(v10_box, rel_rows, rel_cols)
            spd10_box_mph = np.hypot(u10_box, v10_box) * MPS_TO_MPH
        else:
            u10 = np.zeros((ni, nl, ns), dtype=float)
            v10 = np.zeros((ni, nl, ns), dtype=float)
            spd10_box_mph = None

        spd10, dir10 = _uv_to_speed_dir_mph(u10, v10, rot_angles)
        data["nwp_speed_10m"] = spd10.reshape(-1)
        data["nwp_dir_10m"] = dir10.reshape(-1)

        if "gust_sfc" in resolved_vars:
            gust_box_mph = loaded[resolved_vars["gust_sfc"]].to_numpy().astype(float) * MPS_TO_MPH
            gust_pt = _extract_points_from_box(gust_box_mph, rel_rows, rel_cols)
            gust_nbhd_max = _extract_nbhd_max_from_box(gust_box_mph, rel_rows, rel_cols, nbhd_r)
        elif spd10_box_mph is not None:
            gust_pt = spd10
            gust_nbhd_max = _extract_nbhd_max_from_box(spd10_box_mph, rel_rows, rel_cols, nbhd_r)
        else:
            gust_pt = spd10
            gust_nbhd_max = spd10

        gust_nbhd_max = np.fmax(gust_nbhd_max, gust_pt)
        gust_nbhd_spread = np.maximum(0.0, gust_nbhd_max - gust_pt)
        data["nwp_gust_surface"] = gust_pt.reshape(-1)
        data["nwp_gust_nbhd_max"] = gust_nbhd_max.reshape(-1)
        data["nwp_gust_nbhd_spread"] = gust_nbhd_spread.reshape(-1)

        spd100 = None
        spd100_box_mph = None
        if "u100" in resolved_vars and "v100" in resolved_vars:
            u100_box = loaded[resolved_vars["u100"]].to_numpy().astype(float)
            v100_box = loaded[resolved_vars["v100"]].to_numpy().astype(float)
            spd100_box_mph = np.hypot(u100_box, v100_box) * MPS_TO_MPH
            u100 = _extract_points_from_box(u100_box, rel_rows, rel_cols)
            v100 = _extract_points_from_box(v100_box, rel_rows, rel_cols)
            spd100, _ = _uv_to_speed_dir_mph(u100, v100, rot_angles)
            data["nwp_speed_100m"] = spd100.reshape(-1)

        if "u80" in resolved_vars and "v80" in resolved_vars:
            u80_box = loaded[resolved_vars["u80"]].to_numpy().astype(float)
            v80_box = loaded[resolved_vars["v80"]].to_numpy().astype(float)
            spd80_box_mph = np.hypot(u80_box, v80_box) * MPS_TO_MPH
            u80 = _extract_points_from_box(u80_box, rel_rows, rel_cols)
            v80 = _extract_points_from_box(v80_box, rel_rows, rel_cols)
            spd80, _ = _uv_to_speed_dir_mph(u80, v80, rot_angles)
            spd80_nbhd_max = _extract_nbhd_max_from_box(spd80_box_mph, rel_rows, rel_cols, nbhd_r)
        elif spd100 is not None and spd100_box_mph is not None:
            spd80 = spd100
            spd80_nbhd_max = _extract_nbhd_max_from_box(spd100_box_mph, rel_rows, rel_cols, nbhd_r)
        else:
            spd80 = spd10
            spd80_nbhd_max = (
                _extract_nbhd_max_from_box(spd10_box_mph, rel_rows, rel_cols, nbhd_r)
                if spd10_box_mph is not None
                else spd10
            )
        spd80_nbhd_max = np.fmax(spd80_nbhd_max, spd80)
        data["nwp_speed_80m"] = spd80.reshape(-1)
        data["nwp_spd80_nbhd_max"] = spd80_nbhd_max.reshape(-1)

        if "t2m" in resolved_vars:
            da_t = loaded[resolved_vars["t2m"]]
            t2m_pt = _extract_points_from_box(da_t.to_numpy().astype(float), rel_rows, rel_cols)
            t2m_f = _to_fahrenheit(t2m_pt, da_t.attrs.get("units")).reshape(-1)
        else:
            t2m_f = np.full(n_rows, np.nan)
        data["nwp_temp_2m"] = t2m_f

        if "rh2m" in resolved_vars:
            rh_pt = _extract_points_from_box(
                loaded[resolved_vars["rh2m"]].to_numpy().astype(float), rel_rows, rel_cols
            )
            rh2m = _to_percent(rh_pt).reshape(-1)
            data["nwp_rh_2m"] = rh2m
        else:
            rh2m = None

        td2m_f = None
        if "td2m" in resolved_vars and model_key != "gfs":
            da_td = loaded[resolved_vars["td2m"]]
            td_pt = _extract_points_from_box(da_td.to_numpy().astype(float), rel_rows, rel_cols)
            cand_td = _to_fahrenheit(td_pt, da_td.attrs.get("units")).reshape(-1)
            if float(np.isnan(cand_td).mean()) <= 0.50:
                td2m_f = cand_td

        if td2m_f is None and rh2m is not None:
            td2m_f = _magnus_dewpoint_f(t2m_f, rh2m)
        elif td2m_f is not None and rh2m is not None and np.isnan(td2m_f).any():
            td_mag = _magnus_dewpoint_f(t2m_f, rh2m)
            td2m_f = np.where(np.isfinite(td2m_f), td2m_f, td_mag)
        elif td2m_f is None:
            td2m_f = np.full(n_rows, np.nan)
        data["nwp_dewpoint_2m"] = td2m_f

        if "mslp" in resolved_vars:
            mslp_pt = _extract_points_from_box(
                loaded[resolved_vars["mslp"]].to_numpy().astype(float), rel_rows, rel_cols
            )
            mslp_hpa = np.where(mslp_pt > 2000.0, mslp_pt / 100.0, mslp_pt)
            data["nwp_mslp"] = mslp_hpa.reshape(-1)
        else:
            data["nwp_mslp"] = np.full(n_rows, 1013.25)

        if "swrad" in resolved_vars:
            sw_pt = _extract_points_from_box(
                loaded[resolved_vars["swrad"]].to_numpy().astype(float), rel_rows, rel_cols
            )
            data["nwp_swrad"] = np.clip(sw_pt, 0.0, 1365.0).reshape(-1)
        else:
            data["nwp_swrad"] = np.zeros(n_rows)

        if "dlwrf" in resolved_vars:
            dlw_pt = _extract_points_from_box(
                loaded[resolved_vars["dlwrf"]].to_numpy().astype(float), rel_rows, rel_cols
            )
            data["nwp_dlwrf"] = np.clip(dlw_pt, 50.0, 650.0).reshape(-1)

        if "tcc" in resolved_vars:
            tcc_pt = _extract_points_from_box(
                loaded[resolved_vars["tcc"]].to_numpy().astype(float), rel_rows, rel_cols
            )
            data["nwp_tcc"] = _to_percent(tcc_pt).reshape(-1)

        if "ceiling" in resolved_vars:
            ceil_pt = _extract_points_from_box(
                loaded[resolved_vars["ceiling"]].to_numpy().astype(float), rel_rows, rel_cols
            ).reshape(-1)
            data["nwp_cloud_ceiling_m"] = np.where((ceil_pt >= 0.0) & (ceil_pt <= 19000.0), ceil_pt, np.nan)

        if "t80" in resolved_vars:
            da_t80 = loaded[resolved_vars["t80"]]
            t80_pt = _extract_points_from_box(da_t80.to_numpy().astype(float), rel_rows, rel_cols)
            data["nwp_temp_80m"] = _to_fahrenheit(t80_pt, da_t80.attrs.get("units")).reshape(-1)

        if "p80" in resolved_vars:
            p80_pt = _extract_points_from_box(
                loaded[resolved_vars["p80"]].to_numpy().astype(float), rel_rows, rel_cols
            )
            p80_hpa = np.where(p80_pt > 2000.0, p80_pt / 100.0, p80_pt)
            data["nwp_pres_80m"] = p80_hpa.reshape(-1)

        if "pwat" in resolved_vars:
            pwat_pt = _extract_points_from_box(
                loaded[resolved_vars["pwat"]].to_numpy().astype(float), rel_rows, rel_cols
            )
            data["nwp_pwat"] = np.clip(pwat_pt, 0.0, 100.0).reshape(-1)

        if loaded_geo is not None and "mslp" in resolved_vars:
            p_raw = loaded_geo[resolved_vars["mslp"]].to_numpy().astype(float)
            p_pa = np.where(p_raw > 2000.0, p_raw, p_raw * 100.0)
            p_n, p_s, p_e, p_w = p_pa[..., 0], p_pa[..., 1], p_pa[..., 2], p_pa[..., 3]
            ug_mps = -(p_n - p_s) / (GEO_RHO * GEO_F * geo_stencil["dy_m"])
            vg_mps = +(p_e - p_w) / (GEO_RHO * GEO_F * geo_stencil["dx_m"])

            geo_u_mph = np.clip(ug_mps * MPS_TO_MPH, -180.0, 180.0)
            geo_v_mph = np.clip(vg_mps * MPS_TO_MPH, -180.0, 180.0)
            geo_wspd_mph = np.clip(np.hypot(geo_u_mph, geo_v_mph), 0.0, 180.0)
            geo_wdir_deg = (np.rad2deg(np.arctan2(-ug_mps, -vg_mps)) + 360.0) % 360.0

            data["geo_u_mph"] = np.repeat(geo_u_mph.reshape(-1), ns)
            data["geo_v_mph"] = np.repeat(geo_v_mph.reshape(-1), ns)
            data["geo_wspd_mph"] = np.repeat(geo_wspd_mph.reshape(-1), ns)
            data["geo_wdir_deg"] = np.repeat(geo_wdir_deg.reshape(-1), ns)
        else:
            data["geo_u_mph"] = np.full(n_rows, np.nan)
            data["geo_v_mph"] = np.full(n_rows, np.nan)
            data["geo_wspd_mph"] = np.full(n_rows, np.nan)
            data["geo_wdir_deg"] = np.full(n_rows, np.nan)

        if loaded_geo is not None and "t2m" in resolved_vars:
            da_gt = loaded_geo[resolved_vars["t2m"]]
            gt_f = _to_fahrenheit(da_gt.to_numpy().astype(float), da_gt.attrs.get("units"))
            dt_dy = (gt_f[..., 0] - gt_f[..., 1]) / (geo_stencil["dy_m"] / 100_000.0)
            dt_dx = (gt_f[..., 2] - gt_f[..., 3]) / (geo_stencil["dx_m"] / 100_000.0)
            grad_t = np.clip(np.hypot(dt_dx, dt_dy), 0.0, 40.0)
            data["geo_grad_t2m_f_per_100km"] = np.repeat(grad_t.reshape(-1), ns)
        else:
            data["geo_grad_t2m_f_per_100km"] = np.full(n_rows, np.nan)

        frames.append(pd.DataFrame(data))

        if progress_ctx is not None:
            progress_ctx["done_batches"] += 1
            progress_ctx["done_inits"] += ni
            b_done = progress_ctx["done_batches"]
            b_tot = progress_ctx["total_batches"]
            every = progress_ctx["log_every"]
            if b_done == 1 or (b_done % every == 0) or b_done >= b_tot:
                log_progress(
                    progress_ctx["tag"],
                    b_done,
                    b_tot,
                    progress_ctx["start_time"],
                    detail=f"{b_done}/{b_tot} batches | {progress_ctx['done_inits']}/{progress_ctx['total_inits']} inits",
                )

        if b_start + batch_size < len(init_values):
            time.sleep(0.15)

    out = pd.concat(frames, ignore_index=True)
    out["valid_time_utc"] = out["init_time_utc"] + pd.to_timedelta(out["lead_hours"], unit="h")
    return out, resolved_vars, fallback_vars


def _attach_virtual_upper_air(
    core_df: pd.DataFrame,
    stations: list[dict],
    model_key: str,
    init_values: np.ndarray,
    upper_air_stride_hours: int = 6,
) -> tuple[pd.DataFrame, list[str]]:
    """
    Optional virtual pressure_level pull (850/700/600/500 hPa). Skipped by default because native-level
    BUFKIT soundings provide higher vertical resolution at a tiny fraction of the download cost.
    """
    spec = MODEL_SPECS[model_key]
    v_id = spec["virtual_dataset"]
    pulled_cols: list[str] = []

    try:
        ds_pl = _open_catalog_dataset(v_id, group="pressure_level")
    except Exception as exc:
        print(
            f"[{model_key.upper()}_PL] Virtual pressure_level store unavailable ({exc}); skipping upper-air.",
            flush=True,
        )
        return core_df, pulled_cols

    try:
        pl_inits_raw = ds_pl.coords["init_time"].values
        target_ns = init_values.astype("datetime64[ns]")
        pl_ns = pl_inits_raw.astype("datetime64[ns]")
        common_inits = pl_inits_raw[np.isin(pl_ns, target_ns)]
        if len(common_inits) == 0:
            return core_df, pulled_cols

        pl_coord_name = "pressure_level" if "pressure_level" in ds_pl.coords else next(
            (c for c in ds_pl.coords if "pressure" in c or "isobaric" in c), None
        )
        if pl_coord_name is None:
            return core_df, pulled_cols

        pl_raw = ds_pl.coords[pl_coord_name].to_numpy().astype(float)
        is_pa = float(np.nanmax(pl_raw)) > 2000.0
        target_map = {}
        for hpa in PL_LEVELS_HPA:
            target_val = float(hpa * 100.0) if is_pa else float(hpa)
            idx_pl = int(np.argmin(np.abs(pl_raw - target_val)))
            tol = 2500.0 if is_pa else 25.0
            if abs(pl_raw[idx_pl] - target_val) <= tol:
                target_map[hpa] = idx_pl
        if not target_map:
            return core_df, pulled_cols

        lead_all = _lead_coord_to_hours(ds_pl.coords["lead_time"])
        max_lead = float(spec["max_lead_hours"])
        stride = max(1, int(upper_air_stride_hours))
        pl_lead_idx = np.where(
            (lead_all >= 0.0) & (lead_all <= max_lead) & (np.rint(lead_all).astype(int) % stride == 0)
        )[0]
        pl_leads = lead_all[pl_lead_idx]

        geom_pl = _build_station_geometry(ds_pl, stations, projected_xy=spec["projected_xy"], nbhd_radius=0)
        spatial_idx = geom_pl["point_indexer"]
        rot_angles = geom_pl["rot_angles"]
        sids = geom_pl["sids"]
        pl_vars = [
            v
            for v in ("wind_u", "wind_v", "temperature", "geopotential_height", "relative_humidity")
            if v in ds_pl.data_vars
        ]
        if not pl_vars:
            return core_df, pulled_cols

        sel_hpas = sorted(target_map.keys())
        sel_pl_indices = [target_map[h] for h in sel_hpas]
        batch_sz = int(spec["init_batch_virtual"])
        total_batches = max(1, math.ceil(len(common_inits) / batch_sz))
        log_every = max(1, total_batches // 8)
        t_pl = time.monotonic()

        pl_frames = []
        done_inits = 0
        for b_num, b_start in enumerate(range(0, len(common_inits), batch_sz), start=1):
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
            done_inits += ni
            row_dict: dict[str, np.ndarray] = {
                "station_id": np.tile(np.asarray(sids, dtype=object), ni * nl),
                "init_time_utc": pd.to_datetime(
                    np.repeat(pd.to_datetime(b_inits, utc=True).values, nl * ns), utc=True
                ),
                "lead_hours": np.tile(np.repeat(pl_leads, ns), ni).astype(float),
            }

            u_all = loaded["wind_u"].to_numpy().astype(float) if "wind_u" in pl_vars else None
            v_all = loaded["wind_v"].to_numpy().astype(float) if "wind_v" in pl_vars else None
            t_all = loaded["temperature"].to_numpy().astype(float) if "temperature" in pl_vars else None
            t_units = loaded["temperature"].attrs.get("units") if "temperature" in pl_vars else None
            gh_all = loaded["geopotential_height"].to_numpy().astype(float) if "geopotential_height" in pl_vars else None
            rh_all = loaded["relative_humidity"].to_numpy().astype(float) if "relative_humidity" in pl_vars else None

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
            if b_num == 1 or b_num % log_every == 0 or b_num == total_batches:
                log_progress(
                    f"{model_key.upper()}_PL",
                    b_num,
                    total_batches,
                    t_pl,
                    detail=f"{b_num}/{total_batches} batches | {done_inits}/{len(common_inits)} inits",
                )
            if b_start + batch_sz < len(common_inits):
                time.sleep(0.2)

        if not pl_frames:
            return core_df, pulled_cols

        pl_df = pd.concat(pl_frames, ignore_index=True)
        pulled_cols = [c for c in pl_df.columns if c.startswith("nwp_")]

        merged = (
            pd.merge(core_df, pl_df, on=["station_id", "init_time_utc", "lead_hours"], how="left")
            .sort_values(["station_id", "init_time_utc", "lead_hours"])
            .reset_index(drop=True)
        )

        if stride > 1 and pulled_cols:
            wdir_cols = [c for c in pulled_cols if "_wdir_" in c]
            scalar_cols = [c for c in pulled_cols if c not in wdir_cols]
            for sc in scalar_cols:
                merged[sc] = merged.groupby(["station_id", "init_time_utc"], sort=False)[sc].transform(
                    lambda s: s.interpolate(method="linear", limit_direction="both")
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
        print(
            f"[{model_key.upper()}_PL] Upper-air extraction skipped due to error ({exc}); continuing with core vars.",
            flush=True,
        )
        return core_df, []


def _log_nwp_diagnostics(
    df: pd.DataFrame,
    model_key: str,
    elapsed_s: float,
    label: str,
    resolved_vars: dict[str, str] | None = None,
    fallback_vars: list[str] | None = None,
) -> None:
    feat_cols = sorted(
        c
        for c in df.columns
        if (c.startswith("nwp_") or c.startswith("geo_")) and c not in {"nwp_model", "nwp_has_raw_gust"}
    )
    miss_summary = {
        c: f"{100.0 * float(df[c].isna().mean()):.1f}%"
        for c in feat_cols
        if df[c].isna().any()
    }
    n_inits = int(df["init_time_utc"].nunique()) if not df.empty else 0
    res_part = f" | resolved={sorted(resolved_vars.keys())}" if resolved_vars is not None else ""
    fb_part = f" | fallbacks={fallback_vars}" if fallback_vars else " | fallbacks=[]"
    print(
        f"[{model_key.upper()}_{label}] Extracted shape={df.shape} across {n_inits} init cycles in {elapsed_s:.1f}s "
        f"| vars({len(feat_cols)})={feat_cols}{res_part}{fb_part} | missing={miss_summary or '0%'}",
        flush=True,
    )


def _probe_live_cycle_ready(
    ds: xr.Dataset,
    stations: list[dict],
    model_key: str,
    raw_init,
    probe_lead_idx: int,
    resolved_vars: dict[str, str],
) -> bool:
    """Fast single-lead probe to skip incomplete in-progress cycles before full 49/121h downloads."""
    probe_var = resolved_vars.get("gust_sfc") or resolved_vars.get("u10")
    if not probe_var:
        return True
    try:
        spec = MODEL_SPECS[model_key]
        geom = _build_station_geometry(ds, stations[:1], projected_xy=spec["projected_xy"], nbhd_radius=0)
        sub = (
            ds[[probe_var]]
            .sel(init_time=np.asarray([raw_init]))
            .isel(lead_time=[probe_lead_idx])
            .isel(**geom["point_indexer"])
        )
        loaded = sub.load()
        arr = loaded[probe_var].to_numpy().astype(float)
        return bool(np.isfinite(arr).all())
    except Exception:
        return False


def fetch_historical_nwp(
    stations: list[dict],
    model_key: str,
    days_back: int = 365,
    train_init_step_hours: int = 12,
    lead_stride_hours: int = 3,
    recent_full_hourly_days: int = 14,
    include_upper_air: bool = False,
    upper_air_stride_hours: int = 6,
    cached_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    Fetch true (init_time, lead_time) historical forecast runs from NOAA AWS via dynamical-catalog,
    with incremental cycle-level Parquet cache support so already-fetched cycles are skipped completely.
    """
    key = model_key.strip().lower()
    if key not in MODEL_SPECS:
        raise ValueError(f"Unsupported model_key '{model_key}'.")
    spec = MODEL_SPECS[key]
    t0 = time.monotonic()

    sids = [s["id"] for s in stations]
    now_utc = pd.Timestamp(datetime.now(timezone.utc))
    start_utc = now_utc - pd.Timedelta(days=max(2, int(days_back)))
    replay_cutoff = now_utc - pd.Timedelta(days=max(0, int(recent_full_hourly_days)))

    init_step = int(train_init_step_hours)
    if init_step not in {6, 12, 24}:
        init_step = 12

    usable_cache = pd.DataFrame()
    cached_any_inits: set[pd.Timestamp] = set()
    cached_hourly_inits: set[pd.Timestamp] = set()

    required_cache_cols = {
        "station_id",
        "init_time_utc",
        "lead_hours",
        "nwp_has_raw_gust",
        "geo_wspd_mph",
        "nwp_dlwrf",
    }
    if cached_df is not None and not cached_df.empty and required_cache_cols.issubset(set(cached_df.columns)):
        if set(sids).issubset(set(cached_df["station_id"].astype(str).unique())):
            usable_cache = cached_df[cached_df["station_id"].isin(sids)].copy()
            usable_cache["init_time_utc"] = pd.to_datetime(usable_cache["init_time_utc"], utc=True)

            per_st_counts = (
                usable_cache.groupby(["init_time_utc", "station_id"])["lead_hours"].nunique().unstack(fill_value=0)
            )
            min_steps = per_st_counts.min(axis=1)
            cached_any_inits = set(min_steps[min_steps >= 10].index)
            cached_hourly_inits = set(min_steps[min_steps >= int(spec["min_hourly_replay_steps"])].index)

    ds_core = _open_catalog_dataset(spec["core_dataset"])
    all_inits_raw = ds_core.coords["init_time"].values
    all_inits = pd.to_datetime(all_inits_raw, utc=True)

    older_mask = (all_inits >= start_utc) & (all_inits < replay_cutoff) & ((all_inits.hour % init_step) == 0)
    recent_mask = (all_inits >= replay_cutoff) & (all_inits <= now_utc) & ((all_inits.hour % 6) == 0)

    target_older_pd = all_inits[older_mask]
    target_older_raw = all_inits_raw[older_mask]
    target_recent_pd = all_inits[recent_mask]
    target_recent_raw = all_inits_raw[recent_mask]

    if len(target_older_raw) == 0 and len(target_recent_raw) == 0:
        raise RuntimeError(f"No {key.upper()} init cycles found between {start_utc} and {now_utc}.")

    miss_older_mask = np.array([ts not in cached_any_inits for ts in target_older_pd], dtype=bool)
    miss_recent_mask = np.array([ts not in cached_hourly_inits for ts in target_recent_pd], dtype=bool)

    older_inits = target_older_raw[miss_older_mask]
    recent_inits = target_recent_raw[miss_recent_mask]

    resolved_vars = _resolve_core_vars(ds_core, key)
    fallback_vars = _summarize_fallbacks(key, resolved_vars)

    if len(older_inits) == 0 and len(recent_inits) == 0 and not usable_cache.empty:
        trimmed = merge_and_trim_df(
            usable_cache,
            [],
            key_cols=["station_id", "init_time_utc", "lead_hours"],
            time_col="init_time_utc",
            cutoff_utc=start_utc,
            sort_cols=["station_id", "init_time_utc", "lead_hours"],
        )
        print(
            f"[{key.upper()}_HIST] 100% cache hit: {len(trimmed):,} rows across "
            f"{trimmed['init_time_utc'].nunique()} cycles (0 Zarr batches fetched).",
            flush=True,
        )
        _log_nwp_diagnostics(
            trimmed,
            key,
            time.monotonic() - t0,
            label="HIST_CACHE",
            resolved_vars=resolved_vars,
            fallback_vars=fallback_vars,
        )
        return trimmed

    lead_all = _lead_coord_to_hours(ds_core.coords["lead_time"])
    max_lead = float(spec["max_lead_hours"])
    idx_1h = np.where((lead_all >= 0.0) & (lead_all <= max_lead) & (np.rint(lead_all).astype(int) % 1 == 0))[0]
    stride = max(1, int(lead_stride_hours))
    idx_strided = np.where((lead_all >= 0.0) & (lead_all <= max_lead) & (np.rint(lead_all).astype(int) % stride == 0))[0]

    batch_sz = int(spec["init_batch_core"])
    n_batches_old = math.ceil(len(older_inits) / batch_sz) if len(older_inits) else 0
    n_batches_rec = math.ceil(len(recent_inits) / batch_sz) if len(recent_inits) else 0
    total_batches = max(1, n_batches_old + n_batches_rec)
    total_inits = len(older_inits) + len(recent_inits)

    cache_note = f" (reusing {len(cached_any_inits)} cached cycles)" if len(cached_any_inits) else ""
    print(
        f"[{key.upper()}_HIST] Fetching {total_inits} init cycles ({len(older_inits)} older @{init_step}h/stride={stride}h "
        f"+ {len(recent_inits)} replay @6h/1h) in {total_batches} batches{cache_note}...",
        flush=True,
    )
    progress_ctx = {
        "tag": f"{key.upper()}_HIST",
        "start_time": t0,
        "done_batches": 0,
        "total_batches": total_batches,
        "done_inits": 0,
        "total_inits": total_inits,
        "log_every": max(1, total_batches // 8),
    }

    new_parts = []
    if len(older_inits) > 0:
        df_old, resolved_vars, fallback_vars = _extract_core_batches(
            ds_core,
            stations,
            key,
            older_inits,
            idx_strided,
            batch_size=batch_sz,
            progress_ctx=progress_ctx,
        )
        new_parts.append(df_old)
    if len(recent_inits) > 0:
        df_rec, resolved_vars, fallback_vars = _extract_core_batches(
            ds_core,
            stations,
            key,
            recent_inits,
            idx_1h,
            batch_size=batch_sz,
            progress_ctx=progress_ctx,
        )
        new_parts.append(df_rec)

    new_df = pd.concat(new_parts, ignore_index=True) if new_parts else pd.DataFrame()
    if include_upper_air and not new_df.empty:
        all_sel_raw = np.concatenate([older_inits, recent_inits])
        new_df, _ = _attach_virtual_upper_air(
            new_df,
            stations=stations,
            model_key=key,
            init_values=all_sel_raw,
            upper_air_stride_hours=upper_air_stride_hours,
        )

    if not new_df.empty:
        new_df = new_df.dropna(subset=["nwp_gust_surface", "nwp_speed_10m"])

    df = merge_and_trim_df(
        usable_cache,
        [new_df] if not new_df.empty else [],
        key_cols=["station_id", "init_time_utc", "lead_hours"],
        time_col="init_time_utc",
        cutoff_utc=start_utc,
        sort_cols=["station_id", "init_time_utc", "lead_hours"],
    )

    _log_nwp_diagnostics(
        df,
        key,
        time.monotonic() - t0,
        label="HIST",
        resolved_vars=resolved_vars,
        fallback_vars=fallback_vars,
    )
    return df


def fetch_live_nwp(
    stations: list[dict],
    model_key: str,
    include_upper_air: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """
    Fetch the latest complete 0..48h (HRRR) or 0..120h (GFS) forecast run from NOAA AWS Zarr.
    Locks live extraction strictly to the canonical logical variables available in the time-optimized
    core training store (including neighborhood max/spread and geostrophic stencil) for 100% parity.
    """
    key = model_key.strip().lower()
    spec = MODEL_SPECS[key]
    t0 = time.monotonic()
    min_valid_steps = 24 if key == "hrrr" else 48

    ds_core = _open_catalog_dataset(spec["core_dataset"])
    canonical_resolved = _resolve_core_vars(ds_core, key)
    canonical_logical = set(canonical_resolved.keys())

    ds_candidates = []
    try:
        ds_candidates.append(("virtual", _open_catalog_dataset(spec["virtual_dataset"])))
    except Exception:
        pass
    ds_candidates.append(("core", ds_core))

    chosen_df = pd.DataFrame()
    chosen_init_utc: pd.Timestamp | None = None
    chosen_raw_init = None
    chosen_source = "core"
    chosen_resolved: dict[str, str] = canonical_resolved
    chosen_fallbacks: list[str] = _summarize_fallbacks(key, canonical_resolved)

    for src_name, ds in ds_candidates:
        all_inits_raw = ds.coords["init_time"].values
        all_inits_pd = pd.to_datetime(all_inits_raw, utc=True)
        syn_mask = (all_inits_pd.hour % 6) == 0
        cand_raw = all_inits_raw[syn_mask][-6:]

        lead_all = _lead_coord_to_hours(ds.coords["lead_time"])
        idx_1h = np.where((lead_all >= 0.0) & (lead_all <= float(spec["max_lead_hours"])))[0]
        probe_idx = int(np.argmin(np.abs(lead_all - float(spec["live_probe_lead_hours"]))))
        ds_resolved = _resolve_core_vars(ds, key, allowed_logical_keys=canonical_logical)

        for raw_init in reversed(cand_raw):
            if not _probe_live_cycle_ready(ds, stations, key, raw_init, probe_idx, ds_resolved):
                continue
            try:
                sub_df, res_v, fb_v = _extract_core_batches(
                    ds,
                    stations,
                    key,
                    np.asarray([raw_init]),
                    idx_1h,
                    batch_size=1,
                    allowed_logical_keys=canonical_logical,
                )
                valid_sub = sub_df.dropna(subset=["nwp_gust_surface", "nwp_speed_10m"])
                steps_per_st = valid_sub.groupby("station_id")["lead_hours"].count()
                if not steps_per_st.empty and int(steps_per_st.min()) >= min_valid_steps:
                    init_ts = pd.Timestamp(pd.to_datetime(raw_init, utc=True))
                    if chosen_init_utc is None or init_ts > chosen_init_utc:
                        chosen_init_utc = init_ts
                        chosen_raw_init = raw_init
                        chosen_df = valid_sub.copy()
                        chosen_source = src_name
                        chosen_resolved = res_v
                        chosen_fallbacks = fb_v
                    break
            except Exception:
                continue
        if chosen_init_utc is not None and src_name == "virtual":
            break

    if chosen_df.empty or chosen_init_utc is None or chosen_raw_init is None:
        raise RuntimeError(f"Could not locate a valid recent {key.upper()} forecast cycle.")

    if include_upper_air:
        chosen_df, _ = _attach_virtual_upper_air(
            chosen_df,
            stations=stations,
            model_key=key,
            init_values=np.asarray([chosen_raw_init]),
            upper_air_stride_hours=3,
        )

    chosen_df = chosen_df.sort_values(["station_id", "lead_hours"]).reset_index(drop=True)
    meta = {
        "model_key": key,
        "source_tier": chosen_source,
        "run_init_utc": chosen_init_utc.isoformat(),
        "run_cycle_z": f"{chosen_init_utc.strftime('%H')}Z",
        "horizon_hours": int(chosen_df["lead_hours"].max()),
        "raw_gust_is_real": bool("gust_sfc" in chosen_resolved),
    }
    _log_nwp_diagnostics(
        chosen_df,
        key,
        time.monotonic() - t0,
        label=f"LIVE_{meta['run_cycle_z']}",
        resolved_vars=chosen_resolved,
        fallback_vars=chosen_fallbacks,
    )
    return chosen_df, meta