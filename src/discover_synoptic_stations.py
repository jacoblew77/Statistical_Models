import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import requests


METADATA_URL = "https://api.synopticdata.com/v2/stations/metadata"

NETWORK_GROUPS = (
    "ASOS_AWOS",
    "RAWS",
    "RWIS",
    "CWOP",
    "MOUNTAIN_MESONET",
    "OTHER",
)


def classify_network_group(raw_net: str | None, name: str = "") -> str:
    s = f"{raw_net or ''} {name or ''}".strip().upper()
    if not s:
        return "OTHER"
    if "ASOS" in s or "AWOS" in s or s in {"1", "2"}:
        return "ASOS_AWOS"
    if "RAWS" in s or "NFDRS" in s or s in {"3"}:
        return "RAWS"
    if "RWIS" in s or "ADOT" in s or "DOT" in s or "ROAD" in s:
        return "RWIS"
    if "CWOP" in s or "APRS" in s or "MADIS" in s:
        return "CWOP"
    if any(k in s for k in ("AVALANCHE", "SNOWBOWL", "PEAK", "RIDGE", "ALPINE", "MESONET", "MOUNTAIN")):
        return "MOUNTAIN_MESONET"
    return "OTHER"


def _parse_iso_dt(val: str | None) -> datetime | None:
    if not val:
        return None
    try:
        cleaned = str(val).replace("Z", "+00:00")
        dt = datetime.fromisoformat(cleaned)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _years_between(start_dt: datetime | None, end_dt: datetime | None) -> float:
    if start_dt is None:
        return 0.0
    effective_end = end_dt or datetime.now(timezone.utc)
    days = max(0.0, (effective_end - start_dt).total_seconds() / 86400.0)
    return round(days / 365.25, 2)


def _gust_por_years(station_obj: dict) -> tuple[float, bool]:
    """Return (gust_por_years, has_explicit_gust_sensor_record)."""
    sensor_vars = station_obj.get("SENSOR_VARIABLES") or {}
    earliest_gust: datetime | None = None
    latest_gust: datetime | None = None
    found_gust_key = False

    if isinstance(sensor_vars, dict):
        for var_name, v_meta in sensor_vars.items():
            if "gust" not in str(var_name).lower():
                continue
            found_gust_key = True
            if isinstance(v_meta, dict):
                for _, inst_meta in v_meta.items():
                    if isinstance(inst_meta, dict):
                        pr = inst_meta.get("period_of_record") or {}
                        s_dt = _parse_iso_dt(pr.get("start"))
                        e_dt = _parse_iso_dt(pr.get("end"))
                        if s_dt and (earliest_gust is None or s_dt < earliest_gust):
                            earliest_gust = s_dt
                        if e_dt and (latest_gust is None or e_dt > latest_gust):
                            latest_gust = e_dt

    if earliest_gust is not None:
        return _years_between(earliest_gust, latest_gust), True

    por = station_obj.get("PERIOD_OF_RECORD") or {}
    st_start = _parse_iso_dt(por.get("start"))
    st_end = _parse_iso_dt(por.get("end"))
    return _years_between(st_start, st_end), found_gust_key


def discover_stations(
    token: str,
    cwa: str = "FGZ",
    min_years: float = 5.0,
    include_cwop: bool = True,
) -> list[dict]:
    cleaned_cwa = str(cwa or "FGZ").strip().upper()
    params = {
        "token": token,
        "cwa": cleaned_cwa,
        "status": "active",
        "vars": "wind_gust,wind_speed",
        "complete": "1",
        "sensorvars": "1",
        "output": "json",
    }
    resp = requests.get(METADATA_URL, params=params, timeout=45)
    resp.raise_for_status()
    payload = resp.json()
    raw_stations = payload.get("STATION") or []

    existing_map: dict[str, dict] = {}
    existing_path = Path("config/stations.json")
    if existing_path.exists():
        try:
            for item in json.loads(existing_path.read_text(encoding="utf-8")):
                if isinstance(item, dict) and item.get("id"):
                    existing_map[str(item["id"]).upper()] = item
        except Exception:
            pass

    results: list[dict] = []
    seen_ids: set[str] = set()

    for st in raw_stations:
        sid = str(st.get("STID") or "").strip().upper()
        if not sid or sid in seen_ids:
            continue

        gust_yrs, has_gust_sensor = _gust_por_years(st)
        if gust_yrs < min_years:
            continue

        lat = st.get("LATITUDE")
        lon = st.get("LONGITUDE")
        elev_ft = st.get("ELEVATION")
        if lat is None or lon is None:
            continue
        try:
            lat_f = round(float(lat), 5)
            lon_f = round(float(lon), 5)
            elev_m = round(float(elev_ft) * 0.3048, 1) if elev_ft is not None else 1500.0
        except (TypeError, ValueError):
            continue

        raw_mnet = str(st.get("MNET_ID") or "").strip()
        raw_net = str(st.get("NETWORK") or raw_mnet or "OTHER").strip()
        station_name = str(st.get("NAME") or sid).strip()
        net_group = classify_network_group(f"{raw_mnet} {raw_net}", station_name)
        if net_group == "CWOP" and not include_cwop:
            continue

        is_control = sid in existing_map
        prev = existing_map.get(sid, {})
        results.append(
            {
                "id": sid,
                "name": prev.get("name") or station_name,
                "lat": float(prev.get("lat", lat_f)),
                "lon": float(prev.get("lon", lon_f)),
                "elevation_m": float(prev.get("elevation_m", elev_m)),
                "network": prev.get("network") or raw_net,
                "mnet_id": raw_mnet,
                "network_group": net_group,
                "is_cwop": net_group == "CWOP",
                "station_role": "control_station" if is_control else "candidate_station",
                "cwa": cleaned_cwa,
                "gust_por_years": gust_yrs,
                "has_gust_sensor_por": has_gust_sensor,
                "expected_gust_cadence": "hourly_or_periodic" if net_group == "RAWS" else "subhourly_or_hourly",
            }
        )
        seen_ids.add(sid)

    for sid, prev in existing_map.items():
        if sid in seen_ids:
            continue
        st_name = str(prev.get("name") or sid).strip()
        raw_net = str(prev.get("network") or "OTHER").strip()
        net_group = classify_network_group(raw_net, st_name)
        results.append(
            {
                "id": sid,
                "name": st_name,
                "lat": float(prev.get("lat", 35.19)),
                "lon": float(prev.get("lon", -111.65)),
                "elevation_m": float(prev.get("elevation_m", 1500.0)),
                "network": raw_net,
                "mnet_id": str(prev.get("mnet_id") or ""),
                "network_group": net_group,
                "is_cwop": net_group == "CWOP",
                "station_role": "control_station",
                "cwa": str(prev.get("cwa") or cleaned_cwa),
                "gust_por_years": prev.get("gust_por_years"),
                "has_gust_sensor_por": prev.get("has_gust_sensor_por"),
                "expected_gust_cadence": "hourly_or_periodic" if net_group == "RAWS" else "subhourly_or_hourly",
            }
        )
        seen_ids.add(sid)

    return results


def main() -> None:
    default_cwa = (os.environ.get("CWA") or "FGZ").strip().upper()
    default_min_years = float(os.environ.get("MIN_YEARS") or "5.0")
    default_out = (os.environ.get("OUT_PATH") or "config/stations_candidates.json").strip()
    default_include_cwop = str(os.environ.get("INCLUDE_CWOP") or "true").strip().lower() != "false"

    parser = argparse.ArgumentParser(description="Discover CWA FGZ Synoptic stations with 5+ year gust record.")
    parser.add_argument("--cwa", default=default_cwa, help="NWS County Warning Area code (default: FGZ)")
    parser.add_argument("--min-years", type=float, default=default_min_years, help="Minimum gust record in years")
    parser.add_argument("--out", default=default_out, help="Output JSON path")
    parser.add_argument(
        "--include-cwop",
        action="store_true",
        default=default_include_cwop,
        help="Include CWOP stations in discovery output",
    )
    args, _ = parser.parse_known_args()

    token = (os.environ.get("SYNOPTIC_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("SYNOPTIC_TOKEN environment variable is required.")

    stations = discover_stations(
        token=token,
        cwa=args.cwa,
        min_years=args.min_years,
        include_cwop=args.include_cwop,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stations, indent=2), encoding="utf-8")

    ctrl_count = sum(1 for s in stations if s.get("station_role") == "control_station")
    cand_count = sum(1 for s in stations if s.get("station_role") == "candidate_station")
    cwop_count = sum(1 for s in stations if s.get("is_cwop"))
    print(
        f"Wrote {len(stations)} stations (cwa={args.cwa}, min_years={args.min_years}, "
        f"control={ctrl_count}, candidates={cand_count}, cwop={cwop_count}) to {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
