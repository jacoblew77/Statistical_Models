import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
import requests


METADATA_URL = "https://api.synopticdata.com/v2/stations/metadata"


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


def _por_years(station_obj: dict) -> float:
    por = station_obj.get("PERIOD_OF_RECORD") or {}
    start_dt = _parse_iso_dt(por.get("start"))
    end_dt = _parse_iso_dt(por.get("end")) or datetime.now(timezone.utc)
    if start_dt is None:
        sensor_vars = station_obj.get("SENSOR_VARIABLES") or {}
        earliest = None
        for _, v_meta in sensor_vars.items():
            if isinstance(v_meta, dict):
                s_dt = _parse_iso_dt(
                    v_meta.get("period_of_record", {}).get("start")
                    if isinstance(v_meta.get("period_of_record"), dict)
                    else None
                )
                if s_dt and (earliest is None or s_dt < earliest):
                    earliest = s_dt
        if earliest is None:
            return 0.0
        start_dt = earliest
    days = max(0.0, (end_dt - start_dt).total_seconds() / 86400.0)
    return round(days / 365.25, 2)


def discover_stations(
    token: str,
    bbox: str = "-113.5,34.2,-109.0,37.2",
    min_years: float = 5.0,
    limit: int = 60,
) -> list[dict]:
    cleaned_bbox = str(bbox or "-113.5,34.2,-109.0,37.2").strip()
    params = {
        "token": token,
        "bbox": cleaned_bbox,
        "status": "active",
        "vars": "wind_gust,wind_speed",
        "complete": "1",
        "sensorvars": "1",
        "output": "json",
    }
    resp = requests.get(METADATA_URL, params=params, timeout=30)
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

    candidates: list[dict] = []
    seen_ids: set[str] = set()

    for sid, prev in existing_map.items():
        seen_ids.add(sid)
        candidates.append(prev)

    for st in raw_stations:
        sid = str(st.get("STID") or "").strip().upper()
        if not sid or sid in seen_ids:
            continue
        por_yrs = _por_years(st)
        if por_yrs < min_years:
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

        net_code = str(st.get("MNET_ID") or st.get("NETWORK") or "OTHER").strip()
        candidates.append(
            {
                "id": sid,
                "name": str(st.get("NAME") or sid).strip(),
                "lat": lat_f,
                "lon": lon_f,
                "elevation_m": elev_m,
                "network": net_code,
                "por_years": por_yrs,
            }
        )
        seen_ids.add(sid)
        if len(candidates) >= limit:
            break

    return candidates


def main() -> None:
    default_bbox = (os.environ.get("BBOX") or "-113.5,34.2,-109.0,37.2").strip()
    default_min_years = float(os.environ.get("MIN_YEARS") or "5.0")
    default_limit = int(os.environ.get("LIMIT") or "60")
    default_out = (os.environ.get("OUT_PATH") or "config/stations_candidates.json").strip()

    parser = argparse.ArgumentParser(description="Discover Synoptic stations with 5+ year period of record.")
    parser.add_argument("--bbox", default=default_bbox, help="minLon,minLat,maxLon,maxLat")
    parser.add_argument("--min-years", type=float, default=default_min_years, help="Minimum period of record in years")
    parser.add_argument("--limit", type=int, default=default_limit, help="Max total stations including existing")
    parser.add_argument("--out", default=default_out, help="Output JSON path")
    args, _ = parser.parse_known_args()

    token = (os.environ.get("SYNOPTIC_TOKEN") or "").strip()
    if not token:
        raise RuntimeError("SYNOPTIC_TOKEN environment variable is required.")

    bbox_val = args.bbox if args.bbox else default_bbox
    stations = discover_stations(
        token=token,
        bbox=bbox_val,
        min_years=args.min_years,
        limit=args.limit,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(stations, indent=2), encoding="utf-8")
    print(f"Wrote {len(stations)} stations (min_years={args.min_years}) to {out_path}", flush=True)


if __name__ == "__main__":
    main()
