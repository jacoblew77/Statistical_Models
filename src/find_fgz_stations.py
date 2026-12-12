import json
import os
import requests

TOKEN = os.environ["SYNOPTIC_TOKEN"]
resp = requests.get(
    "https://api.synopticdata.com/v2/stations/metadata",
    params={
        "token": TOKEN,
        "bbox": "-113.35,33.78,-109.04,37.00",
        "vars": "wind_gust",
        "status": "active",
        "sensorvars": "1",
        "complete": "1",
    },
    timeout=30,
).json()

keep = []
for st in resp.get("STATION", []):
    stid = (st.get("STID") or "").upper()
    if st.get("RESTRICTED"):
        continue
    try:
        lat = float(st["LATITUDE"])
        lon = float(st["LONGITUDE"])
        elev_m = (
            round(float(st.get("ELEVATION", 0)) * 0.3048, 1)
            if st.get("ELEVATION") is not None
            else None
        )
    except (TypeError, ValueError, KeyError):
        continue

    net = str(st.get("MNET_ID") or st.get("NETWORK") or "SYNOPTIC")
    keep.append({
        "id": stid,
        "name": st.get("NAME", stid),
        "network": net,
        "lat": lat,
        "lon": lon,
        "elevation_m": elev_m,
    })

os.makedirs("config", exist_ok=True)
with open("config/stations_fgz_candidates.json", "w", encoding="utf-8") as f:
    json.dump(keep, f, indent=2)

print(f"Found {len(keep)} active FGZ stations with wind_gust metadata.")
