import json
import pandas as pd
from rate_limiter import CachedRateLimitedClient
from fetch_synoptic import backfill_synoptic
from fetch_openmeteo import fetch_station_historical
from train_model import train_and_evaluate


def build_and_train(stations_path: str = "config/stations.json", obs_days: int = 365, nwp_days: int = 365):
    stations = json.load(open(stations_path, encoding="utf-8"))
    stids = [s["id"] for s in stations]

    backfill_synoptic(
        stids,
        days=obs_days,
        chunk_days=14,
        out_path="data/obs_hourly.parquet",
        stations_path=stations_path,
    )
    obs_df = pd.read_parquet("data/obs_hourly.parquet")

    client = CachedRateLimitedClient(min_delay_s=1.5)
    nwp_parts = []
    for st in stations:
        hist_df = fetch_station_historical(client, st, days_back=nwp_days)
        if not hist_df.empty:
            nwp_parts.append(hist_df)

    if not nwp_parts:
        raise RuntimeError("No historical NWP rows returned from Open-Meteo.")

    nwp_df = pd.concat(nwp_parts, ignore_index=True).drop_duplicates(subset=["station_id", "hour_utc"])
    merged = pd.merge(obs_df, nwp_df, on=["station_id", "hour_utc"], how="inner")
    return train_and_evaluate(merged, stations)


if __name__ == "__main__":
    build_and_train()
