import hashlib
import json
import random
import time
from pathlib import Path
import requests


class CachedRateLimitedClient:
    """Disk-cached HTTP client with polite pacing and exponential backoff."""

    def __init__(self, cache_dir: str = "data/cache", min_delay_s: float = 1.0):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_delay_s = min_delay_s
        self._last_request_ts = 0.0
        self.session = requests.Session()

    def _cache_path(self, url: str, params: dict) -> Path:
        payload = json.dumps({"url": url, "params": params}, sort_keys=True)
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{key}.json"

    def _pace(self):
        elapsed = time.time() - self._last_request_ts
        if elapsed < self.min_delay_s:
            time.sleep(self.min_delay_s - elapsed)

    def get_json(self, url: str, params: dict, max_retries: int = 5) -> dict:
        cache_file = self._cache_path(url, params)
        if cache_file.exists():
            return json.loads(cache_file.read_text(encoding="utf-8"))

        for attempt in range(max_retries):
            self._pace()
            self._last_request_ts = time.time()
            resp = self.session.get(url, params=params, timeout=30)

            if resp.status_code == 200:
                data = resp.json()
                cache_file.write_text(json.dumps(data), encoding="utf-8")
                return data

            if resp.status_code in (429, 500, 502, 503, 504):
                backoff = (2 ** attempt) * 2.0 + random.uniform(0.25, 1.0)
                print(f"[rate_limiter] HTTP {resp.status_code}; sleeping {backoff:.1f}s...")
                time.sleep(backoff)
                continue

            resp.raise_for_status()

        raise RuntimeError(f"Exhausted retries for {url} with params={params}")
