import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any
import requests


class CachedRateLimitedClient:
    def __init__(
        self,
        cache_dir: str = "data/cache",
        min_delay_s: float = 2.0,
        max_retries: int = 5,
        timeout_s: float = 30.0,
        label: str = "api",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_delay_s = float(min_delay_s)
        self.max_retries = int(max_retries)
        self.timeout_s = float(timeout_s)
        self.label = label
        self._last_request_ts = 0.0
        self._session = requests.Session()
        self.cache_hits = 0
        self.api_calls = 0

    def _cache_path(self, url: str, params: dict[str, Any] | None) -> Path:
        key_payload = json.dumps({"url": url, "params": params or {}}, sort_keys=True)
        digest = hashlib.sha256(key_payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _wait_for_rate_limit(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_request_ts
        if elapsed < self.min_delay_s:
            time.sleep(self.min_delay_s - elapsed)

    def get_json(self, url: str, params: dict[str, Any] | None = None, bypass_cache: bool = False) -> dict[str, Any]:
        cache_file = self._cache_path(url, params)
        if not bypass_cache and cache_file.exists():
            self.cache_hits += 1
            return json.loads(cache_file.read_text(encoding="utf-8"))

        for attempt in range(self.max_retries + 1):
            self._wait_for_rate_limit()
            self._last_request_ts = time.monotonic()
            self.api_calls += 1
            resp = self._session.get(url, params=params, timeout=self.timeout_s)

            if resp.status_code == 429 and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                try:
                    sleep_s = max(self.min_delay_s * 2, float(retry_after))
                except (TypeError, ValueError):
                    sleep_s = min(60.0, (2 ** attempt) * 3.0)
                print(f"[{self.label}] Rate limit (429); sleeping {sleep_s:.1f}s (retry {attempt + 1}/{self.max_retries})...")
                time.sleep(sleep_s)
                continue

            if resp.status_code >= 500 and attempt < self.max_retries:
                sleep_s = min(30.0, (2 ** attempt) * 2.0)
                print(f"[{self.label}] Server error ({resp.status_code}); sleeping {sleep_s:.1f}s (retry {attempt + 1}/{self.max_retries})...")
                time.sleep(sleep_s)
                continue

            if resp.status_code >= 400:
                print(f"[{self.label}] HTTP {resp.status_code} | params={params} | body={resp.text[:600]}")
                resp.raise_for_status()

            data = resp.json()
            os.makedirs(cache_file.parent, exist_ok=True)
            cache_file.write_text(json.dumps(data), encoding="utf-8")
            return data

        raise RuntimeError(f"[{self.label}] Exceeded retries for {url}")
