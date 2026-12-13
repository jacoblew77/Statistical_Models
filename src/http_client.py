import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any
import requests


class CachedClient:
    def __init__(
        self,
        cache_dir: str = "data/cache",
        min_delay_s: float = 1.2,
        max_retries: int = 5,
        timeout_s: float = 120.0,
        label: str = "HTTP",
    ):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_delay_s = float(min_delay_s)
        self.max_retries = int(max_retries)
        self.timeout_s = float(timeout_s)
        self.label = label
        self._last_ts = 0.0
        self._session = requests.Session()
        self.cache_hits = 0
        self.net_calls = 0

    def _cache_path(self, url: str, params: dict[str, Any] | None) -> Path:
        safe_params = {k: v for k, v in (params or {}).items() if k != "token"}
        payload = json.dumps({"url": url, "params": safe_params}, sort_keys=True)
        digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _throttle(self) -> None:
        elapsed = time.monotonic() - self._last_ts
        if elapsed < self.min_delay_s:
            time.sleep(self.min_delay_s - elapsed)

    def get_json(
        self,
        url: str,
        params: dict[str, Any] | None = None,
        bypass_cache: bool = False,
    ) -> Any:
        cache_file = self._cache_path(url, params)
        if not bypass_cache and cache_file.exists():
            self.cache_hits += 1
            return json.loads(cache_file.read_text(encoding="utf-8"))

        for attempt in range(self.max_retries + 1):
            self._throttle()
            self._last_ts = time.monotonic()
            self.net_calls += 1

            try:
                resp = self._session.get(url, params=params, timeout=self.timeout_s)
            except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
                if attempt < self.max_retries:
                    sleep_s = min(60.0, (2 ** attempt) * 3.0)
                    print(
                        f"[{self.label}] Network/timeout error ({exc.__class__.__name__}); "
                        f"retrying in {sleep_s:.1f}s ({attempt + 1}/{self.max_retries})...",
                        flush=True,
                    )
                    time.sleep(sleep_s)
                    continue
                raise

            if resp.status_code == 429 and attempt < self.max_retries:
                retry_after = resp.headers.get("Retry-After")
                try:
                    sleep_s = max(self.min_delay_s * 2, float(retry_after))
                except (TypeError, ValueError):
                    sleep_s = min(60.0, (2 ** attempt) * 3.0)
                print(f"[{self.label}] 429 rate limit; sleeping {sleep_s:.1f}s...", flush=True)
                time.sleep(sleep_s)
                continue

            if resp.status_code >= 500 and attempt < self.max_retries:
                sleep_s = min(30.0, (2 ** attempt) * 2.0)
                print(f"[{self.label}] HTTP {resp.status_code}; sleeping {sleep_s:.1f}s...", flush=True)
                time.sleep(sleep_s)
                continue

            if resp.status_code >= 400:
                print(f"[{self.label}] HTTP {resp.status_code} | body={resp.text[:400]}", flush=True)
                resp.raise_for_status()

            data = resp.json()
            if not bypass_cache:
                os.makedirs(cache_file.parent, exist_ok=True)
                cache_file.write_text(json.dumps(data), encoding="utf-8")
            return data

        raise RuntimeError(f"[{self.label}] Exceeded retries for {url}")
