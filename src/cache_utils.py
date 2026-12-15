from pathlib import Path
import pandas as pd

CACHE_DIR = Path("cache")
CACHE_SCHEMA_VERSION = "v4_bufkit_gfs_fix"


def get_cache_path(name: str) -> Path:
    return CACHE_DIR / f"{name}.parquet"


def load_cached_df(name: str, force_refresh: bool = False) -> pd.DataFrame:
    """Load a cached Parquet table if present and not bypassed by `force_refresh`."""
    path = get_cache_path(name)
    if force_refresh or not path.exists():
        if force_refresh and path.exists():
            print(f"[CACHE] Bypassing cached '{name}' (force_refresh=True).", flush=True)
        return pd.DataFrame()
    try:
        df = pd.read_parquet(path)
        for col in df.columns:
            if col.endswith("_utc"):
                df[col] = pd.to_datetime(df[col], utc=True, errors="coerce")
        mb = path.stat().st_size / (1024 * 1024)
        print(f"[CACHE] Restored '{name}': {len(df):,} rows ({mb:.2f} MB) from {path}", flush=True)
        return df
    except Exception as exc:
        print(f"[CACHE] Failed to read '{name}' ({exc}); will rebuild cleanly.", flush=True)
        return pd.DataFrame()


def save_cached_df(name: str, df: pd.DataFrame) -> None:
    """Persist a DataFrame to snappy-compressed Parquet under `cache/`."""
    if df is None or df.empty:
        return
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = get_cache_path(name)
    df.to_parquet(path, index=False, compression="snappy")
    mb = path.stat().st_size / (1024 * 1024)
    print(f"[CACHE] Saved '{name}': {len(df):,} rows ({mb:.2f} MB) -> {path}", flush=True)


def compute_missing_date_ranges(
    cached_df: pd.DataFrame,
    time_col: str,
    target_start_utc: pd.Timestamp,
    target_end_utc: pd.Timestamp,
    overlap_hours: int = 12,
    freshness_tolerance_hours: int = 3,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """
    Determine which `(start_utc, end_utc)` windows must be fetched to cover
    `[target_start_utc, target_end_utc]` given an existing cached table:
      - Empty cache -> full window.
      - Requested `days` extended earlier -> prepend backfill window only.
      - New cycles/obs available after cached max -> append incremental delta window only.
      - Both ends already covered -> returns `[]` (100% cache hit).
    """
    t_start = pd.Timestamp(target_start_utc)
    t_end = pd.Timestamp(target_end_utc)
    if t_start.tzinfo is None:
        t_start = t_start.tz_localize("UTC")
    if t_end.tzinfo is None:
        t_end = t_end.tz_localize("UTC")

    if cached_df is None or cached_df.empty or time_col not in cached_df.columns:
        return [(t_start, t_end)]

    ts = pd.to_datetime(cached_df[time_col], utc=True, errors="coerce").dropna()
    if ts.empty:
        return [(t_start, t_end)]

    c_min = pd.Timestamp(ts.min())
    c_max = pd.Timestamp(ts.max())
    ov = pd.Timedelta(hours=max(0, int(overlap_hours)))
    tol = pd.Timedelta(hours=max(1, int(freshness_tolerance_hours)))

    ranges: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    if c_min > t_start + pd.Timedelta(hours=18):
        ranges.append((t_start, min(t_end, c_min + ov)))
    if c_max < t_end - tol:
        ranges.append((max(t_start, c_max - ov), t_end))

    return ranges


def merge_and_trim_df(
    cached_df: pd.DataFrame,
    new_frames: list[pd.DataFrame],
    key_cols: list[str],
    time_col: str,
    cutoff_utc: pd.Timestamp,
    sort_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Merge cached + newly fetched delta frames, deduplicate (newest wins), and trim to window."""
    parts: list[pd.DataFrame] = []
    if cached_df is not None and not cached_df.empty:
        parts.append(cached_df)
    for f in new_frames:
        if f is not None and not f.empty:
            parts.append(f)
    if not parts:
        return pd.DataFrame()

    combined = pd.concat(parts, ignore_index=True)
    for col in combined.columns:
        if col.endswith("_utc"):
            combined[col] = pd.to_datetime(combined[col], utc=True, errors="coerce")

    cut = pd.Timestamp(cutoff_utc)
    if cut.tzinfo is None:
        cut = cut.tz_localize("UTC")

    combined = combined[combined[time_col] >= cut]
    combined = combined.drop_duplicates(subset=key_cols, keep="last")
    if sort_cols:
        combined = combined.sort_values(sort_cols)
    return combined.reset_index(drop=True)