import time


def _fmt_duration(seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    if sec < 120:
        return f"{sec}s"
    mins, rem = divmod(sec, 60)
    return f"{mins}m {rem:02d}s"


def log_progress(
    tag: str,
    current: int,
    total: int,
    start_time: float,
    detail: str = "",
    width: int = 20,
) -> None:
    """Print a GitHub Actions-safe newline ASCII progress bar (no carriage returns)."""
    tot = max(1, int(total))
    cur = max(0, min(int(current), tot))
    frac = cur / tot
    filled = int(round(frac * width))
    bar = ("█" * filled) + ("░" * (width - filled))
    pct = int(round(frac * 100))

    elapsed = max(0.0, time.monotonic() - start_time)
    if cur <= 0:
        eta_str = "—"
    elif cur >= tot:
        eta_str = "0s"
    else:
        eta_s = elapsed * (tot - cur) / cur
        eta_str = _fmt_duration(eta_s)

    suffix = f"{detail} | " if detail else ""
    print(
        f"[{tag}] [{bar}] {pct:3d}% ({suffix}elapsed {_fmt_duration(elapsed)} | ETA {eta_str})",
        flush=True,
    )