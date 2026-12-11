"""Local time for display. Stored times stay Unix seconds; pages show local time
(Asia/Karachi by default, M12 FE-1).

Windows has no system time-zone database, so ZoneInfo("Asia/Karachi") can fail
there; Pakistan has no daylight saving, so a fixed UTC+5 is an exact fallback.
"""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone, tzinfo

DEFAULT_TIMEZONE = "Asia/Karachi"
_FALLBACKS = {"Asia/Karachi": timezone(timedelta(hours=5), "PKT")}


def get_tz(name: str = DEFAULT_TIMEZONE) -> tzinfo:
    try:
        from zoneinfo import ZoneInfo
        return ZoneInfo(name)
    except Exception:
        if name in _FALLBACKS:
            return _FALLBACKS[name]
        if name == "UTC":
            return timezone.utc
        raise ValueError(f"unknown time zone {name!r}") from None


def fmt_time(ts: float | None, tz: tzinfo, with_date: bool = True) -> str:
    """1765790531.2 -> '09 Dec 2026, 20:15:31' (or '20:15:31')."""
    if ts is None:
        return ""
    dt = datetime.fromtimestamp(ts, tz)
    return dt.strftime("%d %b %Y, %H:%M:%S" if with_date else "%H:%M:%S")


def iso_time(ts: float | None, tz: tzinfo) -> str:
    """ISO 8601 with offset, for CSV: '2026-12-09T20:15:31+05:00'."""
    if ts is None:
        return ""
    return datetime.fromtimestamp(ts, tz).isoformat(timespec="seconds")


def fmt_duration(seconds: float | None) -> str:
    """75 -> '1:15', 3725 -> '1:02:05'."""
    if seconds is None:
        return ""
    s = max(0, int(round(seconds)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def day_start(d: date, tz: tzinfo) -> float:
    """Unix seconds at local midnight starting day d."""
    return datetime(d.year, d.month, d.day, tzinfo=tz).timestamp()


def local_date(ts: float, tz: tzinfo) -> date:
    return datetime.fromtimestamp(ts, tz).date()
