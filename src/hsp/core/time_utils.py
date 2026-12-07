"""Timezone-aware UTC and exchange-session alignment utilities."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import exchange_calendars as xcals
import pandas as pd

from hsp.core.errors import LeakageError


def now_utc() -> datetime:
    """Return current timezone-aware UTC timestamp."""
    return datetime.now(tz=UTC)


def to_utc(value: datetime | str, assume_tz: str | None = None) -> datetime:
    """Parse or convert a datetime to tz-aware UTC, rejecting naive inputs without assume_tz."""
    if isinstance(value, str):
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        dt = datetime.fromisoformat(raw)
    elif isinstance(value, datetime):
        dt = value
    else:
        raise LeakageError(f"Unsupported datetime type: {type(value).__name__}")

    if dt.tzinfo is None:
        if assume_tz is None:
            raise LeakageError(
                f"Naive datetime '{value}' rejected. Provide timezone offset or explicit assume_tz."
            )
        dt = dt.replace(tzinfo=ZoneInfo(assume_tz))

    return dt.astimezone(UTC)


def to_local(dt_utc: datetime, tz_name: str) -> datetime:
    """Convert a tz-aware UTC datetime into naive local wall-clock timestamp for storage."""
    if dt_utc.tzinfo is None:
        raise LeakageError("Cannot convert naive datetime to local time.")
    return dt_utc.astimezone(ZoneInfo(tz_name)).replace(tzinfo=None)


@lru_cache(maxsize=4)
def get_calendar(calendar_code: str) -> xcals.ExchangeCalendar:
    """Load and cache an exchange calendar (e.g., XHKG, XKRX)."""
    return xcals.get_calendar(calendar_code)


def get_session_close_utc(session_day: date, calendar_code: str) -> datetime:
    """Return the exact UTC market close timestamp for a trading session date."""
    cal = get_calendar(calendar_code)
    ts = pd.Timestamp(session_day)
    if not cal.is_session(ts):
        raise ValueError(f"{session_day} is not a valid session for {calendar_code}")
    close_ts = cal.session_close(ts)
    return close_ts.tz_convert("UTC").to_pydatetime()


def align_to_session_bucket(ts_utc: datetime, calendar_code: str) -> tuple[date, datetime]:
    """Map an observation timestamp onto the session bucket (close[t-1], close[t]].

    Posts arriving at or before session t's close belong to session t; posts arriving
    strictly after session t's close belong to the next trading session t+1.
    """
    if ts_utc.tzinfo is None:
        raise LeakageError("Cannot align naive timestamp to exchange session.")

    cal = get_calendar(calendar_code)
    utc_pd = pd.Timestamp(ts_utc.astimezone(UTC))
    start_bound = (utc_pd - pd.Timedelta(days=10)).date()
    end_bound = (utc_pd + pd.Timedelta(days=15)).date()
    sessions = cal.sessions_in_range(start_bound, end_bound)

    for session_ts in sessions:
        close_utc = cal.session_close(session_ts).tz_convert("UTC")
        if utc_pd <= close_utc:
            return session_ts.date(), close_utc.to_pydatetime()

    raise ValueError(f"Could not align timestamp {ts_utc.isoformat()} within {calendar_code}")


def lookback_window_utc(days: int = 10, end_dt: datetime | None = None) -> tuple[datetime, datetime]:
    """Return [T - days, T] UTC window bounds."""
    end = end_dt.astimezone(UTC) if end_dt else now_utc()
    start = end - timedelta(days=days)
    return start, end
