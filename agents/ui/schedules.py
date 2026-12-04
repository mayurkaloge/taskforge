from __future__ import annotations

import re
from datetime import date, datetime, time, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

EVERY = ("day", "weekdays", "week", "month", "hours")
HOURS = (1, 2, 3, 4, 6, 8, 12)
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
DEFAULT_TZ = "Asia/Kolkata"


def clean(form: dict[str, Any]) -> dict[str, Any]:
    """The when of a schedule from a form: every, at (HH:MM), day (the weekday 0-6, the day of the month 1-28, or the
    hours), tz. Refuses what can't be run."""
    every = str(form.get("every") or "")
    if every not in EVERY:
        raise ValueError(f"every is one of {', '.join(EVERY)}")
    at = str(form.get("at") or "09:00").strip()
    if not re.match(r"^([01]\d|2[0-3]):[0-5]\d$", at):
        raise ValueError("at is a time of day, HH:MM")
    tz = str(form.get("tz") or DEFAULT_TZ).strip()
    try:
        ZoneInfo(tz)
    except (ZoneInfoNotFoundError, ValueError):
        raise ValueError(f"no time zone {tz!r}; e.g. Asia/Kolkata or Europe/London") from None
    try:
        day = int(form.get("day") or 0)
    except (TypeError, ValueError):
        raise ValueError("day is a number") from None
    if every == "week" and not 0 <= day <= 6:
        raise ValueError("day is the weekday, 0 (Monday) to 6 (Sunday)")
    if every == "month" and not 1 <= day <= 28:
        raise ValueError("day is the day of the month, 1 to 28 (so every month has it)")
    if every == "hours" and day not in HOURS:
        raise ValueError(f"every how many hours: one of {', '.join(map(str, HOURS))}")
    if every in ("day", "weekdays"):
        day = 0
    return {"every": every, "at": at, "day": day, "tz": tz}


def describe(s: dict[str, Any]) -> str:
    """The schedule in words: "Every weekday at 09:00 (Asia/Kolkata)"."""
    every, at, day = s["every"], s["at"], int(s.get("day") or 0)
    when = {"day": f"Every day at {at}", "weekdays": f"Every weekday at {at}", "week": f"Every {DAYS[day % 7]} at {at}",
            "month": f"On day {day} of every month at {at}",
            "hours": f"Every {day} hour{'s' if day != 1 else ''} from {at}"}[every]
    return f"{when} ({s.get('tz') or DEFAULT_TZ})"


def next_time(s: dict[str, Any], after: datetime) -> datetime:
    """The first time after ``after`` the schedule runs, in UTC."""
    zone = ZoneInfo(s.get("tz") or DEFAULT_TZ)
    hour, minute = (int(x) for x in s["at"].split(":"))
    day = int(s.get("day") or 0)
    after = after if after.tzinfo else after.replace(tzinfo=timezone.utc)
    start: date = after.astimezone(zone).date()
    for i in range(0, 62):
        d = start + timedelta(days=i)
        if s["every"] == "weekdays" and d.weekday() >= 5 or s["every"] == "week" and d.weekday() != day \
                or s["every"] == "month" and d.day != day:
            continue
        hours = [h for h in range(24) if (h - hour) % day == 0] if s["every"] == "hours" else [hour]
        for h in hours:
            at = datetime.combine(d, time(h, minute), tzinfo=zone)
            if at > after:
                return at.astimezone(timezone.utc)
    raise ValueError("this schedule never runs")
