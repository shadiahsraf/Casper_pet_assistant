"""AI-callable reminder tools and natural English/Arabic time parsing."""

from __future__ import annotations

import json
import re
from datetime import datetime, timedelta

from app.tools.guardrails import GuardrailError
from app.tools.reminders_store import RemindersStore

_IN_MINUTES_EN_RE = re.compile(r"in\s+(\d+)\s*(?:min|mins|minute|minutes)\b", re.IGNORECASE)
_IN_HOURS_EN_RE = re.compile(r"in\s+(\d+)\s*(?:hr|hrs|hour|hours)\b", re.IGNORECASE)
_AFTER_MIN_AR_RE = re.compile(r"بعد\s+(\d+)\s*(?:دقيقة|دقايق|دقائق)")
_AFTER_HR_AR_RE = re.compile(r"بعد\s+(\d+)\s*(?:ساعة|ساعات)")
_HHMM_RE = re.compile(r"^\s*(\d{1,2}):(\d{2})\s*$")


def parse_reminder_time(when_text: str, now: datetime | None = None) -> datetime:
    """Parse an ISO timestamp, HH:MM, or common English/Arabic relative time."""
    raw = (when_text or "").strip()
    if not raw:
        raise GuardrailError("Reminder time cannot be empty.")

    base = now or datetime.now()

    # 1. Try ISO format directly
    try:
        return datetime.fromisoformat(raw)
    except ValueError:
        pass

    lower = raw.lower()
    if "بعد ساعة" in raw or "in an hour" in lower or "in 1 hour" in lower:
        return base + timedelta(hours=1)
    if "بعد ساعتين" in raw:
        return base + timedelta(hours=2)
    if "بعد نص ساعة" in raw or "بعد نصف ساعة" in raw or "half an hour" in lower:
        return base + timedelta(minutes=30)
    if "بعد ربع ساعة" in raw:
        return base + timedelta(minutes=15)

    for pattern, unit in (
        (_IN_MINUTES_EN_RE, "minutes"),
        (_AFTER_MIN_AR_RE, "minutes"),
        (_IN_HOURS_EN_RE, "hours"),
        (_AFTER_HR_AR_RE, "hours"),
    ):
        match = pattern.search(raw)
        if match:
            amount = int(match.group(1))
            if amount < 1:
                raise GuardrailError("Relative reminder time must be at least 1.")
            return base + timedelta(**{unit: amount})

    hhmm = _HHMM_RE.match(raw)
    if hhmm:
        hour, minute = int(hhmm.group(1)), int(hhmm.group(2))
        if not (0 <= hour <= 23 and 0 <= minute <= 59):
            raise GuardrailError(f"Invalid time: {raw!r}.")
        candidate = base.replace(hour=hour, minute=minute, second=0, microsecond=0)
        if candidate <= base:
            candidate += timedelta(days=1)
        return candidate

    raise GuardrailError(
        f"Could not understand reminder time {raw!r}. "
        "Use ISO format (YYYY-MM-DDTHH:MM:SS), HH:MM, or phrases like 'in 30 minutes' / 'بعد ساعة'."
    )


def tool_add_reminder(
    store: RemindersStore,
    title: str,
    remind_at: str,
    repeat: str = "none",
    now: datetime | None = None,
) -> str:
    """Schedule a reminder and return a concise confirmation."""
    dt = parse_reminder_time(remind_at, now=now)
    entry = store.add_reminder(title, dt.isoformat(timespec="seconds"), repeat=repeat)
    return (
        f"Scheduled reminder '{entry['title']}' (id: {entry['id']}) "
        f"for {entry['remind_at']} (repeat: {entry['repeat']})."
    )


def tool_list_reminders(store: RemindersStore, include_completed: bool = False) -> str:
    """Return formatted JSON of scheduled reminders."""
    items = store.list_reminders(include_completed=include_completed)
    if not items:
        return "You have no scheduled reminders."
    return json.dumps(items, ensure_ascii=False)


def tool_snooze_reminder(
    store: RemindersStore,
    reminder_id: str,
    minutes: int = 10,
    now: datetime | None = None,
) -> str:
    """Snooze a reminder by `minutes`."""
    entry = store.snooze_reminder(reminder_id, minutes=minutes, now=now)
    return f"Snoozed '{entry['title']}' ({entry['id']}) until {entry['remind_at']}."


def tool_cancel_reminder(store: RemindersStore, reminder_id: str) -> str:
    """Cancel a scheduled reminder."""
    entry = store.cancel_reminder(reminder_id)
    return f"Cancelled reminder '{entry['title']}' ({entry['id']})."
