"""Lightweight JSON-backed storage for Casper's smart reminders."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from app.tools.guardrails import GuardrailError

VALID_REPEATS = ("none", "daily", "weekly")


class RemindersStore:
    """Manages persistent reminders in a local JSON file."""

    def __init__(self, reminders_file: Path) -> None:
        self.reminders_file = reminders_file

    def _load_all(self) -> list[dict[str, Any]]:
        if not self.reminders_file.exists():
            return []
        try:
            data = json.loads(self.reminders_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError):
            return []
        return []

    def _save_all(self, reminders: list[dict[str, Any]]) -> None:
        self.reminders_file.parent.mkdir(parents=True, exist_ok=True)
        self.reminders_file.write_text(
            json.dumps(reminders, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def add_reminder(
        self,
        title: str,
        remind_at_iso: str,
        repeat: str = "none",
    ) -> dict[str, Any]:
        """Validate and persist a new reminder."""
        cleaned_title = (title or "").strip()
        if not cleaned_title:
            raise GuardrailError("Reminder title cannot be empty.")

        normalized_repeat = (repeat or "none").strip().lower()
        if normalized_repeat not in VALID_REPEATS:
            raise GuardrailError(
                f"Repeat must be one of {VALID_REPEATS}, got {repeat!r}."
            )

        try:
            remind_dt = datetime.fromisoformat(remind_at_iso.strip())
        except ValueError as exc:
            raise GuardrailError(f"Invalid reminder datetime: {remind_at_iso!r}.") from exc

        entry = {
            "id": uuid.uuid4().hex[:8],
            "title": cleaned_title,
            "remind_at": remind_dt.isoformat(timespec="seconds"),
            "repeat": normalized_repeat,
            "completed": False,
            "cancelled": False,
            "triggered": False,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
        reminders = self._load_all()
        reminders.append(entry)
        self._save_all(reminders)
        return entry

    def list_reminders(self, include_completed: bool = False) -> list[dict[str, Any]]:
        """Return reminders sorted by scheduled time."""
        reminders = self._load_all()
        filtered = [
            r
            for r in reminders
            if not r.get("cancelled", False)
            and (include_completed or not r.get("completed", False))
        ]
        filtered.sort(key=lambda r: str(r.get("remind_at", "")))
        return filtered

    def snooze_reminder(
        self,
        reminder_id: str,
        minutes: int = 10,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Reschedule a reminder by `minutes` from now."""
        if minutes < 1:
            raise GuardrailError("Snooze duration must be at least 1 minute.")
        base = now or datetime.now()
        new_time = (base + timedelta(minutes=minutes)).isoformat(timespec="seconds")

        reminders = self._load_all()
        for entry in reminders:
            if entry.get("id") == reminder_id and not entry.get("cancelled", False):
                entry["remind_at"] = new_time
                entry["completed"] = False
                entry["triggered"] = False
                self._save_all(reminders)
                return entry
        raise GuardrailError(f"Reminder '{reminder_id}' not found.")

    def complete_reminder(self, reminder_id: str) -> dict[str, Any]:
        """Mark a reminder as completed."""
        reminders = self._load_all()
        for entry in reminders:
            if entry.get("id") == reminder_id:
                entry["completed"] = True
                entry["triggered"] = True
                entry["completed_at"] = datetime.now().isoformat(timespec="seconds")
                self._save_all(reminders)
                return entry
        raise GuardrailError(f"Reminder '{reminder_id}' not found.")

    def cancel_reminder(self, reminder_id: str) -> dict[str, Any]:
        """Cancel a reminder so it will no longer trigger."""
        reminders = self._load_all()
        for entry in reminders:
            if entry.get("id") == reminder_id:
                entry["cancelled"] = True
                self._save_all(reminders)
                return entry
        raise GuardrailError(f"Reminder '{reminder_id}' not found.")

    def pop_due_reminders(self, now: datetime | None = None) -> list[dict[str, Any]]:
        """Return all newly-due reminders and update their triggered/repeat state."""
        current = now or datetime.now()
        reminders = self._load_all()
        due: list[dict[str, Any]] = []
        changed = False

        for entry in reminders:
            if entry.get("completed") or entry.get("cancelled") or entry.get("triggered"):
                continue
            try:
                scheduled = datetime.fromisoformat(str(entry.get("remind_at", "")))
            except ValueError:
                continue

            if scheduled <= current:
                due.append(dict(entry))
                repeat = entry.get("repeat", "none")
                if repeat == "daily":
                    entry["remind_at"] = (scheduled + timedelta(days=1)).isoformat(timespec="seconds")
                elif repeat == "weekly":
                    entry["remind_at"] = (scheduled + timedelta(weeks=1)).isoformat(timespec="seconds")
                else:
                    entry["triggered"] = True
                changed = True

        if changed:
            self._save_all(reminders)
        return due
