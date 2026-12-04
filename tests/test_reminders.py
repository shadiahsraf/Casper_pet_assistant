"""Unit tests for Smart Reminders storage, tools, and due-reminder UI alerts."""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from PyQt6.QtWidgets import QApplication

from app.brain.groq_client import GroqClient
from app.config import DEFAULT_ASSETS_DIR, AppConfig, load_config
from app.tools.guardrails import SafetyLevel
from app.tools.registry import build_default_registry
from app.tools.reminders_store import RemindersStore
from app.tools.reminders_tool import (
    parse_reminder_time,
    tool_add_reminder,
    tool_cancel_reminder,
    tool_list_reminders,
    tool_snooze_reminder,
)
from app.ui.pet_window import AvatarState, PetWindow


def test_reminders_config_default_and_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CASPER_REMINDERS_FILE", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_test_123\n", encoding="utf-8")

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.reminders_file.name == "casper_reminders.json"


def test_reminders_store_crud_due_and_persistence(tmp_path: Path) -> None:
    reminders_file = tmp_path / "data" / "casper_reminders.json"
    store = RemindersStore(reminders_file)

    now = datetime(2026, 11, 25, 22, 0, 0)
    r1 = store.add_reminder("Drink water", (now + timedelta(minutes=10)).isoformat(), repeat="none")
    r2 = store.add_reminder("Daily stretch", (now + timedelta(minutes=5)).isoformat(), repeat="daily")

    # Persistence across instances
    reloaded = RemindersStore(reminders_file)
    items = reloaded.list_reminders()
    assert [i["id"] for i in items] == [r2["id"], r1["id"]]

    # Nothing due yet at `now`
    assert reloaded.pop_due_reminders(now=now) == []

    # At +6 minutes, daily reminder is due and reschedules for +1 day
    due1 = reloaded.pop_due_reminders(now=now + timedelta(minutes=6))
    assert [d["id"] for d in due1] == [r2["id"]]
    # Daily reminder should not fire again immediately
    assert reloaded.pop_due_reminders(now=now + timedelta(minutes=6)) == []

    # At +11 minutes, one-shot r1 is due and marked triggered
    due2 = reloaded.pop_due_reminders(now=now + timedelta(minutes=11))
    assert [d["id"] for d in due2] == [r1["id"]]
    assert reloaded.pop_due_reminders(now=now + timedelta(minutes=12)) == []

    # Snooze r1 for 15 minutes from now+12m -> due at now+27m
    reloaded.snooze_reminder(r1["id"], minutes=15, now=now + timedelta(minutes=12))
    assert reloaded.pop_due_reminders(now=now + timedelta(minutes=26)) == []
    assert len(reloaded.pop_due_reminders(now=now + timedelta(minutes=27))) == 1

    # Complete r1 -> excluded from active list
    reloaded.complete_reminder(r1["id"])
    assert all(i["id"] != r1["id"] for i in reloaded.list_reminders(include_completed=False))
    assert any(i["id"] == r1["id"] for i in reloaded.list_reminders(include_completed=True))

    # Cancel r2 -> excluded from all lists
    reloaded.cancel_reminder(r2["id"])
    assert reloaded.list_reminders(include_completed=True) == [
        i for i in reloaded.list_reminders(include_completed=True) if i["id"] != r2["id"]
    ]


def test_parse_reminder_time_english_and_arabic() -> None:
    base = datetime(2026, 11, 25, 14, 0, 0)
    assert parse_reminder_time("in 30 minutes", now=base) == datetime(2026, 11, 25, 14, 30, 0)
    assert parse_reminder_time("بعد ساعة", now=base) == datetime(2026, 11, 25, 15, 0, 0)
    assert parse_reminder_time("بعد 15 دقيقة", now=base) == datetime(2026, 11, 25, 14, 15, 0)
    assert parse_reminder_time("16:30", now=base) == datetime(2026, 11, 25, 16, 30, 0)


def test_reminder_tools_and_registry(tmp_path: Path) -> None:
    reminders_file = tmp_path / "reminders.json"
    store = RemindersStore(reminders_file)
    base = datetime(2026, 11, 25, 22, 0, 0)

    added_msg = tool_add_reminder(store, "Call mom", "in 20 minutes", now=base)
    assert "Call mom" in added_msg
    listed = tool_list_reminders(store)
    assert "Call mom" in listed

    rid = store.list_reminders()[0]["id"]
    assert "Snoozed" in tool_snooze_reminder(store, rid, minutes=10, now=base)
    assert "Cancelled" in tool_cancel_reminder(store, rid)

    cfg = AppConfig(groq_api_key="gsk_test", reminders_file=reminders_file)
    registry = build_default_registry(cfg, reminders_store=store)
    for name in ("add_reminder", "list_reminders", "snooze_reminder", "cancel_reminder"):
        assert registry.get(name).safety_level == SafetyLevel.DIRECT


def test_due_reminder_shows_popup_without_opening_chat_or_interrupting_state(tmp_path: Path) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])

    reminders_file = tmp_path / "reminders.json"
    cfg = AppConfig(
        groq_api_key="gsk_test",
        assets_dir=DEFAULT_ASSETS_DIR,
        reminders_file=reminders_file,
    )
    win = PetWindow(cfg, GroqClient("gsk_test", client=object()))
    past_time = (datetime.now() - timedelta(minutes=1)).isoformat(timespec="seconds")
    entry = win.reminders_store.add_reminder("Take a break", past_time)

    # While Casper is SLEEPING and chat is closed, reminder pop-up appears without opening chat
    win.controller.set_state(AvatarState.SLEEPING)
    win._on_reminder_tick()

    assert win.controller.state == AvatarState.SLEEPING
    assert win._chat_visible is False
    assert win.reminder_popup.isHidden() is False
    assert "Take a break" in win.reminder_popup.title_label.text()

    # Clicking Done completes the reminder and hides the pop-up
    win.reminder_popup._on_done()
    assert win.reminder_popup.isHidden() is True
    assert win.reminders_store.list_reminders(include_completed=False) == []
    assert any(
        r["id"] == entry["id"] and r["completed"] is True
        for r in win.reminders_store.list_reminders(include_completed=True)
    )

    win.close()
    assert app is not None
