"""Unit tests for Desktop Sticky Notes storage, widget, and PetWindow lifecycle."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from PyQt6.QtCore import QRect
from PyQt6.QtWidgets import QApplication

from app.brain.groq_client import GroqClient
from app.config import DEFAULT_ASSETS_DIR, AppConfig, load_config
from app.tools.guardrails import SafetyLevel
from app.tools.registry import build_default_registry
from app.tools.sticky_notes_store import StickyNotesStore
from app.tools.sticky_notes_tool import (
    tool_create_sticky_note,
    tool_dismiss_sticky_note,
    tool_list_sticky_notes,
    tool_toggle_sticky_notes,
)
from app.ui.pet_window import PetWindow
from app.ui.sticky_note_window import StickyNoteWindow, clamp_sticky_position


@pytest.fixture
def qapp():
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    return app


def test_sticky_notes_config_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CASPER_STICKY_NOTES_FILE", raising=False)
    monkeypatch.delenv("CASPER_MAX_VISIBLE_STICKIES", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_test_123\n", encoding="utf-8")

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.sticky_notes_file.name == "sticky_notes.json"
    assert cfg.max_visible_stickies == 4


def test_sticky_notes_store_crud_max_visible_and_persistence(tmp_path: Path) -> None:
    notes_file = tmp_path / "data" / "sticky_notes.json"
    store = StickyNotesStore(notes_file, max_visible=2)

    s1 = store.create_sticky("First note", color="warm_yellow", x=100, y=100)
    s2 = store.create_sticky("Second note", color="mint", x=200, y=120)
    s3 = store.create_sticky("Third note", color="sky", x=300, y=140)

    # Max visible=2 enforced: s1 was hidden when s3 was created
    visible = store.list_stickies(visible_only=True)
    assert [s["id"] for s in visible] == [s2["id"], s3["id"]]
    assert len(store.list_stickies(visible_only=False)) == 3

    # Update position and text
    updated = store.update_sticky(s2["id"], text="Updated second", x=250, y=180)
    assert updated["text"] == "Updated second"
    assert updated["x"] == 250

    # Dismiss keeps history in JSON but excludes from active lists
    store.dismiss_sticky(s3["id"])
    reloaded = StickyNotesStore(notes_file, max_visible=2)
    assert all(s["id"] != s3["id"] for s in reloaded.list_stickies(visible_only=False))
    raw = notes_file.read_text(encoding="utf-8")
    assert "Third note" in raw


def test_sticky_note_window_edit_clamp_and_close(qapp) -> None:
    pos = clamp_sticky_position(QRect(0, 0, 1280, 720), x=5000, y=-50, width=220, height=150)
    assert pos.x() == 1280 - 220
    assert pos.y() == 0

    win = StickyNoteWindow(
        {"id": "abc123", "text": "مراجعة المحاضرة", "color": "apricot", "x": 100, "y": 80}
    )
    assert win.size().width() == 220
    assert win.size().height() == 150

    edited_events: list[tuple[str, str]] = []
    closed_events: list[str] = []
    win.text_edited.connect(lambda sid, txt: edited_events.append((sid, txt)))
    win.closed_clicked.connect(closed_events.append)

    win._toggle_edit()
    assert win.body_edit.isReadOnly() is False
    win.body_edit.setPlainText("Updated sticky")
    win._toggle_edit()
    assert win.body_edit.isReadOnly() is True
    assert edited_events == [("abc123", "Updated sticky")]

    win._on_close_clicked()
    assert closed_events == ["abc123"]
    assert win.isVisible() is False
    win.close()


def test_sticky_tools_and_pet_window_lifecycle(qapp, tmp_path: Path) -> None:
    stickies_file = tmp_path / "sticky_notes.json"
    cfg = AppConfig(
        groq_api_key="gsk_test",
        assets_dir=DEFAULT_ASSETS_DIR,
        sticky_notes_file=stickies_file,
        max_visible_stickies=2,
    )
    win = PetWindow(cfg, GroqClient("gsk_test", client=object()))

    registry = build_default_registry(cfg, sticky_store=win.sticky_store)
    for name in (
        "create_sticky_note",
        "list_sticky_notes",
        "toggle_sticky_notes",
        "dismiss_sticky_note",
    ):
        assert registry.get(name).safety_level == SafetyLevel.DIRECT

    tool_create_sticky_note(
        win.sticky_store,
        "Buy milk",
        color="warm_yellow",
        on_change=win._sync_sticky_windows,
    )
    assert len(win._sticky_windows) == 1
    assert "Buy milk" in tool_list_sticky_notes(win.sticky_store)

    tool_toggle_sticky_notes(win.sticky_store, show=False, on_change=win._sync_sticky_windows)
    assert len(win._sticky_windows) == 0

    tool_toggle_sticky_notes(win.sticky_store, show=True, on_change=win._sync_sticky_windows)
    assert len(win._sticky_windows) == 1

    sid = win.sticky_store.list_stickies()[0]["id"]
    tool_dismiss_sticky_note(win.sticky_store, sid, on_change=win._sync_sticky_windows)
    assert len(win._sticky_windows) == 0

    win.close()
