"""Lightweight JSON-backed storage for Casper's Desktop Sticky Notes."""

from __future__ import annotations

import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from app.tools.guardrails import GuardrailError

VALID_STICKY_COLORS = ("warm_yellow", "apricot", "mint", "sky", "lavender")


class StickyNotesStore:
    """Manages persistent desktop sticky notes in a local JSON file."""

    def __init__(self, sticky_notes_file: Path, max_visible: int = 4) -> None:
        self.sticky_notes_file = sticky_notes_file
        self.max_visible = max(1, int(max_visible))

    def _load_all(self) -> list[dict[str, Any]]:
        if not self.sticky_notes_file.exists():
            return []
        try:
            data = json.loads(self.sticky_notes_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return [item for item in data if isinstance(item, dict)]
        except (OSError, json.JSONDecodeError):
            return []
        return []

    def _save_all(self, stickies: list[dict[str, Any]]) -> None:
        self.sticky_notes_file.parent.mkdir(parents=True, exist_ok=True)
        self.sticky_notes_file.write_text(
            json.dumps(stickies, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def _enforce_max_visible(
        self,
        stickies: list[dict[str, Any]],
        *,
        keep_id: str | None = None,
    ) -> None:
        visible = [
            s
            for s in stickies
            if s.get("visible", False) and not s.get("dismissed", False)
        ]
        if len(visible) <= self.max_visible:
            return
        # Hide oldest visible stickies other than keep_id
        for item in visible:
            if len(visible) <= self.max_visible:
                break
            if item.get("id") == keep_id:
                continue
            item["visible"] = False
            visible = [
                s
                for s in stickies
                if s.get("visible", False) and not s.get("dismissed", False)
            ]

    def create_sticky(
        self,
        text: str,
        color: str = "warm_yellow",
        x: int | None = None,
        y: int | None = None,
    ) -> dict[str, Any]:
        """Create and persist a new visible sticky note, enforcing max_visible."""
        cleaned = (text or "").strip()
        if not cleaned:
            raise GuardrailError("Sticky note text cannot be empty.")

        norm_color = (color or "warm_yellow").strip().lower()
        if norm_color not in VALID_STICKY_COLORS:
            norm_color = "warm_yellow"

        now_iso = datetime.now().isoformat(timespec="seconds")
        entry: dict[str, Any] = {
            "id": uuid.uuid4().hex[:8],
            "text": cleaned,
            "color": norm_color,
            "x": x,
            "y": y,
            "visible": True,
            "pinned": True,
            "dismissed": False,
            "created_at": now_iso,
            "updated_at": now_iso,
        }
        stickies = self._load_all()
        stickies.append(entry)
        self._enforce_max_visible(stickies, keep_id=entry["id"])
        self._save_all(stickies)
        return entry

    def list_stickies(self, visible_only: bool = False) -> list[dict[str, Any]]:
        """Return active (non-dismissed) sticky notes."""
        stickies = self._load_all()
        return [
            s
            for s in stickies
            if not s.get("dismissed", False)
            and (not visible_only or s.get("visible", False))
        ]

    def update_sticky(
        self,
        sticky_id: str,
        *,
        text: str | None = None,
        x: int | None = None,
        y: int | None = None,
        visible: bool | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any]:
        """Update an existing sticky note's text, position, pin, or visibility."""
        stickies = self._load_all()
        for entry in stickies:
            if entry.get("id") == sticky_id and not entry.get("dismissed", False):
                if text is not None:
                    cleaned = text.strip()
                    if not cleaned:
                        raise GuardrailError("Sticky note text cannot be empty.")
                    entry["text"] = cleaned
                if x is not None:
                    entry["x"] = int(x)
                if y is not None:
                    entry["y"] = int(y)
                if visible is not None:
                    entry["visible"] = bool(visible)
                if pinned is not None:
                    entry["pinned"] = bool(pinned)
                entry["updated_at"] = datetime.now().isoformat(timespec="seconds")
                if visible is True:
                    self._enforce_max_visible(stickies, keep_id=sticky_id)
                self._save_all(stickies)
                return entry
        raise GuardrailError(f"Sticky note '{sticky_id}' not found.")

    def set_all_visible(self, show: bool) -> int:
        """Show (up to max_visible) or hide all active sticky notes."""
        stickies = self._load_all()
        changed = 0
        shown = 0
        for entry in reversed(stickies):
            if entry.get("dismissed", False):
                continue
            if show:
                target_vis = shown < self.max_visible
                if target_vis:
                    shown += 1
            else:
                target_vis = False
            if entry.get("visible") != target_vis:
                entry["visible"] = target_vis
                entry["updated_at"] = datetime.now().isoformat(timespec="seconds")
                changed += 1
        self._save_all(stickies)
        return shown if show else changed

    def dismiss_sticky(self, sticky_id: str) -> dict[str, Any]:
        """Hide and mark a sticky note as resolved/dismissed while keeping history."""
        stickies = self._load_all()
        for entry in stickies:
            if entry.get("id") == sticky_id:
                entry["visible"] = False
                entry["dismissed"] = True
                entry["dismissed_at"] = datetime.now().isoformat(timespec="seconds")
                self._save_all(stickies)
                return entry
        raise GuardrailError(f"Sticky note '{sticky_id}' not found.")
