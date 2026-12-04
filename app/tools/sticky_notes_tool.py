"""AI-callable tools for creating, listing, toggling, and dismissing sticky notes."""

from __future__ import annotations

import json
from collections.abc import Callable

from app.tools.sticky_notes_store import StickyNotesStore


def tool_create_sticky_note(
    store: StickyNotesStore,
    text: str,
    color: str = "warm_yellow",
    on_change: Callable[[], None] | None = None,
) -> str:
    """Create a desktop sticky note and trigger UI sync."""
    entry = store.create_sticky(text=text, color=color)
    if on_change is not None:
        on_change()
    return f"Created sticky note (id: {entry['id']}, color: {entry['color']}): {entry['text']}"


def tool_list_sticky_notes(
    store: StickyNotesStore,
    visible_only: bool = False,
) -> str:
    """List active sticky notes as JSON."""
    items = store.list_stickies(visible_only=visible_only)
    if not items:
        return "You have no active sticky notes."
    return json.dumps(items, ensure_ascii=False)


def tool_toggle_sticky_notes(
    store: StickyNotesStore,
    show: bool,
    on_change: Callable[[], None] | None = None,
) -> str:
    """Show or hide desktop sticky notes and trigger UI sync."""
    count = store.set_all_visible(show=show)
    if on_change is not None:
        on_change()
    if show:
        return f"Showing {count} sticky note(s) on your desktop."
    return "Hid all sticky notes from your desktop."


def tool_dismiss_sticky_note(
    store: StickyNotesStore,
    sticky_id: str,
    on_change: Callable[[], None] | None = None,
) -> str:
    """Dismiss a sticky note by ID and trigger UI sync."""
    entry = store.dismiss_sticky(sticky_id)
    if on_change is not None:
        on_change()
    return f"Dismissed sticky note '{entry['text']}' ({entry['id']})."
