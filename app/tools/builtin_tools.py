"""Safe built-in tools for Casper (no arbitrary shell, no file deletion, no system edits)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import webbrowser
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from app.tools.guardrails import (
    GuardrailError,
    validate_allowed_app,
    validate_http_url,
    validate_note_text,
)

_APP_EXECUTABLES: dict[str, str] = {
    "notepad": "notepad.exe",
    "calc": "calc.exe",
    "explorer": "explorer.exe",
    "code": "code",
}


def get_pet_status(
    energy: int,
    state: str,
    now_fn: Callable[[], datetime] = datetime.now,
) -> dict[str, Any]:
    """Return Casper's current energy, avatar state, and local time."""
    return {
        "energy": energy,
        "state": state,
        "local_time": now_fn().strftime("%Y-%m-%d %H:%M:%S"),
    }


def open_url(
    url: str,
    opener: Callable[[str], bool] = webbrowser.open,
) -> str:
    """Validate an http(s) URL and open it in the default browser."""
    safe_url = validate_http_url(url)
    opened = opener(safe_url)
    if not opened:
        return f"Tried to open {safe_url}, but the browser did not report success."
    return f"Opened {safe_url} in your default browser."


def _launch_whatsapp(
    uri_opener: Callable[[str], None] | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
    popen_fn: Callable[..., Any] = subprocess.Popen,
) -> str:
    """Safely launch WhatsApp on Windows via URI or known executable paths."""
    local_app_data = Path(os.environ.get("LOCALAPPDATA", ""))
    candidate_paths = [
        local_app_data / "WhatsApp" / "WhatsApp.exe",
        local_app_data / "Microsoft" / "WindowsApps" / "WhatsApp.exe",
    ]
    for path in candidate_paths:
        if path.is_file():
            popen_fn([str(path)], shell=False)
            return "Opened WhatsApp."

    which_exe = which_fn("WhatsApp") or which_fn("whatsapp")
    if which_exe:
        popen_fn([which_exe], shell=False)
        return "Opened WhatsApp."

    start_uri = uri_opener if uri_opener is not None else getattr(os, "startfile", None)
    if start_uri is not None:
        try:
            start_uri("whatsapp://")
            return "Opened WhatsApp."
        except OSError:
            pass

    return "WhatsApp does not appear to be installed on this PC."


def open_app(
    app_name: str,
    allowed_apps: Sequence[str],
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
    popen_fn: Callable[..., Any] = subprocess.Popen,
    uri_opener: Callable[[str], None] | None = None,
) -> str:
    """Launch an allowlisted application without shell execution."""
    normalized = validate_allowed_app(app_name, allowed_apps)

    if normalized == "whatsapp":
        return _launch_whatsapp(
            uri_opener=uri_opener,
            which_fn=which_fn,
            popen_fn=popen_fn,
        )

    executable = _APP_EXECUTABLES.get(normalized, normalized)
    resolved = which_fn(executable)
    if not resolved:
        return f"Could not find '{normalized}' installed on this PC."

    popen_fn([resolved], shell=False)
    return f"Opened {normalized}."


def list_notes(notes_file: Path) -> list[dict[str, str]]:
    """Read saved quick notes from JSON file."""
    if not notes_file.exists():
        return []
    try:
        data = json.loads(notes_file.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [item for item in data if isinstance(item, dict)]
    except (OSError, json.JSONDecodeError):
        return []
    return []


def add_note(
    note_text: str,
    notes_file: Path,
    now_fn: Callable[[], datetime] = datetime.now,
) -> str:
    """Append a validated quick note to the JSON notes file."""
    cleaned = validate_note_text(note_text)
    notes = list_notes(notes_file)
    notes.append(
        {
            "text": cleaned,
            "created_at": now_fn().strftime("%Y-%m-%d %H:%M:%S"),
        }
    )
    notes_file.parent.mkdir(parents=True, exist_ok=True)
    notes_file.write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    return f"Saved note: {cleaned}"
