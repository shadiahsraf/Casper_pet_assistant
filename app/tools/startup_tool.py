"""Safe Windows Startup launcher helper for Casper Desktop Pet."""

from __future__ import annotations

import os
import sys
from pathlib import Path

from app.config import PROJECT_ROOT

STARTUP_SCRIPT_NAME = "CasperPet.vbs"


def get_startup_dir() -> Path:
    """Return the current user's Windows Startup folder path."""
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"
    return Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup"


def _resolve_pythonw(python_exe: str) -> str:
    exe_path = Path(python_exe)
    if exe_path.name.lower() == "python.exe":
        pythonw = exe_path.with_name("pythonw.exe")
        if pythonw.exists():
            return str(pythonw)
    return str(exe_path)


def set_autostart(
    enabled: bool,
    *,
    startup_dir: Path | None = None,
    project_root: Path = PROJECT_ROOT,
    python_exe: str = sys.executable,
) -> str:
    """Create or remove a hidden-window VBS launcher in the Windows Startup folder."""
    target_dir = startup_dir if startup_dir is not None else get_startup_dir()
    script_path = target_dir / STARTUP_SCRIPT_NAME

    if not enabled:
        if script_path.exists():
            script_path.unlink()
            return "Removed Casper from Windows Startup."
        return "Casper is already not in Windows Startup."

    target_dir.mkdir(parents=True, exist_ok=True)
    runner = _resolve_pythonw(python_exe)
    cmd = f'"{runner}" -m app.main'
    vbs_content = (
        'Set WshShell = CreateObject("WScript.Shell")\n'
        f'WshShell.CurrentDirectory = "{project_root}"\n'
        f'WshShell.Run "{cmd.replace(chr(34), chr(34) * 2)}", 0, False\n'
    )
    script_path.write_text(vbs_content, encoding="utf-8")
    return f"Added Casper to Windows Startup ({script_path})."
