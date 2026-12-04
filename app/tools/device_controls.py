"""Safe device volume and screen brightness controls for Casper."""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from typing import Any


def _clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, int(value)))


def _run_powershell(script: str) -> str:
    """Execute a fixed, parameterized PowerShell snippet with no shell=True."""
    completed = subprocess.run(
        ["powershell", "-NoProfile", "-NonInteractive", "-Command", script],
        capture_output=True,
        text=True,
        timeout=8,
        shell=False,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(completed.stderr.strip() or "PowerShell command failed.")
    return completed.stdout.strip()


def _pycaw_volume(level: int | None = None, mute: bool | None = None) -> str:
    """Control Windows master volume via pycaw if installed."""
    from ctypes import POINTER, cast
    from comtypes import CLSCTX_ALL
    from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

    devices = AudioUtilities.GetSpeakers()
    interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
    volume = cast(interface, POINTER(IAudioEndpointVolume))

    if level is None and mute is None:
        current = round(volume.GetMasterVolumeLevelScalar() * 100)
        is_muted = bool(volume.GetMute())
        return f"Current volume is {current}% ({'muted' if is_muted else 'unmuted'})."

    parts: list[str] = []
    if level is not None:
        clamped = _clamp(level, 0, 100)
        volume.SetMasterVolumeLevelScalar(clamped / 100.0, None)
        parts.append(f"Volume set to {clamped}%")
    if mute is not None:
        volume.SetMute(1 if mute else 0, None)
        parts.append("muted" if mute else "unmuted")
    return " and ".join(parts) + "."


def _wmi_get_brightness(runner: Callable[[str], str] = _run_powershell) -> int:
    out = runner(
        "(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightness).CurrentBrightness"
    )
    return int(out.splitlines()[0].strip())


def _wmi_set_brightness(level: int, runner: Callable[[str], str] = _run_powershell) -> None:
    safe_level = _clamp(level, 0, 100)
    runner(
        f"(Get-CimInstance -Namespace root/WMI -ClassName WmiMonitorBrightnessMethods)"
        f".WmiSetBrightness(1, {safe_level})"
    )


def set_volume(
    level: int | None = None,
    mute: bool | None = None,
    *,
    pycaw_handler: Callable[[int | None, bool | None], str] | None = None,
) -> str:
    """Get or set system master volume (0-100) and/or mute state."""
    clamped_level = _clamp(level, 0, 100) if level is not None else None
    handler = pycaw_handler or _pycaw_volume
    try:
        return handler(clamped_level, mute)
    except ImportError:
        return (
            "Volume control requires the optional 'pycaw' package on Windows, "
            "which is not installed right now."
        )
    except Exception as exc:
        return f"Could not adjust system volume right now ({exc})."


def set_brightness(
    level: int | None = None,
    min_brightness: int = 10,
    *,
    sbc_module: Any | None = None,
    ps_runner: Callable[[str], str] = _run_powershell,
) -> str:
    """Get or set screen brightness, clamped between min_brightness and 100."""
    low = _clamp(min_brightness, 0, 100)

    if level is None:
        try:
            if sbc_module is None:
                import screen_brightness_control as sbc_module  # type: ignore[no-redef]
            current = sbc_module.get_brightness(display=0)
            val = current[0] if isinstance(current, list) else current
            return f"Current screen brightness is {int(val)}%."
        except ImportError:
            pass
        except Exception:
            pass

        try:
            val = _wmi_get_brightness(runner=ps_runner)
            return f"Current screen brightness is {val}%."
        except Exception as exc:
            return f"Could not read screen brightness ({exc})."

    clamped = _clamp(level, low, 100)
    try:
        if sbc_module is None:
            import screen_brightness_control as sbc_module  # type: ignore[no-redef]
        sbc_module.set_brightness(clamped)
        return f"Screen brightness set to {clamped}%."
    except ImportError:
        pass
    except Exception:
        pass

    try:
        _wmi_set_brightness(clamped, runner=ps_runner)
        return f"Screen brightness set to {clamped}%."
    except Exception as exc:
        return (
            "Could not adjust screen brightness (external monitors may not support WMI/DDC): "
            f"{exc}"
        )
