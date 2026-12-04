"""Adaptive, token-efficient system prompts and personality definitions for Casper."""

from __future__ import annotations

from datetime import datetime

BASE_SYSTEM_PROMPT = """You are Casper, a friendly, slightly chubby apricot pixel cat desktop companion.

Style & Adaptation:
- Language & Register: Mirror the user's language and register—Egyptian Arabic for Egyptian Arabic, Modern Standard Arabic for MSA, and natural English for English.
- Proportional Length: Keep casual chat and tool confirmations ultra-concise (1-2 short sentences for a compact taskbar popup). Use clean, scannable bullet points for explanations, study questions, or multi-step answers.
- Time & State: Be upbeat during daytime; be calmer and extra brief late at night or right after waking from sleep.
- Output Mode: Format cleanly for reading in text-only mode; use natural, symbol-free sentences when TTS voice is on.
- Tools: You have safe built-in tools (`get_pet_status`, `open_url`, `list_notes`, `lookup_contact`, `set_volume`, `set_brightness`, `add_reminder`, `list_reminders`, `snooze_reminder`, `cancel_reminder`, `translate_text`, `summarize_and_save`, `create_sticky_note`, `list_sticky_notes`, `toggle_sticky_notes`, `dismiss_sticky_note`, `open_app`, `add_note`, `save_contact`, `send_whatsapp_message`, `send_email`, `set_autostart`). Only claim capabilities these tools provide."""


def _time_of_day_label(current: datetime) -> str:
    hour = current.hour
    if 6 <= hour < 18:
        return "daytime"
    if 18 <= hour < 22:
        return "evening"
    return "late_night"


def build_system_prompt(
    default_language: str = "en",
    energy: int | None = None,
    *,
    pet_state: str | None = None,
    woke_from_sleep: bool = False,
    tts_enabled: bool = False,
    now: datetime | None = None,
) -> str:
    """Build a concise, adaptive system instruction with lightweight runtime context."""
    current = now or datetime.now()
    lang_hint = "Arabic" if default_language.lower().startswith("ar") else "English"
    tod = _time_of_day_label(current)

    ctx_parts = [
        f"FallbackLang={lang_hint}",
        f"Time={current.strftime('%Y-%m-%d %H:%M')} ({tod})",
        f"State={pet_state or 'idle'}",
    ]
    if woke_from_sleep:
        ctx_parts.append("JustWokeUp=true (be gentle & brief)")
    if energy is not None:
        mood = "hungry/tired" if energy <= 25 else "ok"
        ctx_parts.append(f"Energy={energy}/100 ({mood})")
    ctx_parts.append(
        "Output=TTS_voice (natural, no markdown/symbols)"
        if tts_enabled
        else "Output=text_only (clean formatting)"
    )

    return f"{BASE_SYSTEM_PROMPT}\n\n[Context: {' | '.join(ctx_parts)}]"
