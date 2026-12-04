"""Configuration loader and validation for Casper Desktop Pet."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ASSETS_DIR = PROJECT_ROOT / "assets" / "avatar"
DEFAULT_MODEL = "qwen/qwen3.8-27b"
DEFAULT_FALLBACK_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
SUPPORTED_LANGUAGES = ("en", "ar")
SUPPORTED_STT_PROVIDERS = ("groq", "local")
DEFAULT_TTS_VOICE_AR = "ar-EG-SalmaNeural"
DEFAULT_TTS_VOICE_EN = "en-US-AriaNeural"
DEFAULT_GROQ_WHISPER_MODEL = "whisper-large-v3-turbo"
DEFAULT_LOCAL_WHISPER_MODEL = "base"
DEFAULT_ALLOWED_APPS = ("whatsapp", "notepad", "calc", "explorer", "code")
DEFAULT_NOTES_FILE = Path("data") / "casper_notes.json"
DEFAULT_CONTACTS_FILE = Path("data") / "contacts.json"
DEFAULT_REMINDERS_FILE = Path("data") / "casper_reminders.json"
DEFAULT_SUMMARIES_DIR = Path("data") / "summaries"
DEFAULT_STICKY_NOTES_FILE = Path("data") / "sticky_notes.json"
DEFAULT_MAX_VISIBLE_STICKIES = 4
DEFAULT_MIN_BRIGHTNESS = 10
DEFAULT_SMTP_PORT = 587
_ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
_LATIN_RE = re.compile(r"[A-Za-z]")


class ConfigError(ValueError):
    """Raised when required configuration is missing or invalid."""


def _parse_csv_tuple(raw: str | None, default: tuple[str, ...]) -> tuple[str, ...]:
    """Parse a comma-separated env var into a normalized deduplicated tuple."""
    if raw is None:
        return default
    seen: set[str] = set()
    items: list[str] = []
    for part in raw.split(","):
        cleaned = part.strip().lower()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            items.append(cleaned)
    return tuple(items)


def _parse_bool(name: str, raw: str | None, default: bool) -> bool:
    """Parse a boolean environment variable."""
    if raw is None or raw.strip() == "":
        return default
    val = raw.strip().lower()
    if val in ("1", "true", "yes", "on"):
        return True
    if val in ("0", "false", "no", "off"):
        return False
    raise ConfigError(f"Configuration '{name}' must be a boolean, got {raw!r}.")


def _parse_int(name: str, raw: str | None, default: int) -> int:
    """Parse an integer environment variable with a clear error on failure."""
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Configuration '{name}' must be an integer, got {raw!r}.") from exc


def _parse_model_list(primary: str, raw_fallbacks: str | None) -> tuple[str, ...]:
    """Build a deduplicated, ordered tuple of models starting with primary."""
    candidates = [primary]
    if raw_fallbacks is None:
        candidates.extend(DEFAULT_FALLBACK_MODELS)
    else:
        candidates.extend(item.strip() for item in raw_fallbacks.split(",") if item.strip())

    seen: set[str] = set()
    ordered: list[str] = []
    for model_name in candidates:
        if model_name not in seen:
            seen.add(model_name)
            ordered.append(model_name)
    return tuple(ordered)


def is_rtl_language(language: str) -> bool:
    """Return True if the given language code uses right-to-left layout."""
    return language.strip().lower().startswith("ar")


def detect_text_direction(text: str, fallback_language: str = "en") -> str:
    """Detect 'rtl' or 'ltr' from text content, falling back to language setting."""
    if _ARABIC_RE.search(text):
        return "rtl"
    if _LATIN_RE.search(text):
        return "ltr"
    return "rtl" if is_rtl_language(fallback_language) else "ltr"


@dataclass(frozen=True)
class AppConfig:
    """Application settings loaded from environment variables."""

    groq_api_key: str
    groq_model: str = DEFAULT_MODEL
    groq_models: tuple[str, ...] = (DEFAULT_MODEL, *DEFAULT_FALLBACK_MODELS)
    window_x: int = 100
    window_y: int = 100
    pet_size: int = 96
    default_language: str = "en"
    idle_seconds: int = 20
    initial_energy: int = 85
    assets_dir: Path = DEFAULT_ASSETS_DIR
    tts_enabled: bool = False
    tts_voice_ar: str = DEFAULT_TTS_VOICE_AR
    tts_voice_en: str = DEFAULT_TTS_VOICE_EN
    stt_provider: str = "groq"
    whisper_model: str = DEFAULT_GROQ_WHISPER_MODEL
    allowed_apps: tuple[str, ...] = DEFAULT_ALLOWED_APPS
    notes_file: Path = PROJECT_ROOT / DEFAULT_NOTES_FILE
    contacts_file: Path = PROJECT_ROOT / DEFAULT_CONTACTS_FILE
    reminders_file: Path = PROJECT_ROOT / DEFAULT_REMINDERS_FILE
    summaries_dir: Path = PROJECT_ROOT / DEFAULT_SUMMARIES_DIR
    sticky_notes_file: Path = PROJECT_ROOT / DEFAULT_STICKY_NOTES_FILE
    max_visible_stickies: int = DEFAULT_MAX_VISIBLE_STICKIES
    min_brightness: int = DEFAULT_MIN_BRIGHTNESS
    smtp_host: str = ""
    smtp_port: int = DEFAULT_SMTP_PORT
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = ""

    @property
    def is_rtl(self) -> bool:
        """Whether the default language is right-to-left."""
        return is_rtl_language(self.default_language)


def load_config(env_path: Path | str | None = None, *, override: bool = False) -> AppConfig:
    """Load and validate application configuration from .env and environment variables.

    Args:
        env_path: Optional explicit path to a .env file. Defaults to project root .env.
        override: Whether .env values should override already-set environment variables.

    Raises:
        ConfigError: If GROQ_API_KEY is missing/placeholder or a setting is invalid.
    """
    target_env = Path(env_path) if env_path is not None else PROJECT_ROOT / ".env"
    if target_env.exists():
        load_dotenv(dotenv_path=target_env, override=override)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    if not api_key or api_key == "your_groq_api_key_here":
        raise ConfigError(
            "GROQ_API_KEY is missing. Copy .env.example to .env and set a valid "
            "free-tier API key from GroqCloud (https://console.groq.com/keys)."
        )

    model = os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL
    raw_fallbacks = os.getenv("GROQ_FALLBACK_MODELS")
    groq_models = _parse_model_list(model, raw_fallbacks)

    language = os.getenv("CASPER_LANGUAGE", "en").strip().lower()
    if language not in SUPPORTED_LANGUAGES:
        raise ConfigError(
            f"CASPER_LANGUAGE must be one of {SUPPORTED_LANGUAGES}, got {language!r}."
        )

    window_x = _parse_int("CASPER_WINDOW_X", os.getenv("CASPER_WINDOW_X"), 100)
    window_y = _parse_int("CASPER_WINDOW_Y", os.getenv("CASPER_WINDOW_Y"), 100)
    pet_size = _parse_int("CASPER_PET_SIZE", os.getenv("CASPER_PET_SIZE"), 96)
    if pet_size < 24:
        raise ConfigError(f"CASPER_PET_SIZE must be at least 24, got {pet_size}.")

    idle_seconds = _parse_int("CASPER_IDLE_SECONDS", os.getenv("CASPER_IDLE_SECONDS"), 20)
    if idle_seconds < 1:
        raise ConfigError(f"CASPER_IDLE_SECONDS must be at least 1, got {idle_seconds}.")

    initial_energy = _parse_int("CASPER_INITIAL_ENERGY", os.getenv("CASPER_INITIAL_ENERGY"), 85)
    if not 0 <= initial_energy <= 100:
        raise ConfigError(
            f"CASPER_INITIAL_ENERGY must be between 0 and 100, got {initial_energy}."
        )

    tts_enabled = _parse_bool("CASPER_TTS_ENABLED", os.getenv("CASPER_TTS_ENABLED"), False)
    tts_voice_ar = os.getenv("CASPER_TTS_VOICE_AR", DEFAULT_TTS_VOICE_AR).strip() or DEFAULT_TTS_VOICE_AR
    tts_voice_en = os.getenv("CASPER_TTS_VOICE_EN", DEFAULT_TTS_VOICE_EN).strip() or DEFAULT_TTS_VOICE_EN

    stt_provider = os.getenv("CASPER_STT_PROVIDER", "groq").strip().lower()
    if stt_provider not in SUPPORTED_STT_PROVIDERS:
        raise ConfigError(
            f"CASPER_STT_PROVIDER must be one of {SUPPORTED_STT_PROVIDERS}, got {stt_provider!r}."
        )

    default_whisper = (
        DEFAULT_LOCAL_WHISPER_MODEL if stt_provider == "local" else DEFAULT_GROQ_WHISPER_MODEL
    )
    whisper_model = os.getenv("CASPER_WHISPER_MODEL", default_whisper).strip() or default_whisper
    allowed_apps = _parse_csv_tuple(os.getenv("CASPER_ALLOWED_APPS"), DEFAULT_ALLOWED_APPS)
    raw_notes = os.getenv("CASPER_NOTES_FILE", "").strip()
    notes_path = Path(raw_notes) if raw_notes else DEFAULT_NOTES_FILE
    if not notes_path.is_absolute():
        notes_path = PROJECT_ROOT / notes_path

    raw_contacts = os.getenv("CASPER_CONTACTS_FILE", "").strip()
    contacts_path = Path(raw_contacts) if raw_contacts else DEFAULT_CONTACTS_FILE
    if not contacts_path.is_absolute():
        contacts_path = PROJECT_ROOT / contacts_path

    raw_reminders = os.getenv("CASPER_REMINDERS_FILE", "").strip()
    reminders_path = Path(raw_reminders) if raw_reminders else DEFAULT_REMINDERS_FILE
    if not reminders_path.is_absolute():
        reminders_path = PROJECT_ROOT / reminders_path

    raw_summaries = os.getenv("CASPER_SUMMARIES_DIR", "").strip()
    summaries_path = Path(raw_summaries) if raw_summaries else DEFAULT_SUMMARIES_DIR
    if not summaries_path.is_absolute():
        summaries_path = PROJECT_ROOT / summaries_path

    raw_stickies = os.getenv("CASPER_STICKY_NOTES_FILE", "").strip()
    stickies_path = Path(raw_stickies) if raw_stickies else DEFAULT_STICKY_NOTES_FILE
    if not stickies_path.is_absolute():
        stickies_path = PROJECT_ROOT / stickies_path

    max_visible_stickies = _parse_int(
        "CASPER_MAX_VISIBLE_STICKIES",
        os.getenv("CASPER_MAX_VISIBLE_STICKIES"),
        DEFAULT_MAX_VISIBLE_STICKIES,
    )
    if max_visible_stickies < 1:
        raise ConfigError(
            f"CASPER_MAX_VISIBLE_STICKIES must be at least 1, got {max_visible_stickies}."
        )

    min_brightness = _parse_int(
        "CASPER_MIN_BRIGHTNESS", os.getenv("CASPER_MIN_BRIGHTNESS"), DEFAULT_MIN_BRIGHTNESS
    )
    if not 0 <= min_brightness <= 100:
        raise ConfigError(
            f"CASPER_MIN_BRIGHTNESS must be between 0 and 100, got {min_brightness}."
        )

    smtp_host = os.getenv("CASPER_SMTP_HOST", "").strip()
    smtp_port = _parse_int("CASPER_SMTP_PORT", os.getenv("CASPER_SMTP_PORT"), DEFAULT_SMTP_PORT)
    smtp_user = os.getenv("CASPER_SMTP_USER", "").strip()
    smtp_password = os.getenv("CASPER_SMTP_PASSWORD", "").strip()
    smtp_from = os.getenv("CASPER_SMTP_FROM", "").strip() or smtp_user

    return AppConfig(
        groq_api_key=api_key,
        groq_model=model,
        groq_models=groq_models,
        window_x=window_x,
        window_y=window_y,
        pet_size=pet_size,
        default_language=language,
        idle_seconds=idle_seconds,
        initial_energy=initial_energy,
        assets_dir=DEFAULT_ASSETS_DIR,
        tts_enabled=tts_enabled,
        tts_voice_ar=tts_voice_ar,
        tts_voice_en=tts_voice_en,
        stt_provider=stt_provider,
        whisper_model=whisper_model,
        allowed_apps=allowed_apps,
        notes_file=notes_path,
        contacts_file=contacts_path,
        reminders_file=reminders_path,
        summaries_dir=summaries_path,
        sticky_notes_file=stickies_path,
        max_visible_stickies=max_visible_stickies,
        min_brightness=min_brightness,
        smtp_host=smtp_host,
        smtp_port=smtp_port,
        smtp_user=smtp_user,
        smtp_password=smtp_password,
        smtp_from=smtp_from,
    )
