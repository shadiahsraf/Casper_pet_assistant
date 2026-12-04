"""Text-to-Speech (TTS) module using edge-tts and PyQt6 QMediaPlayer."""

from __future__ import annotations

import asyncio
import logging
import re
import tempfile
from pathlib import Path
from typing import Any

import edge_tts
from PyQt6.QtCore import QObject, QThread, QUrl, pyqtSignal, pyqtSlot
from PyQt6.QtMultimedia import QAudioOutput, QMediaPlayer

from app.config import DEFAULT_TTS_VOICE_AR, DEFAULT_TTS_VOICE_EN, detect_text_direction

logger = logging.getLogger(__name__)

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]+\)")
_CODE_BLOCK_RE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE_RE = re.compile(r"`([^`]*)`")
_MD_SYMBOLS_RE = re.compile(r"[*_~#>]+")
_EMOJI_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)
_WHITESPACE_RE = re.compile(r"\s+")


class TTSError(RuntimeError):
    """Raised when TTS synthesis or playback fails."""


def clean_text_for_tts(text: str) -> str:
    """Strip markdown formatting and emojis so speech sounds natural."""
    cleaned = _CODE_BLOCK_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _INLINE_CODE_RE.sub(r"\1", cleaned)
    cleaned = _MD_SYMBOLS_RE.sub(" ", cleaned)
    cleaned = _EMOJI_RE.sub(" ", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


def select_tts_voice(
    text: str,
    voice_ar: str = DEFAULT_TTS_VOICE_AR,
    voice_en: str = DEFAULT_TTS_VOICE_EN,
    fallback_language: str = "en",
) -> str:
    """Select Arabic or English neural voice based on text content."""
    direction = detect_text_direction(text, fallback_language=fallback_language)
    return voice_ar if direction == "rtl" else voice_en


async def _synthesize_async(text: str, voice: str, output_path: Path) -> None:
    communicate = edge_tts.Communicate(text=text, voice=voice)
    await communicate.save(str(output_path))


def synthesize_speech_to_file(
    text: str,
    voice: str,
    output_path: Path | None = None,
) -> Path:
    """Synthesize cleaned text to an MP3 file using edge-tts."""
    cleaned = clean_text_for_tts(text)
    if not cleaned:
        raise TTSError("No speakable text after cleanup.")

    target = output_path
    if target is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".mp3", delete=False)
        target = Path(tmp.name)
        tmp.close()

    try:
        asyncio.run(_synthesize_async(cleaned, voice, target))
    except Exception as exc:
        target.unlink(missing_ok=True)
        raise TTSError(f"edge-tts synthesis failed: {exc}") from exc

    return target


class _TTSSynthesizeWorker(QObject):
    """Background worker that runs edge-tts synthesis without blocking the UI."""

    finished = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(self, text: str, voice: str) -> None:
        super().__init__()
        self._text = text
        self._voice = voice

    @pyqtSlot()
    def run(self) -> None:
        try:
            path = synthesize_speech_to_file(self._text, self._voice)
            self.finished.emit(str(path))
        except TTSError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # pragma: no cover - defensive guard
            self.failed.emit(f"Unexpected TTS error: {exc}")


class TTSPlayer(QObject):
    """Asynchronous TTS synthesizer and audio player synchronized with avatar states."""

    playback_started = pyqtSignal()
    playback_finished = pyqtSignal()
    playback_failed = pyqtSignal(str)

    def __init__(
        self,
        voice_ar: str = DEFAULT_TTS_VOICE_AR,
        voice_en: str = DEFAULT_TTS_VOICE_EN,
        default_language: str = "en",
        enabled: bool = True,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.voice_ar = voice_ar
        self.voice_en = voice_en
        self.default_language = default_language
        self.enabled = enabled

        self._audio_output = QAudioOutput(self)
        self._audio_output.setVolume(0.9)
        self._player = QMediaPlayer(self)
        self._player.setAudioOutput(self._audio_output)
        self._player.playbackStateChanged.connect(self._on_playback_state_changed)
        self._player.errorOccurred.connect(self._on_media_error)

        self._thread: QThread | None = None
        self._worker: _TTSSynthesizeWorker | None = None
        self._current_file: Path | None = None
        self._started_emitted = False

    def set_enabled(self, enabled: bool) -> None:
        """Enable or mute TTS playback."""
        self.enabled = enabled
        if not enabled:
            self.stop()

    def stop(self) -> None:
        """Stop active playback and clean up temp audio file."""
        self._player.stop()
        self._cleanup_current_file()

    def speak(self, text: str) -> None:
        """Synthesize and play text asynchronously if enabled."""
        if not self.enabled:
            return
        cleaned = clean_text_for_tts(text)
        if not cleaned:
            self.playback_failed.emit("Nothing to speak.")
            return

        self.stop()
        voice = select_tts_voice(
            cleaned,
            voice_ar=self.voice_ar,
            voice_en=self.voice_en,
            fallback_language=self.default_language,
        )

        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1000)

        thread = QThread(self)
        worker = _TTSSynthesizeWorker(cleaned, voice)
        worker.moveToThread(thread)

        thread.started.connect(worker.run)
        worker.finished.connect(self._on_synthesis_finished)
        worker.failed.connect(self._on_synthesis_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        thread.finished.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._clear_thread_ref)

        self._thread = thread
        self._worker = worker
        thread.start()

    def _clear_thread_ref(self) -> None:
        self._thread = None
        self._worker = None

    def _on_synthesis_finished(self, file_path: str) -> None:
        if not self.enabled:
            Path(file_path).unlink(missing_ok=True)
            return
        self._cleanup_current_file()
        self._current_file = Path(file_path)
        self._started_emitted = False
        self._player.setSource(QUrl.fromLocalFile(file_path))
        self._player.play()

    def _on_synthesis_failed(self, error_msg: str) -> None:
        logger.warning("TTS synthesis failed: %s", error_msg)
        self.playback_failed.emit(error_msg)

    def _on_playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        if state == QMediaPlayer.PlaybackState.PlayingState and not self._started_emitted:
            self._started_emitted = True
            self.playback_started.emit()
        elif state == QMediaPlayer.PlaybackState.StoppedState and self._started_emitted:
            self._started_emitted = False
            self._cleanup_current_file()
            self.playback_finished.emit()

    def _on_media_error(self, _error: Any, error_str: str) -> None:
        logger.warning("QMediaPlayer error: %s", error_str)
        self._started_emitted = False
        self._cleanup_current_file()
        self.playback_failed.emit(error_str)

    def _cleanup_current_file(self) -> None:
        if self._current_file is not None:
            self._player.setSource(QUrl())
            self._current_file.unlink(missing_ok=True)
            self._current_file = None

    def shutdown(self) -> None:
        """Stop playback and wait briefly for any synthesis thread on close."""
        self.stop()
        if self._thread is not None and self._thread.isRunning():
            self._thread.quit()
            self._thread.wait(1500)
