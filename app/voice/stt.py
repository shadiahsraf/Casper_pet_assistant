"""Speech-to-Text (STT) module with push-to-talk recording, Groq Whisper, and local fallback."""

from __future__ import annotations

import logging
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
import sounddevice as sd
from groq import Groq
from PyQt6.QtCore import QObject, pyqtSignal, pyqtSlot

from app.config import DEFAULT_GROQ_WHISPER_MODEL, DEFAULT_LOCAL_WHISPER_MODEL

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16_000
CHANNELS = 1
MIN_DURATION_SECONDS = 0.15
SILENCE_PEAK_THRESHOLD = 100


class STTError(RuntimeError):
    """Raised when microphone recording or speech transcription fails."""


class AudioRecorder:
    """Push-to-talk microphone recorder saving 16kHz mono PCM WAV."""

    def __init__(
        self,
        samplerate: int = SAMPLE_RATE,
        channels: int = CHANNELS,
        stream_factory: Any = sd.InputStream,
    ) -> None:
        self.samplerate = samplerate
        self.channels = channels
        self._stream_factory = stream_factory
        self._stream: Any | None = None
        self._chunks: list[np.ndarray] = []
        self.is_recording = False

    def start(self) -> None:
        """Start capturing microphone audio."""
        if self.is_recording:
            return
        self._chunks.clear()

        def _callback(indata: np.ndarray, _frames: int, _time: Any, status: Any) -> None:
            if status:
                logger.debug("Audio input status: %s", status)
            self._chunks.append(indata.copy())

        try:
            self._stream = self._stream_factory(
                samplerate=self.samplerate,
                channels=self.channels,
                dtype="int16",
                callback=_callback,
            )
            self._stream.start()
            self.is_recording = True
        except Exception as exc:
            self._stream = None
            self.is_recording = False
            raise STTError(
                "Meow? I couldn't access your microphone. Please check your audio device."
            ) from exc

    def stop(self, output_path: Path | None = None) -> Path:
        """Stop recording and write captured audio to a WAV file."""
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            finally:
                self._stream = None
        self.is_recording = False

        if not self._chunks:
            raise STTError("I didn't hear anything—try holding or clicking Mic again!")

        audio = np.concatenate(self._chunks, axis=0)
        self._chunks.clear()

        min_samples = int(self.samplerate * MIN_DURATION_SECONDS)
        if audio.size < min_samples or int(np.max(np.abs(audio))) < SILENCE_PEAK_THRESHOLD:
            raise STTError("That sounded too quiet or short—could you try again?")

        target = output_path
        if target is None:
            tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            target = Path(tmp.name)
            tmp.close()

        with wave.open(str(target), "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(2)  # 16-bit PCM
            wf.setframerate(self.samplerate)
            wf.writeframes(audio.tobytes())

        return target


def _transcribe_with_groq(
    wav_path: Path,
    groq_api_key: str,
    model: str,
    groq_client: Any | None = None,
) -> str:
    client = (
        groq_client
        if groq_client is not None
        else Groq(api_key=groq_api_key, timeout=15.0, max_retries=0)
    )
    with wav_path.open("rb") as audio_file:
        result = client.audio.transcriptions.create(
            file=(wav_path.name, audio_file.read()),
            model=model,
        )
    text = result if isinstance(result, str) else getattr(result, "text", "")
    return (text or "").strip()


def _transcribe_with_local_whisper(
    wav_path: Path,
    model_name: str = DEFAULT_LOCAL_WHISPER_MODEL,
    local_model: Any | None = None,
) -> str:
    if local_model is None:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise STTError(
                "Local offline STT requires 'faster-whisper', which is not installed."
            ) from exc
        local_model = WhisperModel(model_name, device="cpu", compute_type="int8")

    segments, _info = local_model.transcribe(str(wav_path))
    return " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()).strip()


def transcribe_audio(
    wav_path: Path,
    *,
    groq_api_key: str | None = None,
    provider: str = "groq",
    whisper_model: str = DEFAULT_GROQ_WHISPER_MODEL,
    groq_client: Any | None = None,
    local_model: Any | None = None,
) -> str:
    """Transcribe a WAV file using Groq Whisper, with optional local faster-whisper fallback."""
    if not wav_path.exists():
        raise STTError("Recorded audio file was not found.")

    text = ""
    if provider == "groq" and (groq_api_key or groq_client is not None):
        try:
            text = _transcribe_with_groq(
                wav_path,
                groq_api_key=groq_api_key or "",
                model=whisper_model,
                groq_client=groq_client,
            )
        except Exception as exc:
            logger.warning("Groq Whisper transcription failed (%s); trying local fallback.", exc)
            try:
                text = _transcribe_with_local_whisper(
                    wav_path,
                    model_name=DEFAULT_LOCAL_WHISPER_MODEL,
                    local_model=local_model,
                )
            except STTError as local_exc:
                raise STTError(
                    "Meow... I couldn't transcribe that audio right now."
                ) from local_exc
    else:
        text = _transcribe_with_local_whisper(
            wav_path,
            model_name=whisper_model or DEFAULT_LOCAL_WHISPER_MODEL,
            local_model=local_model,
        )

    if not text:
        raise STTError("I couldn't catch any words—could you say that again?")
    return text


class STTWorker(QObject):
    """Background worker that transcribes a WAV file and cleans it up."""

    finished = pyqtSignal(str)
    failed = pyqtSignal(str)

    def __init__(
        self,
        wav_path: Path,
        groq_api_key: str | None,
        provider: str = "groq",
        whisper_model: str = DEFAULT_GROQ_WHISPER_MODEL,
    ) -> None:
        super().__init__()
        self._wav_path = wav_path
        self._groq_api_key = groq_api_key
        self._provider = provider
        self._whisper_model = whisper_model

    @pyqtSlot()
    def run(self) -> None:
        try:
            text = transcribe_audio(
                self._wav_path,
                groq_api_key=self._groq_api_key,
                provider=self._provider,
                whisper_model=self._whisper_model,
            )
            self.finished.emit(text)
        except STTError as exc:
            self.failed.emit(str(exc))
        except Exception as exc:  # pragma: no cover - defensive guard
            self.failed.emit(f"Speech transcription error: {exc}")
        finally:
            self._wav_path.unlink(missing_ok=True)
