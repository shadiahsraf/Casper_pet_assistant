"""Unit tests for Iteration 2 voice (TTS, STT, config, and avatar state flow)."""

from __future__ import annotations

import os
import wave
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PyQt6.QtWidgets import QApplication

from app.brain.groq_client import GroqClient
from app.config import (
    DEFAULT_ASSETS_DIR,
    DEFAULT_GROQ_WHISPER_MODEL,
    DEFAULT_LOCAL_WHISPER_MODEL,
    DEFAULT_TTS_VOICE_AR,
    DEFAULT_TTS_VOICE_EN,
    AppConfig,
    ConfigError,
    load_config,
)
from app.ui.pet_window import AvatarState, PetWindow
from app.voice import tts as tts_module
from app.voice.stt import AudioRecorder, STTError, transcribe_audio
from app.voice.tts import TTSError, clean_text_for_tts, select_tts_voice, synthesize_speech_to_file


def _clear_voice_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in (
        "GROQ_API_KEY",
        "CASPER_TTS_ENABLED",
        "CASPER_TTS_VOICE_AR",
        "CASPER_TTS_VOICE_EN",
        "CASPER_STT_PROVIDER",
        "CASPER_WHISPER_MODEL",
    ):
        monkeypatch.delenv(key, raising=False)


def test_voice_config_defaults_and_local_stt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _clear_voice_env(monkeypatch)
    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_test_123\n", encoding="utf-8")

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.tts_enabled is False
    assert cfg.tts_voice_ar == DEFAULT_TTS_VOICE_AR
    assert cfg.tts_voice_en == DEFAULT_TTS_VOICE_EN
    assert cfg.stt_provider == "groq"
    assert cfg.whisper_model == DEFAULT_GROQ_WHISPER_MODEL

    env_file.write_text(
        "GROQ_API_KEY=gsk_test_123\nCASPER_TTS_ENABLED=true\nCASPER_STT_PROVIDER=local\n",
        encoding="utf-8",
    )
    cfg_local = load_config(env_path=env_file, override=True)
    assert cfg_local.tts_enabled is True
    assert cfg_local.stt_provider == "local"
    assert cfg_local.whisper_model == DEFAULT_LOCAL_WHISPER_MODEL

    env_file.write_text(
        "GROQ_API_KEY=gsk_test_123\nCASPER_STT_PROVIDER=invalid\n",
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="CASPER_STT_PROVIDER"):
        load_config(env_path=env_file, override=True)


def test_clean_text_for_tts_and_voice_selection() -> None:
    raw = "**Meow!** Check [this link](https://example.com) `print(1)` 🐾✨"
    assert clean_text_for_tts(raw) == "Meow! Check this link print(1)"

    assert select_tts_voice("أهلاً بك يا صديقي") == DEFAULT_TTS_VOICE_AR
    assert select_tts_voice("Hello my friend!") == DEFAULT_TTS_VOICE_EN


def test_synthesize_speech_to_file_mocked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[str, str]] = []

    class FakeCommunicate:
        def __init__(self, text: str, voice: str) -> None:
            calls.append((text, voice))

        async def save(self, path: str) -> None:
            Path(path).write_bytes(b"ID3-FAKE-MP3")

    monkeypatch.setattr(tts_module.edge_tts, "Communicate", FakeCommunicate)

    out_file = tmp_path / "reply.mp3"
    result = synthesize_speech_to_file("Hello **Casper** 🐾", DEFAULT_TTS_VOICE_EN, out_file)
    assert result == out_file
    assert out_file.read_bytes() == b"ID3-FAKE-MP3"
    assert calls == [("Hello Casper", DEFAULT_TTS_VOICE_EN)]

    with pytest.raises(TTSError, match="No speakable text"):
        synthesize_speech_to_file("🐾✨", DEFAULT_TTS_VOICE_EN, tmp_path / "empty.mp3")


def test_audio_recorder_missing_mic_and_silent_audio(tmp_path: Path) -> None:
    def failing_stream(**_kwargs):
        raise RuntimeError("No input device")

    recorder = AudioRecorder(stream_factory=failing_stream)
    with pytest.raises(STTError, match="microphone"):
        recorder.start()

    # Valid stream but silent audio -> STTError
    captured_cb = {}

    class FakeStream:
        def __init__(self, **kwargs):
            captured_cb["fn"] = kwargs["callback"]

        def start(self):
            captured_cb["fn"](np.zeros((3200, 1), dtype="int16"), 3200, None, None)

        def stop(self):
            pass

        def close(self):
            pass

    silent_rec = AudioRecorder(stream_factory=FakeStream)
    silent_rec.start()
    with pytest.raises(STTError, match="too quiet"):
        silent_rec.stop(tmp_path / "silent.wav")

    # Loud enough audio -> valid WAV file
    class LoudStream(FakeStream):
        def start(self):
            samples = np.full((3200, 1), 1500, dtype="int16")
            captured_cb["fn"](samples, 3200, None, None)

    loud_rec = AudioRecorder(stream_factory=LoudStream)
    loud_rec.start()
    wav_path = loud_rec.stop(tmp_path / "speech.wav")
    assert wav_path.exists()
    with wave.open(str(wav_path), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16_000


def test_transcribe_audio_groq_and_local_fallback(tmp_path: Path) -> None:
    wav_path = tmp_path / "sample.wav"
    wav_path.write_bytes(b"RIFF-FAKE-WAV")

    class FakeTranscriptions:
        def create(self, file, model):
            assert model == DEFAULT_GROQ_WHISPER_MODEL
            assert file[0] == "sample.wav"
            return SimpleNamespace(text="Hello Casper!")

    fake_groq = SimpleNamespace(audio=SimpleNamespace(transcriptions=FakeTranscriptions()))
    assert (
        transcribe_audio(
            wav_path,
            groq_api_key="gsk_test",
            provider="groq",
            groq_client=fake_groq,
        )
        == "Hello Casper!"
    )

    # When Groq fails, falls back to local Whisper model
    class FailingTranscriptions:
        def create(self, **_kwargs):
            raise RuntimeError("Offline")

    class FakeLocalModel:
        def transcribe(self, path):
            assert path == str(wav_path)
            return [SimpleNamespace(text="مرحبا"), SimpleNamespace(text="كاسبر")], None

    failing_groq = SimpleNamespace(audio=SimpleNamespace(transcriptions=FailingTranscriptions()))
    assert (
        transcribe_audio(
            wav_path,
            groq_api_key="gsk_test",
            provider="groq",
            groq_client=failing_groq,
            local_model=FakeLocalModel(),
        )
        == "مرحبا كاسبر"
    )


def test_voice_avatar_state_transitions(monkeypatch: pytest.MonkeyPatch) -> None:
    os.environ["QT_QPA_PLATFORM"] = "offscreen"
    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(
        groq_api_key="gsk_test",
        assets_dir=DEFAULT_ASSETS_DIR,
        tts_enabled=True,
    )
    win = PetWindow(cfg, GroqClient("gsk_test", client=object()))
    monkeypatch.setattr(win.tts_player, "speak", lambda _text: None)

    # LISTENING -> THINKING -> SPEAKING -> IDLE
    win._on_recording_started()
    assert win.controller.state == AvatarState.LISTENING

    win._on_recording_stopped()
    assert win.controller.state == AvatarState.THINKING

    win._on_reply_received("Meow, I hear you!")
    win._on_tts_playback_started()
    assert win.controller.state == AvatarState.SPEAKING

    win._on_tts_playback_finished()
    assert win.controller.state == AvatarState.IDLE

    win.close()
    assert app is not None
