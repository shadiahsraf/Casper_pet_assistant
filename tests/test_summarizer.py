"""Unit tests for Casper's safe text summarization and file-saving tool."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.brain.groq_client import GroqClient
from app.config import AppConfig, load_config
from app.tools.guardrails import GuardrailError, SafetyLevel
from app.tools.registry import build_default_registry
from app.tools.summarizer_tool import resolve_summary_path, summarize_and_save


def test_summaries_dir_config_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("CASPER_SUMMARIES_DIR", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text("GROQ_API_KEY=gsk_test_123\n", encoding="utf-8")

    cfg = load_config(env_path=env_file, override=True)
    assert cfg.summaries_dir.name == "summaries"
    assert cfg.summaries_dir.parent.name == "data"


def test_summarize_and_save_default_dir_and_exact_path(tmp_path: Path) -> None:
    summaries_dir = tmp_path / "data" / "summaries"
    fixed_now = datetime(2026, 11, 25, 22, 45, 0)

    class FakeGroq:
        def complete_stateless(self, _sys_p: str, _user_p: str) -> str:
            return "- النقطة الأولى\n- النقطة الثانية"

    result = summarize_and_save(
        content="نص عربي طويل عن المحاضرة الأولى.",
        summaries_dir=summaries_dir,
        groq_client=FakeGroq(),
        now_fn=lambda: fixed_now,
    )
    expected_path = (summaries_dir / "summary_20261125_224500.txt").resolve()
    assert expected_path.exists()
    assert expected_path.read_text(encoding="utf-8") == "- النقطة الأولى\n- النقطة الثانية"
    assert str(expected_path) in result


def test_summarize_rejects_unsafe_extensions_and_system_paths(tmp_path: Path) -> None:
    summaries_dir = tmp_path / "summaries"

    for bad in ("script.py", "run.exe", "evil.bat", "hack.ps1", ".env", ".env.local"):
        with pytest.raises(GuardrailError):
            resolve_summary_path(summaries_dir, output_path=str(tmp_path / bad))

    for sys_path in (r"C:\Windows\Temp\note.txt", r"C:\Program Files\note.md"):
        with pytest.raises(GuardrailError, match="system directory"):
            resolve_summary_path(summaries_dir, output_path=sys_path)


def test_summarize_custom_path_and_existing_file_require_confirmation(tmp_path: Path) -> None:
    summaries_dir = tmp_path / "data" / "summaries"
    custom_file = tmp_path / "custom" / "lecture1.md"

    # Inside summaries_dir and new -> DIRECT
    p_default, needs_default = resolve_summary_path(summaries_dir, filename="notes.txt")
    assert p_default == (summaries_dir / "notes.txt").resolve()
    assert needs_default is False

    # Outside summaries_dir -> CONFIRMATION_REQUIRED
    p_custom, needs_custom = resolve_summary_path(summaries_dir, output_path=str(custom_file))
    assert p_custom == custom_file.resolve()
    assert needs_custom is True

    # Existing file inside summaries_dir -> CONFIRMATION_REQUIRED
    summaries_dir.mkdir(parents=True, exist_ok=True)
    existing = summaries_dir / "existing.txt"
    existing.write_text("old", encoding="utf-8")
    _, needs_overwrite = resolve_summary_path(summaries_dir, filename="existing.txt")
    assert needs_overwrite is True


def test_summarize_and_save_groq_confirmation_flow(tmp_path: Path) -> None:
    summaries_dir = tmp_path / "data" / "summaries"
    custom_target = tmp_path / "notes" / "lecture1.txt"
    cfg = AppConfig(groq_api_key="gsk_test", summaries_dir=summaries_dir)

    calls = [0]

    class FakeCompletions:
        def create(self, model, messages, temperature, **_kwargs):
            calls[0] += 1
            if calls[0] == 1 and _kwargs.get("tools"):
                tc = SimpleNamespace(
                    id="c_sum",
                    function=SimpleNamespace(
                        name="summarize_and_save",
                        arguments=json.dumps(
                            {
                                "content": "Long lecture text about Python.",
                                "output_path": str(custom_target),
                                "style": "bullets",
                            }
                        ),
                    ),
                )
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="", tool_calls=[tc]))]
                )
            if messages[0]["role"] == "system" and "summarizer" in messages[0]["content"].lower():
                return SimpleNamespace(
                    choices=[SimpleNamespace(message=SimpleNamespace(content="- Python summary"))]
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content=f"Saved your summary to {custom_target.resolve()}")
                    )
                ]
            )

    client = GroqClient(
        api_key="gsk_test",
        client=SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions())),
    )
    registry = build_default_registry(cfg, ai_client=client)
    client.tool_registry = registry

    turn = client.generate_turn("Summarize this and save to lecture1.txt")
    assert turn.pending_confirmation is not None
    assert turn.pending_confirmation.tool_request.safety_level == SafetyLevel.CONFIRMATION_REQUIRED
    assert str(custom_target.resolve()) in turn.pending_confirmation.tool_request.summary
    assert not custom_target.exists()

    reply = client.execute_confirmed_tool(turn.pending_confirmation)
    assert custom_target.exists()
    assert custom_target.read_text(encoding="utf-8") == "- Python summary"
    assert str(custom_target.resolve()) in reply
