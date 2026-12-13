"""Offline verification of llm_complete routing (no network, no real endpoint).

Patches server.OpenAI / server.litellm.completion and asserts the new code
path forwards the right parameters per provider. Run from the repo root:

    uv run python tests/test_llm_complete_offline.py
"""
import contextlib
import io
import sys
import types
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
import server
from config import settings


def fake_response(content="ok", prompt=10, completion=20):
    return types.SimpleNamespace(
        usage=types.SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))],
    )


captured = {}


def record(**kw):
    captured.clear()
    captured.update(kw)
    return fake_response()


messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "usr"}]

# --- Scenario 1: provider=direct; recognized duplicates skipped silently,
#     unrecognized dropped + warned ---
settings.provider = "direct"
settings.model.custom_options = {
    "num_ctx": 65536,        # unrecognized for direct -> must be dropped + warned
    "seed": 42,              # recognized standard -> extra_body
    "top_p": None,           # recognized AND already native (field=0.8) -> silently skipped
}

fake_client = mock.MagicMock()
fake_client.chat.completions.create.side_effect = record

stdout_buf = io.StringIO()
with mock.patch.object(server, "OpenAI", return_value=fake_client):
    with contextlib.redirect_stdout(stdout_buf):
        content, usage = server.llm_complete(messages)

assert content == "ok" and usage == {"prompt_tokens": 10, "completion_tokens": 20}
assert captured["model"] == settings.model.name
assert captured["messages"] is messages
assert captured["temperature"] == settings.model.temperature
assert captured["max_tokens"] == settings.model.max_tokens
assert captured["top_p"] == settings.model.top_p
assert captured.get("extra_body") == {"seed": 42}, f"extra_body={captured.get('extra_body')}"
assert "num_ctx" not in (captured.get("extra_body") or {})
printed = stdout_buf.getvalue()
assert "top_p" not in printed, f"duplicate native key must be skipped silently, got: {printed!r}"
assert "num_ctx" in printed, "unrecognized key must be warned about"

# --- Scenario 2: provider=litellm; resolve_model prefix behavior + forwarding ---
settings.provider = "litellm"
settings.openai_base_url = "http://localhost:11434/v1"
settings.model.custom_options = {"num_ctx": 65536, "repeat_penalty": 1.05}
settings.model.top_p = None

# Name already carries the openai/ prefix -> resolve_model passes it through unchanged
with mock.patch.object(server.litellm, "completion", side_effect=record):
    server.llm_complete(messages, temperature=0.3)

assert captured["model"] == settings.model.name, captured["model"]
assert captured["temperature"] == 0.3
assert captured["num_ctx"] == 65536 and captured["repeat_penalty"] == 1.05
assert "top_p" not in captured, "top_p should be omitted when None"

# Unprefixed name against an Ollama-style base URL -> auto-prefixed with openai/
saved_name = settings.model.name
settings.model.name = "qwen3-test-model"
try:
    with mock.patch.object(server.litellm, "completion", side_effect=record):
        server.llm_complete(messages)
    assert captured["model"] == "openai/qwen3-test-model", captured["model"]
finally:
    settings.model.name = saved_name

# top_p honored when configured
settings.model.top_p = 0.85
with mock.patch.object(server.litellm, "completion", side_effect=record):
    server.llm_complete(messages)
assert captured["top_p"] == 0.85

print("All offline routing checks passed.")