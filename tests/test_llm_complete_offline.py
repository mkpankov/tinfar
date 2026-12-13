"""Offline verification of llm_complete routing (no network, no real endpoint).

Patches server.OpenAI / server.litellm.completion and asserts the new code
path forwards the right parameters per provider. Run from the repo root:

    uv run pytest tests/test_llm_complete_offline.py
"""
import contextlib
import io
import types
from unittest import mock

import pytest

import config  # noqa: F401 (loads settings from config.yaml)
import server
from config import settings


def fake_response(content="ok", prompt=10, completion=20):
    return types.SimpleNamespace(
        usage=types.SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))],
    )


class Recorder:
    """Stand-in for the LLM client call; records kwargs of the last call."""

    def __init__(self):
        self.kwargs = {}

    def __call__(self, **kw):
        self.kwargs.clear()
        self.kwargs.update(kw)
        return fake_response()


def messages():
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "usr"},
    ]


@pytest.fixture(autouse=True)
def restore_settings():
    """The global settings object is mutated by tests; put it back afterwards."""
    saved_provider = settings.provider
    saved_base_url = settings.openai_base_url
    saved_custom_options = dict(settings.model.custom_options)
    saved_temperature = settings.model.temperature
    saved_top_p = settings.model.top_p
    saved_name = settings.model.name
    yield
    settings.provider = saved_provider
    settings.openai_base_url = saved_base_url
    settings.model.custom_options = saved_custom_options
    settings.model.temperature = saved_temperature
    settings.model.top_p = saved_top_p
    settings.model.name = saved_name


@pytest.fixture
def recorder():
    return Recorder()


# --- Scenario 1: provider=direct; recognized duplicates skipped silently,
#     unrecognized dropped + warned -------------------------------------------------

def test_direct_provider(recorder):
    settings.provider = "direct"
    settings.model.custom_options = {
        "num_ctx": 65536,        # unrecognized for direct -> must be dropped + warned
        "seed": 42,              # recognized standard -> extra_body
        "top_p": None,           # recognized AND already native (field=0.8) -> silently skipped
    }

    fake_client = mock.MagicMock()
    fake_client.chat.completions.create.side_effect = recorder

    stdout_buf = io.StringIO()
    with mock.patch.object(server, "OpenAI", return_value=fake_client):
        with contextlib.redirect_stdout(stdout_buf):
            content, usage = server.llm_complete(messages())

    assert content == "ok"
    assert usage == {"prompt_tokens": 10, "completion_tokens": 20}
    assert recorder.kwargs["model"] == settings.model.name
    assert recorder.kwargs["temperature"] == settings.model.temperature
    assert recorder.kwargs["max_tokens"] == settings.model.max_tokens
    assert recorder.kwargs["top_p"] == settings.model.top_p
    assert recorder.kwargs.get("extra_body") == {"seed": 42}, recorder.kwargs.get("extra_body")
    assert "num_ctx" not in (recorder.kwargs.get("extra_body") or {})

    printed = stdout_buf.getvalue()
    assert "top_p" not in printed, \
        f"duplicate native key must be skipped silently, got: {printed!r}"
    assert "num_ctx" in printed, "unrecognized key must be warned about"


# --- Scenario 2: provider=litellm; resolve_model prefix behavior + forwarding ------

def test_litellm_prefixed_model_forwarding(recorder):
    """Name already carries the openai/ prefix -> resolve_model passes it through."""
    settings.provider = "litellm"
    settings.openai_base_url = "http://localhost:11434/v1"
    settings.model.custom_options = {"num_ctx": 65536, "repeat_penalty": 1.05}
    settings.model.top_p = None

    with mock.patch.object(server.litellm, "completion", side_effect=recorder):
        server.llm_complete(messages(), temperature=0.3)

    assert recorder.kwargs["model"] == settings.model.name
    assert recorder.kwargs["temperature"] == 0.3
    assert recorder.kwargs["num_ctx"] == 65536
    assert recorder.kwargs["repeat_penalty"] == 1.05
    assert "top_p" not in recorder.kwargs, "top_p should be omitted when None"


def test_litellm_auto_prefixes_unprefixed_model(recorder):
    """Unprefixed name against an Ollama-style base URL -> auto-prefixed with openai/."""
    settings.provider = "litellm"
    settings.openai_base_url = "http://localhost:11434/v1"
    settings.model.name = "qwen3-test-model"

    with mock.patch.object(server.litellm, "completion", side_effect=recorder):
        server.llm_complete(messages())

    assert recorder.kwargs["model"] == "openai/qwen3-test-model"


def test_litellm_honors_top_p(recorder):
    settings.provider = "litellm"
    settings.model.top_p = 0.85

    with mock.patch.object(server.litellm, "completion", side_effect=recorder):
        server.llm_complete(messages())

    assert recorder.kwargs["top_p"] == 0.85