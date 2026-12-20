"""Offline verification of per-request completion timeouts (no network, no real endpoint).

Patches server.OpenAI / server.litellm.completion and asserts that every completion call
is bounded by a resolved deadline: config default when unset, explicit per-request value
when passed, and fail-closed rejection of invalid values before any backend I/O. Run from
the repo root:

    uv run pytest tests/test_timeout_offline.py
"""

import json
import math
import types
from unittest import mock

import httpx
import openai
import pytest

import config  # noqa: F401 (loads settings from config.yaml)
import server
from config import Settings, settings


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


def timeout_error():
    """Build an openai.APITimeoutError with the request object this SDK version requires."""
    return openai.APITimeoutError(
        request=httpx.Request("POST", "http://localhost/v1/chat/completions")
    )


@pytest.fixture(autouse=True)
def restore_settings():
    """The global settings object is mutated by tests; put it back afterwards."""
    saved_provider = settings.provider
    saved_base_url = settings.openai_base_url
    saved_usage_log_path = settings.usage_log_path
    saved_request_timeout = settings.request_timeout_seconds
    saved_custom_options = dict(settings.model.custom_options)
    yield
    settings.provider = saved_provider
    settings.openai_base_url = saved_base_url
    settings.usage_log_path = saved_usage_log_path
    settings.request_timeout_seconds = saved_request_timeout
    settings.model.custom_options = saved_custom_options


@pytest.fixture
def recorder():
    return Recorder()


# --- Scenario 1: the config default bounds every call when no per-request timeout is given


def test_pydantic_default_is_applied_when_unset():
    """Unset request_timeout_seconds falls back to the finite Pydantic default."""
    assert Settings().request_timeout_seconds == 55.0


@pytest.mark.parametrize("provider", ["direct", "litellm"])
def test_config_default_used_per_request(provider, recorder):
    settings.request_timeout_seconds = 42.0
    settings.provider = provider

    if provider == "direct":
        client = mock.MagicMock()
        client.chat.completions.create.side_effect = recorder
        openai_factory = mock.MagicMock(return_value=client)
        with mock.patch.object(server, "OpenAI", openai_factory):
            server.llm_complete(messages())
        assert openai_factory.call_args.kwargs["timeout"] == 42.0
    else:
        settings.provider = provider
        with mock.patch.object(server.litellm, "completion", side_effect=recorder):
            server.llm_complete(messages())
        assert recorder.kwargs["timeout"] == 42.0


# --- Scenario 2: config.local.yaml-style override is honored by the loader


def test_local_config_override_honored(tmp_path):
    """A runtime override file sets request_timeout_seconds like any other knob."""
    local_path = tmp_path / "config.local.yaml"
    local_path.write_text("request_timeout_seconds: 17.5\n", encoding="utf-8")

    loaded = Settings(
        config_path=str(tmp_path / "missing-config.yaml"), local_config_path=str(local_path)
    )
    loaded.load_yaml_configs()
    assert loaded.request_timeout_seconds == 17.5


# --- Scenario 3: explicit per-request value overrides the config default (both providers)


def test_direct_explicit_timeout_overrides_default():
    settings.provider = "direct"
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response()
    openai_factory = mock.MagicMock(return_value=client)
    with mock.patch.object(server, "OpenAI", openai_factory):
        server.llm_complete(messages(), timeout_seconds=12.0)
    assert openai_factory.call_args.kwargs["timeout"] == 12.0
    assert openai_factory.call_args.kwargs["max_retries"] == 0, (
        "SDK retries must be off: they would amplify a timeout ~3x before erroring"
    )


def test_litellm_explicit_timeout_overrides_default(recorder):
    settings.provider = "litellm"
    with mock.patch.object(server.litellm, "completion", side_effect=recorder):
        server.llm_complete(messages(), timeout_seconds=12.0)
    assert recorder.kwargs["timeout"] == 12.0
    assert recorder.kwargs["max_retries"] == 0, (
        "litellm path must disable retries too: default 2 would stall ~3x the cap"
    )


# --- Scenario 4: invalid values fail closed before any backend I/O


@pytest.mark.parametrize("provider", ["direct", "litellm"])
@pytest.mark.parametrize("bad_timeout", [-5.0, 0.0, math.nan])
def test_invalid_per_request_timeout_rejected(provider, bad_timeout):
    settings.provider = provider
    if provider == "direct":
        openai_factory = mock.MagicMock()
        with (
            mock.patch.object(server, "OpenAI", openai_factory),
            pytest.raises(ValueError) as excinfo,
        ):
            server.llm_complete(messages(), timeout_seconds=bad_timeout)
        assert openai_factory.call_count == 0, "no client may be constructed for invalid timeouts"
    else:
        completion_mock = mock.MagicMock()
        with (
            mock.patch.object(server.litellm, "completion", completion_mock),
            pytest.raises(ValueError) as excinfo,
        ):
            server.llm_complete(messages(), timeout_seconds=bad_timeout)
        assert completion_mock.call_count == 0, (
            "no completion call may be made for invalid timeouts"
        )

    assert "timeout_seconds" in str(excinfo.value), "error must name the offending parameter"


def test_invalid_config_default_rejected():
    """A non-positive server-wide default is also rejected before any I/O."""
    settings.provider = "direct"
    settings.request_timeout_seconds = 0.0
    openai_factory = mock.MagicMock()
    with (
        mock.patch.object(server, "OpenAI", openai_factory),
        pytest.raises(ValueError) as excinfo,
    ):
        server.llm_complete(messages())
    assert openai_factory.call_count == 0
    assert "request_timeout_seconds" in str(excinfo.value), "error must point at the config knob"


# --- Scenario 5: custom_options timeout cannot clobber the resolved value (litellm path)


def test_litellm_custom_option_deadline_knobs_cannot_clobber(recorder):
    settings.provider = "litellm"
    settings.model.custom_options = {"timeout": 3.0, "max_retries": 7}

    with mock.patch.object(server.litellm, "completion", side_effect=recorder):
        server.llm_complete(messages())

    assert recorder.kwargs["timeout"] == settings.request_timeout_seconds, (
        "resolved deadline must win over custom_options 'timeout'"
    )
    assert recorder.kwargs["max_retries"] == 0, (
        "resolved retries must win over custom_options 'max_retries'"
    )


# --- Scenario 6: APITimeoutError surfaces as an actionable tool error and is logged


def test_local_complete_timeout_surfaces_as_error(tmp_path):
    settings.provider = "direct"
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)

    client = mock.MagicMock()
    client.chat.completions.create.side_effect = timeout_error()
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("summarize this", timeout_seconds=0.5)

    assert result.startswith("Error querying local LLM"), (
        f"actionable error expected, got: {result!r}"
    )
    assert "timed out" in result.lower()

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert any(
        entry["tool"] == "local_complete" and entry["status"] == "error" and entry["error"]
        for entry in entries
    ), f"timeout failure must be logged as an error, got: {entries}"


def test_query_local_llm_with_context_timeout_surfaces_as_error(tmp_path):
    settings.provider = "litellm"
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)

    completion_mock = mock.MagicMock(side_effect=timeout_error())
    with mock.patch.object(server.litellm, "completion", completion_mock):
        result = server.query_local_llm_with_context(
            "review this", "context text", timeout_seconds=0.5
        )

    assert result.startswith("Error querying local LLM with context"), (
        f"actionable error expected, got: {result!r}"
    )

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert any(
        entry["tool"] == "query_local_llm_with_context" and entry["status"] == "error"
        for entry in entries
    ), f"timeout failure must be logged as an error, got: {entries}"
