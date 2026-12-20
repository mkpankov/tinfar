"""Offline verification of llm_complete routing (no network, no real endpoint).

Patches server.OpenAI / server.litellm.completion and asserts the new code
path forwards the right parameters per provider, plus defensive tag stripping,
per-request thinking control, and local_complete tool behavior. Run from the
repo root:

    uv run pytest tests/test_llm_complete_offline.py
"""

import contextlib
import io
import json
import types
from unittest import mock

import pytest

import config  # noqa: F401 (loads settings from config.yaml)
import server
from config import settings


def fake_response(content="ok", prompt=10, completion=20, reasoning_content=None):
    return types.SimpleNamespace(
        usage=types.SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
        choices=[
            types.SimpleNamespace(
                message=types.SimpleNamespace(content=content, reasoning_content=reasoning_content)
            )
        ],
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
    saved_usage_log_path = settings.usage_log_path
    saved_custom_options = dict(settings.model.custom_options)
    saved_temperature = settings.model.temperature
    saved_top_p = settings.model.top_p
    saved_name = settings.model.name
    yield
    settings.provider = saved_provider
    settings.openai_base_url = saved_base_url
    settings.usage_log_path = saved_usage_log_path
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
        "num_ctx": 65536,  # unrecognized for direct -> must be dropped + warned
        "seed": 42,  # recognized standard -> extra_body
        "top_p": None,  # recognized AND already native (field=0.8) -> silently skipped
    }

    fake_client = mock.MagicMock()
    fake_client.chat.completions.create.side_effect = recorder

    stdout_buf = io.StringIO()
    with (
        mock.patch.object(server, "OpenAI", return_value=fake_client),
        contextlib.redirect_stdout(stdout_buf),
    ):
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
    assert "top_p" not in printed, (
        f"duplicate native key must be skipped silently, got: {printed!r}"
    )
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


# --- Scenario 3: defensive tag stripping (narrow, family-anchored) --------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("< think>secret reasoning< /think>PONG", "PONG"),
        ("< think>secret reasoning< /think>", ""),
        ("before <thinking >step by step< /thinking > after", "before  after"),
    ],
)
def test_strip_reasoning_tags_balanced(raw, expected):
    assert server.strip_reasoning_tags(raw) == expected


@pytest.mark.parametrize(
    "text",
    [
        "std::vector<int> results = {};",
        "<div>\n  <h1>Hello</h1>\n  <p>This is a paragraph.</p>\n</div>",
        "print(a if b < c else d);",
    ],
)
def test_strip_reasoning_tags_keeps_legitimate_content(text):
    assert server.strip_reasoning_tags(text) == text


@pytest.mark.parametrize("orphan", ["< think>", "< /think>", "<thinking>", "</ thinking>"])
def test_strip_reasoning_tags_orphan_delimiters_raise(orphan):
    with pytest.raises(server.ReasoningTagResidueError) as excinfo:
        server.strip_reasoning_tags(f"{orphan} trailing text")
    assert orphan in str(excinfo.value), "error must name the residue fragment"


def test_llm_complete_strips_tags_central():
    settings.provider = "direct"
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(
        content="< think>secret reasoning< /think>PONG"
    )
    with mock.patch.object(server, "OpenAI", return_value=client):
        content, usage = server.llm_complete(messages())
    assert content == "PONG"
    assert usage["prompt_tokens"] == 10


def test_llm_complete_residue_raises():
    settings.provider = "direct"
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(
        content="< think>only an opening tag"
    )
    with (
        mock.patch.object(server, "OpenAI", return_value=client),
        pytest.raises(server.ReasoningTagResidueError),
    ):
        server.llm_complete(messages())


def test_local_complete_never_surfaces_reasoning_content(tmp_path):
    settings.provider = "direct"
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(
        content="PONG", reasoning_content="hidden chain of thought"
    )
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("Reply with exactly one line: PONG")
    assert result == "PONG"
    assert "chain of thought" not in result


# --- Scenario 4: per-request thinking control + local_complete tool behavior ----


def test_direct_forwards_thinking_true(recorder):
    settings.provider = "direct"
    settings.model.custom_options = {}
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.llm_complete(messages(), thinking=True)
    assert recorder.kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}


def test_direct_sends_no_thinking_kwargs_by_default(recorder):
    settings.provider = "direct"
    settings.model.custom_options = {}
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.llm_complete(messages())
    assert "chat_template_kwargs" not in (recorder.kwargs.get("extra_body") or {})


def test_litellm_thinking_warns_and_is_ignored(recorder):
    settings.provider = "litellm"
    stdout_buf = io.StringIO()
    with (
        mock.patch.object(server.litellm, "completion", side_effect=recorder),
        contextlib.redirect_stdout(stdout_buf),
    ):
        server.llm_complete(messages(), thinking=True)
    printed = stdout_buf.getvalue()
    assert "litellm" in printed and "thinking" in printed
    assert "chat_template_kwargs" not in recorder.kwargs


def test_local_complete_tool_uses_new_name_and_logs_usage(tmp_path):
    settings.provider = "direct"
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="PONG")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("Reply with exactly one line: PONG")
    assert result == "PONG"
    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert any(
        entry["tool"] == "local_complete" and entry["status"] == "success" for entry in entries
    )


def test_local_complete_defaults_to_thinking_off(recorder, tmp_path):
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_complete("test")
    assert recorder.kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_local_complete_empty_content_is_error_not_success(tmp_path):
    settings.provider = "direct"
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("Prove Euclid's lemma in one page")
    assert result != ""
    assert result.startswith("Error querying local LLM")
    assert "returned no content" in result


def test_local_complete_output_path_returns_confirmation(tmp_path):
    settings.provider = "direct"
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    output = tmp_path / "out.txt"
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(
        content="raw answer text to write out"
    )
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("Summarize this", output_path=str(output))

    assert f"Wrote {len('raw answer text to write out')} characters to '{output}'" in result
    assert "raw answer text to write out" not in result, (
        "confirmation must never carry raw completion content into context"
    )
    assert output.read_text(encoding="utf-8") == "raw answer text to write out"

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert len(entries) == 1, f"exactly one usage entry expected, got: {entries}"
    assert entries[0]["tool"] == "local_complete"
    assert entries[0]["status"] == "success"


def test_local_complete_output_path_existing_target_is_error(tmp_path):
    settings.provider = "direct"
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    output = tmp_path / "out.txt"
    output.write_text("existing payload", encoding="utf-8")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="fresh text")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("Summarize this", output_path=str(output))

    assert result.startswith(f"Error writing output to '{output}'"), (
        f"actionable error expected, got: {result!r}"
    )
    assert "already exists" in result
    assert output.read_text(encoding="utf-8") == "existing payload", (
        "existing target must be untouched after rejection"
    )

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert any(
        entry["tool"] == "local_complete" and entry["status"] == "error" for entry in entries
    ), f"failed write must be logged as an error, got: {entries}"


def test_local_complete_empty_content_with_output_path_creates_no_file(tmp_path):
    settings.provider = "direct"
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    output = tmp_path / "out.txt"
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("Summarize this", output_path=str(output))

    assert result != "" and result.startswith("Error querying local LLM"), (
        f"empty completion must fail before any file is considered, got: {result!r}"
    )
    assert not output.exists(), "no file may be created for a failed completion"


# --- query_local_llm_with_context: per-request thinking default ------------------


def test_query_local_llm_with_context_defaults_to_thinking_off(recorder, tmp_path):
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.query_local_llm_with_context("Review this snippet.", "some context code")
    assert result == "ok"
    assert recorder.kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": False}


def test_query_local_llm_with_context_forwards_explicit_thinking_true(recorder, tmp_path):
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.query_local_llm_with_context(
            "Review this snippet.", "some context code", thinking=True
        )
    assert result == "ok"
    assert recorder.kwargs["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True}


# --- Scenario 5: consolidated templating on local_complete + alias parity ----------


@pytest.mark.parametrize("task_type", ["code_review", "documentation", "refactor"])
def test_local_complete_templated_call_matches_query_rendering(recorder, task_type, tmp_path):
    """Templated local_complete issues byte-identical requests to the alias."""
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder

    with mock.patch.object(server, "OpenAI", return_value=client):
        server.query_local_llm_with_context(
            "Review this snippet.", "some context code", task_type=task_type
        )
    query_request = dict(recorder.kwargs)

    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete(
            "Review this snippet.", context="some context code", task_type=task_type
        )

    assert result == "ok"
    assert dict(recorder.kwargs) == query_request


def test_local_complete_templated_renders_user_template(recorder, tmp_path):
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete(
            "Review this snippet.", context="some context code", task_type="code_review"
        )

    assert result == "ok"
    expected_user = settings.prompts["code_review"].user_template.format(
        context="some context code", prompt="Review this snippet."
    )
    assert recorder.kwargs["messages"][1]["content"] == expected_user
    # pin the rendered shape literally, independent of any helper kwarg mapping
    assert recorder.kwargs["messages"][1]["content"] == (
        "Context:\nsome context code\n\nTask:\nReview this snippet."
    )


def test_local_complete_templated_explicit_system_message_wins(recorder, tmp_path):
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_complete(
            "Review this snippet.",
            context="some context code",
            task_type="code_review",
            system_message="custom sys prompt",
        )
    assert recorder.kwargs["messages"][0]["content"] == "custom sys prompt"


def test_local_complete_unknown_task_type_falls_back_silently(recorder, tmp_path):
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete(
            "Review this snippet.", context="ctx code", task_type="nonexistent_task"
        )

    assert result == "ok", f"unknown task_type must not error, got: {result!r}"
    # general template resolves; its user template ({prompt}) silently drops context
    assert recorder.kwargs["messages"] == [
        {"role": "system", "content": settings.prompts["general"].system_message},
        {"role": "user", "content": "Review this snippet."},
    ]


def test_local_complete_context_only_call_resolves_general_template(recorder, tmp_path):
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("Review this snippet.", context="ctx code")

    assert result == "ok"
    assert recorder.kwargs["messages"] == [
        {"role": "system", "content": settings.prompts["general"].system_message},
        {"role": "user", "content": "Review this snippet."},
    ]


def test_local_complete_raw_call_keeps_messages_unchanged(recorder, tmp_path):
    """Prompt-only call (no context/task_type) matches the pre-consolidation request."""
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.usage_log_path = str(tmp_path / "mcp_usage.jsonl")
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_complete("Review this snippet.")

    assert recorder.kwargs["messages"] == [
        {"role": "system", "content": settings.prompts["general"].system_message},
        {"role": "user", "content": "Review this snippet."},
    ]


def test_query_alias_still_logs_under_own_tool_name(tmp_path):
    settings.provider = "direct"
    settings.model.custom_options = {}
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="ok")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.query_local_llm_with_context(
            "Review this snippet.", "some context code", task_type="code_review"
        )

    assert result == "ok"
    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert any(
        entry["tool"] == "query_local_llm_with_context" and entry["status"] == "success"
        for entry in entries
    ), f"alias must keep its own usage-log tool name, got: {entries}"
