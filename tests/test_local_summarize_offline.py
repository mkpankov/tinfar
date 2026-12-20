"""Offline verification of local_summarize (no network, no real endpoint).

Mirrors test_llm_complete_offline.py conventions: patched server.OpenAI, settings-restore
fixture, usage log to tmp_path. Covers the Phase 3 sugar tool's contract: input validation
(exactly one of text=/file_paths=, style whitelist, positive max_length), default task
type, word-budget guidance rendering, file reads through read_and_concatenate with
fail-closed propagation before any completion attempt, thinking-off default, and the
output_path write contract reused from local_complete. Run from the repo root:

    uv run pytest tests/test_local_summarize_offline.py
"""

import json
import types
from unittest import mock

import pytest

import config  # noqa: F401 (loads settings from config.yaml)
import server
from config import settings


def fake_response(content="summary text", prompt=10, completion=20):
    return types.SimpleNamespace(
        usage=types.SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion),
        choices=[
            types.SimpleNamespace(
                message=types.SimpleNamespace(content=content, reasoning_content=None)
            )
        ],
    )


class Recorder:
    """Stand-in for the LLM client call; records kwargs and a call count."""

    def __init__(self):
        self.kwargs = {}
        self.calls = 0

    def __call__(self, **kw):
        self.kwargs.clear()
        self.kwargs.update(kw)
        self.calls += 1
        return fake_response()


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


@pytest.fixture
def stubbed_direct(tmp_path):
    """provider=direct, empty custom_options, isolated usage log.

    Returns (log_file, client) where client.chat.completions.create is a MagicMock;
    tests either wire it to a Recorder or override its side_effect."""
    settings.provider = "direct"
    settings.model.custom_options = {}
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    client = mock.MagicMock()
    return log_file, client


# --- Input validation: exactly one of text=/file_paths= ------------------------------


def test_both_set_is_error(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="hello world", file_paths=["/tmp/a.txt"])
    assert "text=" in result and "file_paths=" in result, (
        f"both-set input must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0, "no completion may be attempted"


def test_neither_set_is_error(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize()
    assert "text=" in result and "file_paths=" in result, (
        f"neither-set input must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0


def test_empty_text_alone_is_neither_error(recorder, stubbed_direct):
    """An empty string is not content; alone it triggers the exactly-one-required error."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="")
    assert "text=" in result and "file_paths=" in result, (
        f"empty text alone must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0


def test_empty_text_does_not_block_file_path(recorder, stubbed_direct, tmp_path):
    """Blank text with a real file proceeds via the file path: exactly one non-empty input."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    note = tmp_path / "note.txt"
    note.write_text("real content", encoding="utf-8")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="", file_paths=[str(note)])

    assert result == "summary text"
    assert recorder.calls == 1, f"file path must be used when text is blank, got: {result!r}"


# --- Style selection ------------------------------------------------------------------


@pytest.mark.parametrize("style", ["brief", "detailed", "bullet_points", "executive"])
def test_valid_styles_render_their_own_template(recorder, stubbed_direct, style):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text", style=style)

    assert result == "summary text"
    template = settings.prompts[f"summarize_{style}"]
    messages = recorder.kwargs["messages"]
    assert messages[0]["content"] == template.system_message, (
        f"style {style!r} must render its own system message, got: {messages[0]!r}"
    )
    expected_user = template.user_template.format(
        context="some text", prompt="Summarize the following content."
    )
    assert messages[1]["content"] == expected_user, (
        f"style {style!r} must render its own user template, got: {messages[1]!r}"
    )


@pytest.mark.parametrize("style", ["Brief", "summary", "", "unknown_style"])
def test_unknown_style_lists_valid_styles(style, recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text", style=style)

    for valid in ("brief", "detailed", "bullet_points", "executive"):
        assert valid in result, f"error must name valid style {valid!r}, got: {result!r}"
    assert recorder.calls == 0, "no completion may be attempted"


def test_default_style_is_detailed(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text")

    assert result == "summary text"
    expected_user = settings.prompts["summarize_detailed"].user_template.format(
        context="some text", prompt="Summarize the following content."
    )
    assert recorder.kwargs["messages"][1]["content"] == expected_user


# --- max_length ------------------------------------------------------------------------


def test_max_length_renders_word_budget_guidance(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text", max_length=120)

    assert result == "summary text"
    user_message = recorder.kwargs["messages"][1]["content"]
    assert "in at most 120 words or fewer" in user_message, (
        f"word-budget guidance missing from rendered user message, got: {user_message!r}"
    )


@pytest.mark.parametrize("bad", [0, -5])
def test_max_length_non_positive_is_error(bad):
    result = server.local_summarize(text="some text", max_length=bad)
    assert str(bad) in result, f"error must name the value {bad}, got: {result!r}"


@pytest.mark.parametrize("bad", ["120", True])
def test_max_length_non_integer_is_error(bad):
    result = server.local_summarize(text="some text", max_length=bad)
    assert "max_length" in result and "integer" in result.lower(), (
        f"non-integer max_length {bad!r} must be rejected, got: {result!r}"
    )


# --- File reads through read_and_concatenate ----------------------------------------


def test_file_selection_carries_banner_attribution(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    file_a.write_text("alpha content", encoding="utf-8")
    file_b.write_text("beta content", encoding="utf-8")

    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(file_paths=[str(file_a), str(file_b)])

    assert result == "summary text"
    user_message = recorder.kwargs["messages"][1]["content"]
    assert f"=== {file_a} ===" in user_message, (
        f"banner attribution for first file missing, got: {user_message!r}"
    )
    assert f"=== {file_b} ===" in user_message, (
        f"banner attribution for second file missing, got: {user_message!r}"
    )
    assert "alpha content" in user_message and "beta content" in user_message


def test_missing_file_propagates_without_completion(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(file_paths=["/nonexistent/path.txt"])

    assert "not found" in result, f"error must name the failure reason, got: {result!r}"
    assert recorder.calls == 0, "no completion may be attempted after a failed read"


def test_directory_path_rejected_as_not_regular_file(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(file_paths=[str(tmp_path)])

    assert "not a regular file" in result, (
        f"directory selection must be rejected fail-closed, got: {result!r}"
    )
    assert recorder.calls == 0


def test_binary_file_propagates_without_completion(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    binary = tmp_path / "data.bin"
    binary.write_bytes(b"\x00\xff\xfe\xfd")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(file_paths=[str(binary)])

    assert "non-UTF-8" in result or "binary" in result.lower(), (
        f"binary content must fail closed with an actionable reason, got: {result!r}"
    )
    assert recorder.calls == 0


def test_oversized_selection_rejected_before_completion(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    saved_budget = settings.model.max_context_tokens
    settings.model.max_context_tokens = 10
    try:
        client.chat.completions.create.side_effect = recorder
        big = tmp_path / "big.txt"
        big.write_text("x" * 100, encoding="utf-8")
        with mock.patch.object(server, "OpenAI", return_value=client):
            result = server.local_summarize(file_paths=[str(big)])
    finally:
        settings.model.max_context_tokens = saved_budget

    assert "exceeds context budget" in result, (
        f"over-budget selection must be rejected with budget details, got: {result!r}"
    )
    assert recorder.calls == 0


# --- Empty-input policy ---------------------------------------------------------------


def test_whitespace_only_text_alone_is_neither_error(recorder, stubbed_direct):
    """Whitespace-only text is not content; alone it fails the exactly-one-required check."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="   \n  ")

    assert "text=" in result and "file_paths=" in result, (
        f"whitespace-only text must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0


def test_all_empty_files_rejected(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    blank = tmp_path / "blank.txt"
    blank.write_text("\n\n   \n", encoding="utf-8")

    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(file_paths=[str(tmp_path / "empty.txt"), str(blank)])

    assert "no text to summarize" in result.lower(), (
        f"all-empty selection must be an actionable error, got: {result!r}"
    )
    assert recorder.calls == 0


# --- thinking default ------------------------------------------------------------------


def test_thinking_off_by_default(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text")

    assert result == "summary text"
    extra_body = recorder.kwargs.get("extra_body") or {}
    assert extra_body.get("chat_template_kwargs") == {"enable_thinking": False}, (
        f"thinking=False default must be forwarded, got: {extra_body!r}"
    )


def test_explicit_thinking_true_forwarded(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_summarize(text="some text", thinking=True)

    extra_body = recorder.kwargs.get("extra_body") or {}
    assert extra_body.get("chat_template_kwargs") == {"enable_thinking": True}, (
        f"thinking=True must be forwarded, got: {extra_body!r}"
    )


# --- output_path contract --------------------------------------------------------------


def test_output_path_writes_and_confirms(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "summary.md"
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="final summary")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text", output_path=str(output))

    assert f"Wrote 13 characters to '{output}'" in result, (
        f"confirmation contract expected, got: {result!r}"
    )
    assert "final summary" not in result, (
        "confirmation must never carry raw completion content into context"
    )
    assert output.read_text(encoding="utf-8") == "final summary"

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert len(entries) == 1, f"exactly one usage entry expected, got: {entries}"
    assert entries[0]["tool"] == "local_complete"
    assert entries[0]["task_type"] == "summarize_detailed"
    assert entries[0]["status"] == "success"


def test_output_path_existing_target_refused(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "summary.md"
    output.write_text("existing", encoding="utf-8")
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="fresh")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text", output_path=str(output))

    assert result.startswith(f"Error writing output to '{output}'"), (
        f"actionable write error expected, got: {result!r}"
    )
    assert "already exists" in result
    assert output.read_text(encoding="utf-8") == "existing", (
        "existing target must be untouched after rejection"
    )

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert any(entry["status"] == "error" for entry in entries), (
        f"failed write must be logged as an error, got: {entries}"
    )


def test_output_path_empty_completion_creates_no_file(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "summary.md"
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text", output_path=str(output))

    assert not result.startswith("Wrote"), (
        f"empty completion must fail before any file is considered, got: {result!r}"
    )
    assert not output.exists(), "no file may be created for a failed completion"


# --- Usage-log shape ------------------------------------------------------------------


def test_usage_entry_shape_for_delegated_call(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(
        content="summary", prompt=100, completion=50
    )
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_summarize(text="some text", style="bullet_points")

    assert result == "summary"
    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert len(entries) == 1, f"exactly one usage entry expected, got: {entries}"
    entry = entries[0]
    assert entry["tool"] == "local_complete"
    assert entry["task_type"] == "summarize_bullet_points"
    assert entry["status"] == "success"
    assert entry["prompt_tokens"] == 100 and entry["completion_tokens"] == 50


def test_validation_errors_not_logged(stubbed_direct):
    """Pre-delegation validation failures mirror local_status: no usage-log entry."""
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="summary")
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_summarize(text="some text", file_paths=["/tmp/a.txt"])  # both set
        server.local_summarize()  # neither
        server.local_summarize(text="some text", style="bogus")  # unknown style
        server.local_summarize(text="some text", max_length=0)  # non-positive max_length

    assert not log_file.exists(), f"validation failures must write no usage entry, got: {log_file}"


def test_file_read_errors_not_logged(stubbed_direct):
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="summary")
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_summarize(file_paths=["/nonexistent/path.txt"])  # failed read

    assert not log_file.exists(), f"failed file reads must write no usage entry, got: {log_file}"


# --- Timeout forwarding (delegation parity with local_complete) ------------------------


def test_timeout_seconds_forwarded(stubbed_direct):
    """Per-request deadline reaches the OpenAI client constructor on the direct path."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="ok")
    with mock.patch.object(server, "OpenAI", return_value=client) as openai_factory:
        server.local_summarize(text="some text", timeout_seconds=10.5)
    assert openai_factory.call_args.kwargs["timeout"] == 10.5
