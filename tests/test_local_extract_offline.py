"""Offline verification of local_extract (no network, no real endpoint).

Mirrors test_local_summarize_offline.py conventions: patched server.OpenAI, settings-restore
fixture, usage log to tmp_path. Covers the Phase 3 sugar tool's contract: input validation
(exactly one of text=/file_paths=), fields requiredness and entry validation (whitespace,
non-string, control characters, padded rendering), output_format whitelist with json default and
string type check, default task type, field-list and format-directive rendering, file reads through
read_and_concatenate with fail-closed propagation before any completion attempt, banner stripping
and all-empty rejection, thinking-off default, timeout forwarding, and the output_path write
contract reused from local_complete (confirmation, refuse, no-file-on-failure, parent-dir creation).
Run from the repo root:

    uv run pytest tests/test_local_extract_offline.py
"""

import json
import types
from unittest import mock

import pytest

import config  # noqa: F401 (loads settings from config.yaml)
import server
from config import settings


def fake_response(content='{"name": "Kilo"}', prompt=10, completion=20):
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


def rendered_user_message(recorder):
    """User message content of the most recent completion request."""
    return recorder.kwargs["messages"][1]["content"]


# --- Input validation: exactly one of text=/file_paths= ------------------------------


def test_both_set_is_error(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(
            text="hello world", file_paths=["/tmp/a.txt"], fields=["name"]
        )
    assert "text=" in result and "file_paths=" in result, (
        f"both-set input must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0, "no completion may be attempted"


def test_neither_set_is_error(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract()
    assert "text=" in result and "file_paths=" in result, (
        f"neither-set input must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0


def test_empty_text_alone_is_neither_error(recorder, stubbed_direct):
    """An empty string is not content; alone it triggers the exactly-one-required error."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="", fields=["name"])
    assert "text=" in result and "file_paths=" in result, (
        f"empty text alone must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0


def test_empty_text_does_not_block_file_path(recorder, stubbed_direct, tmp_path):
    """Blank text with a real file proceeds via the file path: exactly one non-empty input."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    note = tmp_path / "note.txt"
    note.write_text("name: Kilo\nversion: 1", encoding="utf-8")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="", file_paths=[str(note)], fields=["name"])

    assert result == '{"name": "Kilo"}'
    assert recorder.calls == 1, f"file path must be used when text is blank, got: {result!r}"


def test_whitespace_only_text_alone_is_neither_error(recorder, stubbed_direct):
    """Whitespace-only text is not content; alone it fails the exactly-one-required check."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="   \n  ", fields=["name"])

    assert "text=" in result and "file_paths=" in result, (
        f"whitespace-only text must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0


# --- fields requiredness and entry validation ----------------------------------------


def test_fields_missing_is_error(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo")
    assert "fields" in result, f"error must name the fields parameter, got: {result!r}"
    assert recorder.calls == 0


def test_fields_empty_list_is_error(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=[])
    assert "fields" in result and "non-empty" in result.lower(), (
        f"empty fields list must be rejected naming the parameter, got: {result!r}"
    )
    assert recorder.calls == 0


@pytest.mark.parametrize("bad", ["", "   ", "\n"])
def test_fields_whitespace_entry_rejected(bad, recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["ok", bad])
    assert "fields" in result, (
        f"whitespace entry must be rejected naming the parameter, got: {result!r}"
    )
    assert repr(bad) in result, f"error must list the offending entry {bad!r}, got: {result!r}"
    assert recorder.calls == 0


@pytest.mark.parametrize("bad", [None, 42])
def test_fields_non_string_entry_rejected(bad, recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["ok", bad])
    assert "fields" in result and "string" in result.lower(), (
        f"non-string entry {bad!r} must be rejected, got: {result!r}"
    )
    assert repr(bad) in result, f"error must list the offending entry {bad!r}, got: {result!r}"
    assert recorder.calls == 0


@pytest.mark.parametrize("bad", ["na\tme", "na\nme", "na\rme"])
def test_fields_control_char_entry_rejected(bad, recorder, stubbed_direct):
    """Internal control characters would split one field into extra list lines in the request."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["ok", bad])
    assert "fields" in result and "control characters" in result, (
        f"entry with control char {bad!r} must be rejected naming the reason, got: {result!r}"
    )
    assert repr(bad) in result, f"error must list the offending entry {bad!r}, got: {result!r}"
    assert recorder.calls == 0


def test_fields_non_list_rejected(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields="name")
    assert "fields" in result, f"non-list fields= must be rejected, got: {result!r}"
    assert recorder.calls == 0


# --- output_format whitelist and default ------------------------------------------------


@pytest.mark.parametrize("format_", ["json", "yaml", "markdown_table"])
def test_valid_formats_render_their_own_directive(recorder, stubbed_direct, format_):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(
            text="name: Kilo\nversion: 1", fields=["name"], output_format=format_
        )

    assert result == '{"name": "Kilo"}'
    directive = rendered_user_message(recorder).splitlines()[-1]
    expected_directive = {
        "json": "Return the result as JSON.",
        "yaml": "Return the result as YAML.",
        "markdown_table": "Return the result as a markdown table.",
    }[format_]
    assert directive == expected_directive, (
        f"format {format_!r} must render its own directive, got: {directive!r}"
    )


def test_format_accepts_enum_member(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(
            text="name: Kilo\nversion: 1",
            fields=["name"],
            output_format=server.ExtractFormat.MARKDOWN_TABLE,
        )

    assert result == '{"name": "Kilo"}'
    directive = rendered_user_message(recorder).splitlines()[-1]
    assert directive == "Return the result as a markdown table.", (
        f"enum member input must render its own directive, got: {directive!r}"
    )


@pytest.mark.parametrize("bad", ["JSON", "xml", "", "csv"])
def test_unknown_format_lists_valid_formats(bad, recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["name"], output_format=bad)
    for valid in ("json", "yaml", "markdown_table"):
        assert valid in result, f"error must name valid format {valid!r}, got: {result!r}"
    assert recorder.calls == 0, "no completion may be attempted on an unknown format"


@pytest.mark.parametrize("bad", [123, True, ["json"]])
def test_non_string_format_rejected(bad, recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["name"], output_format=bad)
    assert "output_format" in result and "string" in result.lower(), (
        f"non-string format {bad!r} must be rejected naming the parameter, got: {result!r}"
    )
    assert recorder.calls == 0, "no completion may be attempted on a non-string format"


# --- Instruction rendering -------------------------------------------------------------


def test_default_format_is_json(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo\nversion: 1", fields=["name"])

    assert result == '{"name": "Kilo"}'
    instruction = (
        "Extract the following fields from the content below:\n- name\n\nReturn the result as JSON."
    )
    expected_user = settings.prompts["extract"].user_template.format(
        context="name: Kilo\nversion: 1", prompt=instruction
    )
    assert rendered_user_message(recorder) == expected_user


def test_default_format_is_json_directive(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_extract(text="name: Kilo", fields=["name"])

    assert "Return the result as JSON." in rendered_user_message(recorder), (
        f"default format must render a JSON directive, got: {rendered_user_message(recorder)!r}"
    )


def test_field_list_rendered_as_dash_lines(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_extract(text="name: Kilo\nemail: k@ex.org", fields=["name", "email"])

    user_lines = rendered_user_message(recorder).splitlines()
    assert "- name" in user_lines and "- email" in user_lines, (
        f"field list must render as '- <field>' lines, got: {user_lines!r}"
    )
    order_check = [line for line in user_lines if line in ("- name", "- email")]
    assert order_check == ["- name", "- email"], (
        f"field order must be preserved without dedup, got: {order_check!r}"
    )


def test_padded_field_entries_render_stripped(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_extract(text="name: Kilo\nemail: k@ex.org", fields=[" name ", "email"])

    user_lines = rendered_user_message(recorder).splitlines()
    assert "- name" in user_lines, (
        f"leading/trailing whitespace must be stripped for rendering, got: {user_lines!r}"
    )
    assert "-  name" not in user_lines, "padded entry must not render with stray spaces"


def test_task_type_is_extract_and_system_message_matches(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_extract(text="name: Kilo", fields=["name"])

    template = settings.prompts["extract"]
    messages = recorder.kwargs["messages"]
    assert messages[0]["content"] == template.system_message, (
        f"extract task_type must render its own system message, got: {messages[0]!r}"
    )


# --- File reads through read_and_concatenate ----------------------------------------


def test_file_selection_carries_banner_attribution(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    file_a.write_text("name: Kilo", encoding="utf-8")
    file_b.write_text("version: 1", encoding="utf-8")

    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(file_paths=[str(file_a), str(file_b)], fields=["name"])

    assert result == '{"name": "Kilo"}'
    user_message = rendered_user_message(recorder)
    assert f"=== {file_a} ===" in user_message, (
        f"banner attribution for first file missing, got: {user_message!r}"
    )
    assert f"=== {file_b} ===" in user_message, (
        f"banner attribution for second file missing, got: {user_message!r}"
    )
    assert "name: Kilo" in user_message and "version: 1" in user_message


def test_missing_file_propagates_without_completion(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(file_paths=["/nonexistent/path.txt"], fields=["name"])

    assert "not found" in result, f"error must name the failure reason, got: {result!r}"
    assert recorder.calls == 0, "no completion may be attempted after a failed read"


def test_directory_path_rejected_as_not_regular_file(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(file_paths=[str(tmp_path)], fields=["name"])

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
        result = server.local_extract(file_paths=[str(binary)], fields=["name"])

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
            result = server.local_extract(file_paths=[str(big)], fields=["name"])
    finally:
        settings.model.max_context_tokens = saved_budget

    assert "exceeds context budget" in result, (
        f"over-budget selection must be rejected with budget details, got: {result!r}"
    )
    assert recorder.calls == 0


def test_all_empty_files_rejected(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    blank = tmp_path / "blank.txt"
    blank.write_text("\n\n   \n", encoding="utf-8")

    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(
            file_paths=[str(tmp_path / "empty.txt"), str(blank)], fields=["name"]
        )

    assert "no text to extract" in result.lower(), (
        f"all-empty selection must be an actionable error, got: {result!r}"
    )
    assert recorder.calls == 0


# --- thinking default ------------------------------------------------------------------


def test_thinking_off_by_default(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["name"])

    assert result == '{"name": "Kilo"}'
    extra_body = recorder.kwargs.get("extra_body") or {}
    assert extra_body.get("chat_template_kwargs") == {"enable_thinking": False}, (
        f"thinking=False default must be forwarded, got: {extra_body!r}"
    )


def test_explicit_thinking_true_forwarded(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_extract(text="name: Kilo", fields=["name"], thinking=True)

    extra_body = recorder.kwargs.get("extra_body") or {}
    assert extra_body.get("chat_template_kwargs") == {"enable_thinking": True}, (
        f"thinking=True must be forwarded, got: {extra_body!r}"
    )


# --- Timeout forwarding (delegation parity with local_complete) ------------------------


def test_timeout_seconds_forwarded(stubbed_direct):
    """Per-request deadline reaches the OpenAI client constructor on the direct path."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="{}")
    with mock.patch.object(server, "OpenAI", return_value=client) as openai_factory:
        server.local_extract(text="name: Kilo", fields=["name"], timeout_seconds=10.5)
    assert openai_factory.call_args.kwargs["timeout"] == 10.5


# --- output_path contract --------------------------------------------------------------


def test_output_path_writes_and_confirms(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "extract.json"
    content = '{"name": "Kilo"}'
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content=content)
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["name"], output_path=str(output))

    assert f"Wrote {len(content)} characters to '{output}'" in result, (
        f"confirmation contract expected, got: {result!r}"
    )
    assert '{"name"' not in result, (
        "confirmation must never carry raw completion content into context"
    )
    assert output.read_text(encoding="utf-8") == '{"name": "Kilo"}'

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert len(entries) == 1, f"exactly one usage entry expected, got: {entries}"
    assert entries[0]["tool"] == "local_complete"
    assert entries[0]["task_type"] == "extract"
    assert entries[0]["status"] == "success"


def test_output_path_creates_parent_directories(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "nested" / "deeper" / "extract.json"
    content = '{"name": "Kilo"}'
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content=content)
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["name"], output_path=str(output))

    assert f"Wrote {len(content)} characters to '{output}'" in result, (
        f"confirmation contract expected for nested target, got: {result!r}"
    )
    assert output.parent.is_dir(), "missing parent directories must be auto-created"
    assert output.read_text(encoding="utf-8") == content


def test_output_path_existing_target_refused(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "extract.json"
    output.write_text("existing", encoding="utf-8")
    client.chat.completions.create.side_effect = lambda **kw: fake_response(
        content='{"name": "Kilo"}'
    )
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["name"], output_path=str(output))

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
    output = tmp_path / "extract.json"
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["name"], output_path=str(output))

    assert not result.startswith("Wrote"), (
        f"empty completion must fail before any file is considered, got: {result!r}"
    )
    assert not output.exists(), "no file may be created for a failed completion"


# --- Usage-log shape ------------------------------------------------------------------


def test_usage_entry_shape_for_delegated_call(stubbed_direct):
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(
        content='{"name": "Kilo"}', prompt=100, completion=50
    )
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_extract(text="name: Kilo", fields=["name"])

    assert result == '{"name": "Kilo"}'
    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert len(entries) == 1, f"exactly one usage entry expected, got: {entries}"
    entry = entries[0]
    assert entry["tool"] == "local_complete"
    assert entry["task_type"] == "extract"
    assert entry["status"] == "success"
    assert entry["prompt_tokens"] == 100 and entry["completion_tokens"] == 50


def test_validation_errors_not_logged(stubbed_direct):
    """Pre-delegation validation failures mirror local_summarize: no usage-log entry."""
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="{}")
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_extract(text="x", file_paths=["/tmp/a.txt"], fields=["a"])  # both set
        server.local_extract()  # neither
        server.local_extract(text="x")  # missing fields
        server.local_extract(text="x", fields=[])  # empty fields
        server.local_extract(text="x", fields=["  "])  # whitespace entry
        server.local_extract(text="x", fields=["na\tme"])  # control-char entry
        server.local_extract(text="x", fields=["a"], output_format="xml")  # unknown format
        server.local_extract(text="x", fields=["a"], output_format=123)  # non-string format

    assert not log_file.exists(), f"validation failures must write no usage entry, got: {log_file}"


def test_file_read_errors_not_logged(stubbed_direct):
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="{}")
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_extract(file_paths=["/nonexistent/path.txt"], fields=["name"])  # failed read

    assert not log_file.exists(), f"failed file reads must write no usage entry, got: {log_file}"
