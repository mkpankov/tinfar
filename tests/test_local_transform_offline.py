"""Offline verification of local_transform (no network, no real endpoint).

Mirrors test_local_extract_offline.py conventions: patched server.OpenAI, settings-restore
fixture, usage log to tmp_path. Covers the Phase 3 sugar tool's contract: input validation
(exactly one of text=/file_paths=), instruction requiredness and blank rejection (verbatim in
the rendered request after strip), file reads through read_and_concatenate with fail-closed
propagation before any completion attempt (FileAccessError and OSError cases, including a real
permission-denied mid-read), banner stripping
and all-empty selection rejection, thinking-off default, timeout forwarding, transform template
rendering (system message + {context}/{prompt} substitution, brace/backslash instruction safety),
delegation logging shape, and the output_path write contract reused from local_complete
(confirmation, refuse, no-file-on-failure, parent-dir creation). Run from the repo root:

    uv run pytest tests/test_local_transform_offline.py
"""

import json
import os
import types
from unittest import mock

import pytest

import config  # noqa: F401 (loads settings from config.yaml)
import server
from config import settings


def fake_response(content='{"a": 1}', prompt=10, completion=20):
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
        result = server.local_transform(text="hello world", file_paths=["/tmp/a.txt"])
    assert "text=" in result and "file_paths=" in result, (
        f"both-set input must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0, "no completion may be attempted"


def test_neither_set_is_error(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform()
    assert "text=" in result and "file_paths=" in result, (
        f"neither-set input must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0


def test_empty_text_alone_is_neither_error(recorder, stubbed_direct):
    """An empty string is not content; alone it triggers the exactly-one-required error."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(text="", instruction="Convert to JSON")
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
        result = server.local_transform(text="", file_paths=[str(note)], instruction="Minify")

    assert result == '{"a": 1}'
    assert recorder.calls == 1, f"file path must be used when text is blank, got: {result!r}"


def test_whitespace_only_text_alone_is_neither_error(recorder, stubbed_direct):
    """Whitespace-only text is not content; alone it fails the exactly-one-required check."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(text="   \n  ", instruction="Convert to JSON")

    assert "text=" in result and "file_paths=" in result, (
        f"whitespace-only text must fail naming both kwargs, got: {result!r}"
    )
    assert recorder.calls == 0


# --- instruction requiredness and blank rejection -------------------------------------


def test_instruction_missing_is_error(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(text="name: Kilo")
    assert "instruction" in result, f"error must name the instruction parameter, got: {result!r}"
    assert recorder.calls == 0


@pytest.mark.parametrize("bad", ["", "   ", "\n"])
def test_instruction_blank_rejected(bad, recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(text="name: Kilo", instruction=bad)

    assert "instruction" in result, (
        f"blank instruction must be rejected naming the parameter, got: {result!r}"
    )
    assert recorder.calls == 0


@pytest.mark.parametrize("bad", [None, 42])
def test_instruction_non_string_rejected(bad, recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(text="name: Kilo", instruction=bad)

    assert "instruction" in result, (
        f"non-string instruction {bad!r} must be rejected naming the parameter, got: {result!r}"
    )
    assert recorder.calls == 0


# --- File reads through read_and_concatenate -----------------------------------------


def test_file_selection_carries_banner_attribution(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    file_a = tmp_path / "a.txt"
    file_b = tmp_path / "b.txt"
    file_a.write_text("name: Kilo", encoding="utf-8")
    file_b.write_text("version: 1", encoding="utf-8")

    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(file_paths=[str(file_a), str(file_b)], instruction="Minify")

    assert result == '{"a": 1}'
    user_message = rendered_user_message(recorder)
    assert f"=== {file_a} ===" in user_message, (
        f"banner attribution for first file missing, got: {user_message!r}"
    )
    assert f"=== {file_b} ===" in user_message, (
        f"banner attribution for second file missing, got: {user_message!r}"
    )
    assert "name: Kilo" in user_message and "version: 1" in user_message
    assert user_message.index(f"=== {file_a} ===") < user_message.index(f"=== {file_b} ==="), (
        "caller ordering must be preserved for multi-file selections"
    )


def test_missing_file_propagates_without_completion(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(file_paths=["/nonexistent/path.txt"], instruction="Minify")

    assert "not found" in result, f"error must name the failure reason, got: {result!r}"
    assert recorder.calls == 0, "no completion may be attempted after a failed read"


def test_directory_path_rejected_as_not_regular_file(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(file_paths=[str(tmp_path)], instruction="Minify")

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
        result = server.local_transform(file_paths=[str(binary)], instruction="Minify")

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
            result = server.local_transform(file_paths=[str(big)], instruction="Minify")
    finally:
        settings.model.max_context_tokens = saved_budget

    assert "exceeds context budget" in result, (
        f"over-budget selection must be rejected with budget details, got: {result!r}"
    )
    assert recorder.calls == 0


def test_os_error_from_read_propagates_without_completion(recorder, stubbed_direct):
    """A raw OSError from the shared read contract surfaces actionably, pre-completion."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with (
        mock.patch.object(server, "read_and_concatenate", side_effect=OSError("permission denied")),
        mock.patch.object(server, "OpenAI", return_value=client),
    ):
        result = server.local_transform(file_paths=["/tmp/a.txt"], instruction="Minify")

    assert "Cannot transform the requested files" in result, (
        f"OSError must surface as an actionable transform error, got: {result!r}"
    )
    assert recorder.calls == 0


@pytest.mark.skipif(os.getuid() == 0, reason="chmod 000 does not block root reads")
def test_permission_denied_read_propagates_without_completion(recorder, stubbed_direct, tmp_path):
    """A real mid-read PermissionError from open() flows through the shared contract."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    protected = tmp_path / "locked.txt"
    protected.write_text("name: Kilo", encoding="utf-8")
    os.chmod(protected, 0o000)
    try:
        with mock.patch.object(server, "OpenAI", return_value=client):
            result = server.local_transform(file_paths=[str(protected)], instruction="Minify")

        assert "Cannot transform the requested files" in result, (
            f"permission-denied read must surface as an actionable transform error, got: {result!r}"
        )
        assert recorder.calls == 0
    finally:
        os.chmod(protected, 0o644)


def test_all_empty_files_rejected(recorder, stubbed_direct, tmp_path):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    blank = tmp_path / "blank.txt"
    blank.write_text("\n\n   \n", encoding="utf-8")

    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(
            file_paths=[str(tmp_path / "empty.txt"), str(blank)], instruction="Minify"
        )

    assert "no text to transform" in result.lower(), (
        f"all-empty selection must be an actionable error, got: {result!r}"
    )
    assert recorder.calls == 0


# --- Transform template rendering ----------------------------------------------------


def test_transform_template_rendering(recorder, stubbed_direct):
    """Transform entry supplies system message; instruction fills {prompt}, context {context}."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    source_text = "name: Kilo\nversion: 1"

    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_transform(text=source_text, instruction="Convert to JSON")

    template = settings.prompts["transform"]
    messages = recorder.kwargs["messages"]
    assert messages[0]["content"] == template.system_message, (
        f"transform task_type must render its own system message, got: {messages[0]!r}"
    )
    expected_user = template.user_template.format(context=source_text, prompt="Convert to JSON")
    assert rendered_user_message(recorder) == expected_user, (
        f"user message must match the transform template rendering, got: "
        f"{rendered_user_message(recorder)!r}"
    )
    assert "name: Kilo" in rendered_user_message(recorder) and (
        "Convert to JSON" in rendered_user_message(recorder)
    ), "source content and instruction must literally reach the request even if placeholders drift"


def test_instruction_present_verbatim_after_strip(recorder, stubbed_direct):
    """Leading/trailing whitespace is stripped; the instruction lands verbatim in the Task slot."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder

    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_transform(text="name: Kilo", instruction="  Convert to JSON  ")

    template = settings.prompts["transform"]
    expected_user = template.user_template.format(context="name: Kilo", prompt="Convert to JSON")
    assert rendered_user_message(recorder) == expected_user, (
        f"instruction must render verbatim after strip, got: {rendered_user_message(recorder)!r}"
    )


@pytest.mark.parametrize("instruction", ["{context}", "C:\\temp\\{path}.log", "{{literal}}"])
def test_instruction_with_braces_or_backslashes_reaches_request_intact(
    instruction, recorder, stubbed_direct
):
    """Instruction content is a format value, not a template: braces/backslashes must survive."""
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder

    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_transform(text="name: Kilo", instruction=instruction)

    template = settings.prompts["transform"]
    expected_user = template.user_template.format(context="name: Kilo", prompt=instruction)
    assert rendered_user_message(recorder) == expected_user, (
        f"instruction {instruction!r} must reach the request uncorrupted, got: "
        f"{rendered_user_message(recorder)!r}"
    )


# --- thinking default ------------------------------------------------------------------


def test_thinking_off_by_default(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(text="name: Kilo", instruction="Convert to JSON")

    assert result == '{"a": 1}'
    extra_body = recorder.kwargs.get("extra_body") or {}
    assert extra_body.get("chat_template_kwargs") == {"enable_thinking": False}, (
        f"thinking=False default must be forwarded, got: {extra_body!r}"
    )


def test_explicit_thinking_true_forwarded(recorder, stubbed_direct):
    _, client = stubbed_direct
    client.chat.completions.create.side_effect = recorder
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_transform(text="name: Kilo", instruction="Convert to JSON", thinking=True)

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
        server.local_transform(text="name: Kilo", instruction="Minify", timeout_seconds=10.5)
    assert openai_factory.call_args.kwargs["timeout"] == 10.5


# --- output_path contract --------------------------------------------------------------


def test_output_path_writes_and_confirms(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "transformed.json"
    content = '{"a": 1}'
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content=content)
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(
            text="name: Kilo", instruction="Convert to JSON", output_path=str(output)
        )

    assert f"Wrote {len(content)} characters to '{output}'" in result, (
        f"confirmation contract expected, got: {result!r}"
    )
    assert '{"a"' not in result, "confirmation must never carry raw completion content into context"
    assert output.read_text(encoding="utf-8") == '{"a": 1}'

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert len(entries) == 1, f"exactly one usage entry expected, got: {entries}"
    assert entries[0]["tool"] == "local_complete"
    assert entries[0]["task_type"] == "transform"
    assert entries[0]["status"] == "success"


def test_output_path_creates_parent_directories(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "nested" / "deeper" / "transformed.json"
    content = '{"a": 1}'
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content=content)
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(
            text="name: Kilo", instruction="Convert to JSON", output_path=str(output)
        )

    assert f"Wrote {len(content)} characters to '{output}'" in result, (
        f"confirmation contract expected for nested target, got: {result!r}"
    )
    assert output.parent.is_dir(), "missing parent directories must be auto-created"
    assert output.read_text(encoding="utf-8") == content


def test_output_path_existing_target_refused(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "transformed.json"
    output.write_text("existing", encoding="utf-8")
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content='{"a": 1}')
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(
            text="name: Kilo", instruction="Convert to JSON", output_path=str(output)
        )

    assert result.startswith(f"Error writing output to '{output}'"), (
        f"actionable write error expected, got: {result!r}"
    )
    assert "already exists" in result
    assert output.read_text(encoding="utf-8") == "existing", (
        "existing target must be untouched after rejection"
    )

    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert len(entries) == 1 and entries[0]["status"] == "error", (
        f"failed write must log exactly one error entry, got: {entries}"
    )


def test_output_path_empty_completion_creates_no_file(stubbed_direct, tmp_path):
    log_file, client = stubbed_direct
    output = tmp_path / "transformed.json"
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(
            text="name: Kilo", instruction="Convert to JSON", output_path=str(output)
        )

    assert not result.startswith("Wrote"), (
        f"empty completion must fail before any file is considered, got: {result!r}"
    )
    assert not output.exists(), "no file may be created for a failed completion"


# --- Usage-log shape ------------------------------------------------------------------


def test_usage_entry_shape_for_delegated_call(stubbed_direct):
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(
        content='{"a": 1}', prompt=100, completion=50
    )
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_transform(text="name: Kilo", instruction="Convert to JSON")

    assert result == '{"a": 1}'
    entries = [json.loads(line) for line in log_file.read_text().splitlines() if line]
    assert len(entries) == 1, f"exactly one usage entry expected, got: {entries}"
    entry = entries[0]
    assert entry["tool"] == "local_complete"
    assert entry["task_type"] == "transform"
    assert entry["status"] == "success"
    assert entry["prompt_tokens"] == 100 and entry["completion_tokens"] == 50


def test_validation_errors_not_logged(stubbed_direct):
    """Pre-delegation validation failures mirror local_summarize: no usage-log entry."""
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="{}")
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_transform(
            text="x", file_paths=["/tmp/a.txt"], instruction="Minify"
        )  # both set
        server.local_transform()  # neither
        server.local_transform(text="x")  # missing instruction
        server.local_transform(text="x", instruction="  ")  # blank instruction

    assert not log_file.exists(), f"validation failures must write no usage entry, got: {log_file}"


def test_file_read_errors_not_logged(stubbed_direct):
    log_file, client = stubbed_direct
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="{}")
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_transform(
            file_paths=["/nonexistent/path.txt"], instruction="Minify"
        )  # failed read

    assert not log_file.exists(), f"failed file reads must write no usage entry, got: {log_file}"
