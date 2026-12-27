"""Offline verification of usage tracking (producer shape, stats aggregation, rotation).

Covers plan `.kilo/plans/1798377358853-usage-tracking-full-extension.md`: the new
additive log keys (`model`, `reasoning_tokens`), legacy-entry compatibility for both
the producers and the stats reader, `get_local_llm_usage_stats()` aggregation math,
and size-based retention via `usage_log_max_bytes` rotation with a single `.prev`
backup. Mirrors the existing offline conventions: patched `server.OpenAI`, settings-restore
fixture, isolated usage log in tmp_path. Run from the repo root:

    uv run pytest tests/test_usage_tracking_offline.py
"""

import json
import types
from unittest import mock

import pytest

import config  # noqa: F401 (loads settings from config.yaml)
import server
from config import Settings, settings


def fake_response(content="ok", prompt=10, completion=20, reasoning=None):
    """SimpleNamespace-shaped response; `reasoning=None` means no usage details reported."""
    usage = types.SimpleNamespace(prompt_tokens=prompt, completion_tokens=completion)
    if reasoning is not None:
        usage.completion_tokens_details = types.SimpleNamespace(reasoning_tokens=reasoning)
    return types.SimpleNamespace(
        usage=usage,
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content=content))],
    )


@pytest.fixture(autouse=True)
def restore_settings():
    """The global settings object is mutated by tests; put it back afterwards."""
    saved_provider = settings.provider
    saved_base_url = settings.openai_base_url
    saved_usage_log_path = settings.usage_log_path
    saved_max_bytes = settings.usage_log_max_bytes
    saved_custom_options = dict(settings.model.custom_options)
    saved_name = settings.model.name
    yield
    settings.provider = saved_provider
    settings.openai_base_url = saved_base_url
    settings.usage_log_path = saved_usage_log_path
    settings.usage_log_max_bytes = saved_max_bytes
    settings.model.custom_options = saved_custom_options
    settings.model.name = saved_name


@pytest.fixture
def stubbed_direct(tmp_path):
    """provider=direct, isolated usage log, hermetic endpoint URL and model name."""
    settings.provider = "direct"
    settings.model.custom_options = {}
    settings.openai_base_url = "http://localhost:8888/v1"
    settings.model.name = "test-model"
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    return log_file


def read_entries(log_file):
    """Parse a JSONL usage log into entry dicts (mirrors reader-side skip of blanks)."""
    with open(log_file) as f:
        return [json.loads(line) for line in f if line.strip()]


def legacy_entry(**overrides):
    """Old-shape success entry (no `model`, no `reasoning_tokens`) for compat tests."""
    entry = {
        "timestamp": "2026-12-27T00:00:00",
        "tool": "local_complete",
        "task_type": "general",
        "duration_seconds": 1.0,
        "prompt_tokens": 10,
        "completion_tokens": 5,
        "total_tokens": 15,
        "status": "success",
        "error": None,
    }
    entry.update(overrides)
    return entry


def append_entries(log_file, entries):
    with open(log_file, "w") as f:
        for entry in entries:
            f.write(json.dumps(entry) + "\n")


# --- Producer entry shape ------------------------------------------------------------


LEGACY_KEYS = (
    "timestamp",
    "tool",
    "task_type",
    "duration_seconds",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "status",
    "error",
)


def test_success_entry_carries_model_and_reasoning(stubbed_direct):
    log_file = stubbed_direct
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(reasoning=42)
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("ping")

    assert result == "ok"
    entries = read_entries(log_file)
    assert len(entries) == 1, f"exactly one usage entry expected, got: {entries}"
    entry = entries[0]
    # Legacy keys present with their original meaning (additive-only schema).
    for key in LEGACY_KEYS:
        assert key in entry, f"legacy key '{key}' missing from entry: {entry}"
    assert entry["model"] == "test-model"
    assert entry["reasoning_tokens"] == 42
    assert entry["total_tokens"] == entry["prompt_tokens"] + entry["completion_tokens"]


def test_reasoning_key_absent_when_backend_reports_no_details(stubbed_direct):
    """Backends without completion_tokens_details must never get a fabricated count."""
    log_file = stubbed_direct
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response()
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_complete("ping")

    entry = read_entries(log_file)[0]
    assert "reasoning_tokens" not in entry, (
        f"no details reported, so no key may be fabricated: {entry}"
    )
    assert entry["model"] == "test-model", "model is recorded regardless of reasoning details"


def test_bool_reasoning_value_is_not_logged(stubbed_direct):
    """bool ⊂ int: a backend reporting reasoning_tokens as True/False must not log 1/0."""
    log_file = stubbed_direct
    client = mock.MagicMock()
    details_response = types.SimpleNamespace(
        usage=types.SimpleNamespace(
            prompt_tokens=1,
            completion_tokens=1,
            completion_tokens_details=types.SimpleNamespace(reasoning_tokens=True),
        ),
        choices=[types.SimpleNamespace(message=types.SimpleNamespace(content="ok"))],
    )
    client.chat.completions.create.side_effect = lambda **kw: details_response
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_complete("ping")

    entry = read_entries(log_file)[0]
    assert "reasoning_tokens" not in entry, f"bool reasoning value must be dropped: {entry}"
    assert entry["model"] == "test-model", "model logging is unaffected by bad reasoning data"


def test_explicit_model_overrides_configured_name(stubbed_direct):
    log_file = stubbed_direct
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(reasoning=0)
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.local_complete("ping", model="some/other-model")

    entry = read_entries(log_file)[0]
    assert entry["model"] == "some/other-model", (
        f"explicit model must win over settings.model.name: {entry}"
    )
    assert entry["reasoning_tokens"] == 0, "a reported 0 is data, not a fabricated omission"


def test_empty_content_error_entry_still_logged(stubbed_direct):
    log_file = stubbed_direct
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(content="")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("ping")

    assert not result.startswith("PONG"), f"empty content must surface as an error: {result!r}"
    entry = read_entries(log_file)[0]
    assert entry["status"] == "error" and entry["error"] == "empty content"
    assert entry["model"] == "test-model", "model recorded on error entries too"


def test_exception_error_entry_carries_model(stubbed_direct):
    log_file = stubbed_direct
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("boom")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_complete("ping")

    assert "boom" in result, f"exception must surface as an actionable error: {result!r}"
    entry = read_entries(log_file)[0]
    assert entry["status"] == "error" and "boom" in entry["error"]
    assert entry["model"] == "test-model", (
        "model resolution is I/O-free, so it must be available on exception paths"
    )
    assert "reasoning_tokens" not in entry, "no completion happened, so no reasoning data exists"


def test_query_alias_logs_tool_and_model(stubbed_direct):
    log_file = stubbed_direct
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = lambda **kw: fake_response(reasoning=7)
    with mock.patch.object(server, "OpenAI", return_value=client):
        server.query_local_llm_with_context(prompt="p", context="c")

    entry = read_entries(log_file)[0]
    assert entry["tool"] == "query_local_llm_with_context"
    assert entry["task_type"] == "general"
    assert entry["model"] == "test-model"
    assert entry["reasoning_tokens"] == 7


def test_query_alias_error_entry_carries_model(stubbed_direct):
    log_file = stubbed_direct
    client = mock.MagicMock()
    client.chat.completions.create.side_effect = RuntimeError("kaboom")
    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.query_local_llm_with_context(prompt="p", context="c")

    assert "kaboom" in result
    entry = read_entries(log_file)[0]
    assert entry["tool"] == "query_local_llm_with_context" and entry["status"] == "error"
    assert entry["model"] == "test-model"


# --- Stats: legacy compatibility -----------------------------------------------------


def test_stats_over_legacy_entries_omits_new_sections(tmp_path):
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    append_entries(log_file, [legacy_entry(), legacy_entry(tool="query_local_llm_with_context")])

    result = server.get_local_llm_usage_stats()
    assert "### Local LLM Usage Summary" in result, (
        f"legacy entries must still aggregate: {result!r}"
    )
    assert "Usage by Model" not in result, (
        "no entry carries a model, so the per-model section must be omitted"
    )
    assert "Reasoning Tokens" not in result, (
        "reasoning was never reported, so its line must be omitted"
    )


# --- Stats: aggregation math ---------------------------------------------------------


def test_stats_success_rate_token_totals_and_avg_duration(tmp_path):
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    append_entries(
        log_file,
        [
            legacy_entry(),  # 10 + 5 tokens, 1.0s
            legacy_entry(duration_seconds=1.5),
            legacy_entry(duration_seconds=0.5),
            legacy_entry(
                status="error", prompt_tokens=9999, completion_tokens=9999, duration_seconds=30.0
            ),
        ],
    )

    result = server.get_local_llm_usage_stats()
    assert "Success Rate**: 75.0%" in result, f"3/4 successes expected: {result!r}"
    # Token totals count successful entries only — error-entry tokens stay out.
    assert "**Total Tokens**: 45 (30 prompt, 15 completion)" in result, (
        f"success-only token math expected: {result!r}"
    )
    assert "9,999" not in result and "19,998" not in result, (
        f"failed-entry tokens must never enter totals: {result!r}"
    )
    assert "Avg Duration**: 1.00s" in result, f"(1.0+1.5+0.5)/3 expected: {result!r}"


def test_stats_per_tool_task_and_model_grouping(tmp_path):
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    append_entries(
        log_file,
        [
            legacy_entry(model="model-a", reasoning_tokens=15),
            legacy_entry(model="model-b"),
            legacy_entry(tool="query_local_llm_with_context", task_type="code_review"),
        ],
    )

    result = server.get_local_llm_usage_stats()
    assert "- local_complete: 2" in result, f"per-tool grouping expected: {result!r}"
    assert "- query_local_llm_with_context: 1" in result
    assert "- code_review: 1" in result, "per-task grouping expected (default 'general' included)"
    assert "- general: 2" in result
    assert "#### Usage by Model:" in result, (
        f"both models recorded, section must appear: {result!r}"
    )
    assert "- model-a: 1" in result and "- model-b: 1" in result
    # Reasoning reported on exactly one success: total + % of completion tokens
    # (15/15 → every reported completion token was reasoning).
    assert "Reasoning Tokens**: 15 (100.0% of completion tokens)" in result, (
        f"reasoning share expected: {result!r}"
    )


def test_stats_model_breakdown_includes_error_entries(tmp_path):
    """D4: section shows when ANY entry carries a model; error entries carry it too (D2)."""
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    append_entries(
        log_file,
        [
            legacy_entry(model="model-a"),
            legacy_entry(model="model-b", status="error", error="down"),
        ],
    )

    result = server.get_local_llm_usage_stats()
    assert "#### Usage by Model:" in result, (
        f"failed request carrying a model must count: {result!r}"
    )
    assert "- model-a: 1" in result and "- model-b: 1" in result


def test_stats_skips_malformed_lines(tmp_path):
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    with open(log_file, "w") as f:
        f.write(json.dumps(legacy_entry()) + "\n")
        f.write("{not valid json\n")  # truncated/partial append

    result = server.get_local_llm_usage_stats()
    assert "**Total Requests**: 1" in result, (
        f"malformed line must be skipped without crashing: {result!r}"
    )


def test_stats_missing_log_file(tmp_path):
    settings.usage_log_path = str(tmp_path / "does-not-exist.jsonl")
    assert server.get_local_llm_usage_stats() == "No usage data found yet."


def test_stats_all_failed_keeps_plain_summary(tmp_path):
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    append_entries(
        log_file,
        [legacy_entry(status="error", error="a"), legacy_entry(status="error", error="b")],
    )

    result = server.get_local_llm_usage_stats()
    assert "Usage Log Summary:" in result, f"all-failed path keeps the plain block: {result!r}"
    assert "Successful: 0" in result and "Failed: 2" in result
    assert "### Local LLM Usage Summary" not in result, (
        "no successes, so the markdown summary must not appear"
    )


# --- Rotation (usage_log_max_bytes) ---------------------------------------------------


def test_rotation_renames_over_cap_log(stubbed_direct):
    log_file = stubbed_direct
    settings.usage_log_max_bytes = 10  # any real entry (~150B) exceeds this
    append_entries(log_file, [legacy_entry(task_type="generation-zero")])

    server.log_mcp_usage("local_complete", "general", 0.1, model="m")

    prev = log_file.with_suffix("").with_name(log_file.stem + ".prev.jsonl")
    assert prev.exists(), f"over-cap active log must be rotated to .prev: {log_file}"
    prev_entries = read_entries(prev)
    active_entries = read_entries(log_file)
    assert [e["task_type"] for e in prev_entries] == ["generation-zero"]
    assert len(active_entries) == 1 and active_entries[0]["task_type"] == "general", (
        f"only the fresh entry lands in the new active log: {active_entries}"
    )


def test_second_rotation_replaces_prev(stubbed_direct):
    log_file = stubbed_direct
    settings.usage_log_max_bytes = 10
    append_entries(log_file, [legacy_entry(task_type="generation-zero")])

    # First rotation moves generation-zero to .prev; the new active holds one entry,
    # which already exceeds the cap. The next append rotates again and overwrites prev.
    server.log_mcp_usage("local_complete", "general", 0.1, model="m")  # -> gen-one in active
    server.log_mcp_usage("local_complete", "general", 0.2, model="m")  # -> second rotation

    prev_entries = read_entries(log_file.with_suffix("").with_name(log_file.stem + ".prev.jsonl"))
    active_entries = read_entries(log_file)
    assert [e["task_type"] for e in prev_entries] == ["general"], (
        f"second rotation must replace the previous backup: {prev_entries}"
    )
    assert len(active_entries) == 1, f"newest entry alone stays active: {active_entries}"


def test_cap_zero_never_rotates(stubbed_direct):
    log_file = stubbed_direct
    settings.usage_log_max_bytes = 0

    for i in range(3):
        server.log_mcp_usage("local_complete", "general", float(i), model="m")

    entries = read_entries(log_file)
    assert len(entries) == 3, f"every entry stays in the single active log: {entries}"
    prev_path = log_file.with_suffix("").with_name(log_file.stem + ".prev.jsonl")
    assert not prev_path.exists(), "rotation disabled means no .prev backup is ever created"


def test_stats_reads_across_active_and_prev_after_rotation(stubbed_direct):
    """Stats must not silently split history across generations (D6)."""
    log_file = stubbed_direct
    settings.usage_log_max_bytes = 10

    append_entries(log_file, [legacy_entry(task_type="old-one"), legacy_entry(task_type="old-two")])
    server.log_mcp_usage("local_complete", "new-task", 0.3, 5, 5, model="model-x")

    result = server.get_local_llm_usage_stats()
    assert "**Total Requests**: 3" in result, f"active + .prev must both be aggregated: {result!r}"
    assert "#### Usage by Model:" in result and "- model-x: 1" in result
    assert "- new-task: 1" in result and "- old-one: 1" in result


# --- Config knob load path ------------------------------------------------------------


def _fresh_settings(tmp_path, yaml_text):
    """Fresh Settings loaded from a throwaway YAML (no global mutation)."""
    config_file = tmp_path / "config.yaml"
    config_file.write_text(yaml_text, encoding="utf-8")
    (tmp_path / "local.yaml").write_text("", encoding="utf-8")
    fresh = Settings(
        config_path=str(config_file),
        local_config_path=str(tmp_path / "local.yaml"),
        prompts_path=str(tmp_path / "no-prompts.yaml"),
        usage_log_path=str(tmp_path / "usage.jsonl"),
    )
    fresh.load_yaml_configs()
    return fresh


def test_usage_log_max_bytes_default_zero_and_yaml_override(tmp_path):
    assert Settings().usage_log_max_bytes == 0

    override = _fresh_settings(tmp_path, "usage_log_max_bytes: 4096\n")
    assert override.usage_log_max_bytes == 4096


def test_negative_usage_log_max_bytes_rejected_fail_closed(tmp_path):
    fresh = _fresh_settings(tmp_path, "usage_log_max_bytes: -1\n")
    assert fresh.usage_log_max_bytes == 0, (
        "negative caps are rejected with a fail-closed default, never honored"
    )


@pytest.mark.parametrize(
    "yaml_text", ["usage_log_max_bytes: true\n", "usage_log_max_bytes: .NaN\n"]
)
def test_non_numeric_or_non_finite_caps_rejected(tmp_path, yaml_text):
    """bool passes isinstance(int) and would resolve to a 1-byte cap; NaN raises on int()."""
    fresh = _fresh_settings(tmp_path, yaml_text)
    assert fresh.usage_log_max_bytes == 0, (
        f"non-numeric/non-finite cap must stay at the disabled default: {yaml_text!r}"
    )
