"""Offline verification of read_and_concatenate (no network, no LLM endpoint).

Covers the file-access contract from ARCH.md fail-closed enforcement #2: validate all
paths before any I/O, aggregated actionable errors, strict UTF-8 decoding, symlinks to
regular files allowed / directories rejected, and the fixed per-file banner format. Run
from the repo root:

    uv run pytest tests/test_file_io_offline.py
"""

import os
import pathlib

import pytest

import server
from config import ModelSettings, Settings


def write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.write_text(text, encoding="utf-8")
    return path


# --- Happy paths and fixed output format -------------------------------------------


def test_three_files_banner_and_order(tmp_path):
    first = write(tmp_path / "a.txt", "alpha")
    second = write(tmp_path / "b.txt", "beta")
    third = write(tmp_path / "c.txt", "gamma")

    result = server.read_and_concatenate([str(first), str(second), str(third)])

    assert f"=== {first} ===" in result
    assert f"=== {second} ===" in result
    assert f"=== {third} ===" in result
    expected_lines = [
        f"=== {first} ===",
        "alpha",
        "",
        f"=== {second} ===",
        "beta",
        "",
        f"=== {third} ===",
        "gamma",
    ]
    assert result == "\n".join(expected_lines), result


def test_single_file_still_carries_banner(tmp_path):
    single = write(tmp_path / "only.txt", "content")

    result = server.read_and_concatenate([str(single)])

    assert result == f"=== {single} ===\ncontent"


def test_empty_input_list_is_no_op():
    assert server.read_and_concatenate([]) == ""


def test_empty_file_allowed_with_banner(tmp_path):
    empty = write(tmp_path / "empty.txt", "")

    result = server.read_and_concatenate([str(empty)])

    assert result == f"=== {empty} ===\n"


# --- Validation before I/O: aggregated, actionable errors --------------------------


def test_missing_file_names_path(tmp_path):
    missing = tmp_path / "missing.txt"

    with pytest.raises(server.FileAccessError) as excinfo:
        server.read_and_concatenate([str(missing)])

    message = str(excinfo.value)
    assert str(missing) in message, "error must name the offending path"
    assert "not found" in message


def test_directory_not_a_regular_file(tmp_path):
    directory = tmp_path / "adir"
    directory.mkdir()

    with pytest.raises(server.FileAccessError) as excinfo:
        server.read_and_concatenate([str(directory)])

    message = str(excinfo.value)
    assert str(directory) in message, "error must name the offending path"
    assert "not a regular file" in message


def test_aggregated_errors_list_all_offending_paths(tmp_path):
    good = write(tmp_path / "good.txt", "ok")
    missing = tmp_path / "missing.txt"
    directory = tmp_path / "adir"
    directory.mkdir()

    with pytest.raises(server.FileAccessError) as excinfo:
        server.read_and_concatenate([str(good), str(missing), str(directory)])

    message = str(excinfo.value)
    assert str(missing) in message and "not found" in message, (
        f"missing path must be named with reason, got: {message!r}"
    )
    assert str(directory) in message and "not a regular file" in message, (
        f"directory must be named with reason, got: {message!r}"
    )


# --- Symlink handling ---------------------------------------------------------------


def test_symlink_to_regular_file_allowed(tmp_path):
    target = write(tmp_path / "target.txt", "payload")
    link = tmp_path / "link.txt"
    os.symlink(str(target), str(link))

    result = server.read_and_concatenate([str(link)])

    assert result == f"=== {link} ===\npayload"


def test_symlink_to_directory_rejected(tmp_path):
    directory = tmp_path / "subdir"
    directory.mkdir()
    link = tmp_path / "subdir_link"
    os.symlink(str(directory), str(link))

    with pytest.raises(server.FileAccessError) as excinfo:
        server.read_and_concatenate([str(link)])

    message = str(excinfo.value)
    assert str(link) in message, "error must name the symlink path"
    assert "not a regular file" in message


# --- Strict UTF-8 decoding (fail closed, no silent replacement) ---------------------


def test_binary_content_fails_closed(tmp_path):
    binary = tmp_path / "binary.bin"
    binary.write_bytes(b"\xff\xfe\x00not-text")

    with pytest.raises(server.FileAccessError) as excinfo:
        server.read_and_concatenate([str(binary)])

    message = str(excinfo.value)
    assert str(binary) in message, "error must name the offending file"
    assert "non-UTF-8" in message


# --- Size guard: fail-closed context budget ----------------------------------------


def test_under_budget_reads_succeed(tmp_path, monkeypatch):
    monkeypatch.setattr(server.settings.model, "max_context_tokens", 10_000)

    first = write(tmp_path / "a.txt", "alpha")
    second = write(tmp_path / "b.txt", "beta")

    result = server.read_and_concatenate([str(first), str(second)])

    assert f"=== {first} ===\nalpha" in result
    assert f"=== {second} ===\nbeta" in result


def test_exactly_at_budget_allowed(tmp_path, monkeypatch):
    single = write(tmp_path / "file.txt", "content " * 100)
    estimate = server._estimate_file_tokens(str(single), single.stat().st_size)

    monkeypatch.setattr(server.settings.model, "max_context_tokens", estimate)

    result = server.read_and_concatenate([str(single)])

    assert result == f"=== {single} ===\n" + "content " * 100


def test_one_token_below_budget_rejected(tmp_path, monkeypatch):
    single = write(tmp_path / "file.txt", "content " * 100)
    estimate = server._estimate_file_tokens(str(single), single.stat().st_size)

    monkeypatch.setattr(server.settings.model, "max_context_tokens", estimate - 1)

    with pytest.raises(server.ContextBudgetExceededError) as excinfo:
        server.read_and_concatenate([str(single)])

    message = str(excinfo.value)
    assert str(single) in message, "error must name the offending file"
    assert f"{single.stat().st_size:,} bytes" in message


def test_aggregate_over_budget_across_small_files(tmp_path, monkeypatch):
    files = [write(tmp_path / f"f{i}.txt", f"chunk {i} payload") for i in range(4)]
    budget = sum(server._estimate_file_tokens(str(p), p.stat().st_size) for p in files) - 1

    monkeypatch.setattr(server.settings.model, "max_context_tokens", budget)

    with pytest.raises(server.ContextBudgetExceededError) as excinfo:
        server.read_and_concatenate([str(p) for p in files])

    message = str(excinfo.value)
    assert "context budget" in message and f"{budget:,}" in message, (
        f"error must state the budget {budget}, got: {message!r}"
    )
    assert "over by" in message
    for p in files:
        assert str(p) in message, f"each offending path must be named, missing: {p}"
        assert f"{p.stat().st_size:,} bytes" in message


def test_single_large_file_among_tiny_ones_rejected(tmp_path, monkeypatch):
    big = write(tmp_path / "big.txt", "x" * 40_000)
    tiny_files = [write(tmp_path / f"t{i}.txt", "tiny") for i in range(3)]

    budget = sum(server._estimate_file_tokens(str(p), p.stat().st_size) for p in tiny_files)

    monkeypatch.setattr(server.settings.model, "max_context_tokens", budget)

    with pytest.raises(server.ContextBudgetExceededError) as excinfo:
        server.read_and_concatenate([str(big), *(str(p) for p in tiny_files)])

    message = str(excinfo.value)
    assert str(big) in message, "error must name the large file"
    assert f"{big.stat().st_size:,} bytes" in message
    assert "chunking support is planned" in message


def test_context_budget_error_is_file_access_error(tmp_path, monkeypatch):
    assert issubclass(server.ContextBudgetExceededError, server.FileAccessError)

    big = write(tmp_path / "big.txt", "x" * 5_000)
    monkeypatch.setattr(server.settings.model, "max_context_tokens", 100)

    with pytest.raises(server.FileAccessError):
        server.read_and_concatenate([str(big)])


def test_max_context_tokens_default_and_yaml_override(tmp_path):
    assert ModelSettings().max_context_tokens == 384_000

    yaml_config = tmp_path / "config.yaml"
    yaml_config.write_text("model:\n  max_context_tokens: 4096\n", encoding="utf-8")
    (tmp_path / "local.yaml").write_text("", encoding="utf-8")

    fresh = Settings(
        config_path=str(yaml_config),
        local_config_path=str(tmp_path / "local.yaml"),
        prompts_path=str(tmp_path / "no-prompts.yaml"),
        usage_log_path=str(tmp_path / "usage.jsonl"),
    )
    fresh.load_yaml_configs()

    assert fresh.model.max_context_tokens == 4096
