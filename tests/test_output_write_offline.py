"""Offline verification of write_output (no network, no LLM endpoint).

Covers the output-write contract from ARCH.md fail-closed enforcement #2: validate
before any I/O, refuse-existing fail-closed (never silently clobber), symlinks never
written through, parent auto-creation with an actionable rejection when an existing
intermediate component is not a directory, and O_EXCL creation. Run from the repo root:

    uv run pytest tests/test_output_write_offline.py
"""

import os

import pytest

import server

# --- Happy paths ---------------------------------------------------------------------


def test_writes_content_verbatim(tmp_path):
    target = tmp_path / "out.txt"

    server.write_output("hello world", str(target))

    assert target.read_text(encoding="utf-8") == "hello world"


def test_utf8_round_trip(tmp_path):
    target = tmp_path / "unicode.txt"
    content = "café 日本語 éè"

    server.write_output(content, str(target))

    assert target.read_text(encoding="utf-8") == content


def test_empty_content_writable_at_helper_level(tmp_path):
    # Documents the split: the non-empty rule is enforced at tool level
    # (local_complete), not in the helper.
    target = tmp_path / "empty.txt"

    server.write_output("", str(target))

    assert target.exists(), "target should have been created"
    assert target.read_text(encoding="utf-8") == ""


# --- Fail closed on existing targets --------------------------------------------------


def test_existing_regular_file_rejected(tmp_path):
    (tmp_path / "out.txt").write_text("existing payload", encoding="utf-8")

    with pytest.raises(server.OutputWriteError) as excinfo:
        server.write_output("new payload", str(tmp_path / "out.txt"))

    message = str(excinfo.value)
    assert str(tmp_path / "out.txt") in message, "error must name the offending path"
    assert "already exists" in message
    assert (tmp_path / "out.txt").read_text(encoding="utf-8") == "existing payload", (
        "target must be untouched after rejection"
    )


def test_existing_directory_rejected(tmp_path):
    directory = tmp_path / "outdir"
    directory.mkdir()

    with pytest.raises(server.OutputWriteError) as excinfo:
        server.write_output("x", str(directory))

    message = str(excinfo.value)
    assert str(directory) in message, "error must name the offending path"
    assert "not a regular file" in message


def test_symlink_to_regular_file_rejected(tmp_path):
    target = tmp_path / "target.txt"
    target.write_text("payload", encoding="utf-8")
    link = tmp_path / "link.txt"
    os.symlink(str(target), str(link))

    with pytest.raises(server.OutputWriteError) as excinfo:
        server.write_output("new payload", str(link))

    message = str(excinfo.value)
    assert str(link) in message, "error must name the symlink path"
    assert "symlink" in message
    assert target.read_text(encoding="utf-8") == "payload", (
        "never written through a symlink; link target unchanged"
    )


def test_symlink_to_directory_rejected(tmp_path):
    directory = tmp_path / "subdir"
    directory.mkdir()
    link = tmp_path / "dir_link"
    os.symlink(str(directory), str(link))

    with pytest.raises(server.OutputWriteError) as excinfo:
        server.write_output("x", str(link))

    message = str(excinfo.value)
    assert str(link) in message, "error must name the symlink path"
    assert "symlink" in message


# --- Parent directory handling -------------------------------------------------------


def test_missing_parents_created(tmp_path):
    target = tmp_path / "a" / "b" / "c" / "out.txt"

    server.write_output("hello", str(target))

    assert target.exists(), "target should have been created inside auto-created parents"
    assert target.read_text(encoding="utf-8") == "hello"


def test_existing_non_directory_component_rejected(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")

    with pytest.raises(server.OutputWriteError) as excinfo:
        server.write_output("x", str(blocker / "file.txt"))

    message = str(excinfo.value)
    assert "not a directory" in message, f"error must explain the bad component, got: {message!r}"
    assert not (blocker / "file.txt").exists(), "nothing should have been written"


# --- Symlink through an existing intermediate is still usable -----------------------


def test_parent_symlink_directory_target_written(tmp_path):
    real_dir = tmp_path / "realdir"
    real_dir.mkdir()
    link_dir = tmp_path / "linkdir"
    os.symlink(str(real_dir), str(link_dir))

    server.write_output("hello", str(link_dir / "out.txt"))

    assert (real_dir / "out.txt").exists(), "target resolves through the directory symlink"
