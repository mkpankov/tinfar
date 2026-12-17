"""Offline verification of local_status() (no network, no real endpoint).

Patches server.OpenAI so the /v1/models probe never leaves the process, and asserts
the health output contract: OK branch lists served models with a MATCH/NO-MATCH line,
and every failure class maps to an actionable DOWN message. Status calls must not run
completions nor write anything to the usage journal. Run from the repo root:

    uv run pytest tests/test_local_status_offline.py
"""

import types
from unittest import mock

import openai
import pytest

import config  # noqa: F401 (loads settings from config.yaml)
import server
from config import settings


def fake_request():
    return types.SimpleNamespace(headers={})


def fake_response(code):
    return types.SimpleNamespace(
        status_code=code,
        headers={"x-request-id": "test-1"},
        request=fake_request(),
        history=[],
        next_request=None,
    )


def fake_status_client(ids=None, side_effect=None):
    client = mock.MagicMock()
    if ids is None:
        client.models.list.side_effect = side_effect
    else:
        listing = types.SimpleNamespace(
            data=[types.SimpleNamespace(id=model_id) for model_id in ids]
        )
        client.models.list.return_value = listing
    return client


@pytest.fixture(autouse=True)
def restore_settings():
    """The global settings object is mutated by tests; put it back afterwards."""
    saved_provider = settings.provider
    saved_base_url = settings.openai_base_url
    saved_usage_log_path = settings.usage_log_path
    saved_name = settings.model.name
    yield
    settings.provider = saved_provider
    settings.openai_base_url = saved_base_url
    settings.usage_log_path = saved_usage_log_path
    settings.model.name = saved_name


def patch_status_probe(**client_kwargs):
    """Patch server.OpenAI with a fake client for the probe."""
    return mock.patch.object(server, "OpenAI", return_value=fake_status_client(**client_kwargs))


# --- Healthy path -----------------------------------------------------------------


def test_healthy_lists_models_and_matches_exact_id():
    settings.model.name = "unsloth/Qwen4-35B-A3B-GGUF"
    served = ["unsloth/Qwen4-35B-A3B-GGUF", "continuous-lab/FastEdit"]

    fake_openai = mock.MagicMock(return_value=fake_status_client(ids=served))
    with (
        mock.patch.object(server, "OpenAI", fake_openai),
        mock.patch.object(server, "llm_complete") as complete_mock,
    ):
        result = server.local_status()

    assert not complete_mock.called, "status probe must never attempt a completion"
    fake_openai.assert_called_once_with(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=server.STATUS_TIMEOUT_SECONDS,
    )
    assert result.startswith("Status: OK (reachable in ")
    assert f"Served models ({len(served)}):" in result
    for served_id in served:
        assert f"  - {served_id}" in result
    assert "MATCH" in result and "NO-MATCH" not in result


def test_healthy_quant_tag_drop_still_matches():
    """Served IDs echo without the quant tag, so a configured :UD-IQ1_S must still MATCH."""
    settings.model.name = "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S"

    with patch_status_probe(ids=["unsloth/Qwen4-35B-A3B-GGUF"]):
        result = server.local_status()

    assert "MATCH" in result and "NO-MATCH" not in result


def test_mismatch_reports_closest_match():
    """Absent model -> NO-MATCH; closest is the best-ratio served ID (not equal/prefix)."""
    settings.model.name = "org/model-family-Q8_0"

    with patch_status_probe(ids=["another-org/models", "totally/other"]):
        result = server.local_status()

    assert "NO-MATCH" in result
    assert "closest: another-org/models" in result


def test_provider_prefixed_name_matches_unprefixed_served_id():
    settings.model.name = "openai/Qwen4-test-model"

    with patch_status_probe(ids=["Qwen4-test-model"]):
        result = server.local_status()

    assert "MATCH" in result and "NO-MATCH" not in result


def test_no_served_models_reports_none():
    settings.model.name = "some-model"

    with patch_status_probe(ids=[]):
        result = server.local_status()

    assert "Served models (0):" in result
    assert "(none)" in result
    assert "NO-MATCH (closest: none)" in result


# --- Failure path ---------------------------------------------------------------


@pytest.mark.parametrize(
    "side_effect",
    [openai.APITimeoutError(request=fake_request()), TimeoutError("i/o timeout")],
)
def test_timeout_is_down_with_status_timeout_mentioned(side_effect):
    settings.openai_base_url = "http://localhost:9999/v1"

    with patch_status_probe(side_effect=side_effect):
        result = server.local_status()

    assert result.startswith("Status: DOWN")
    assert f"timed out after {server.STATUS_TIMEOUT_SECONDS:g}s" in result
    assert settings.openai_base_url in result


@pytest.mark.parametrize(
    "side_effect",
    [
        openai.APIConnectionError(message="connection error.", request=fake_request()),
        ConnectionRefusedError("Connection refused"),
        OSError("No route to host"),
    ],
)
def test_connection_failures_are_down_with_actionable_message(side_effect):
    settings.openai_base_url = "http://localhost:9999/v1"

    with patch_status_probe(side_effect=side_effect):
        result = server.local_status()

    assert result.startswith("Status: DOWN")
    assert f"connection refused or unreachable at {settings.openai_base_url}" in result
    assert "Unsloth Studio" in result


@pytest.mark.parametrize(
    ("error_cls", "code"),
    [(openai.AuthenticationError, 401), (openai.PermissionDeniedError, 403)],
)
def test_auth_failures_are_down_and_name_api_key(error_cls, code):
    error = error_cls("invalid credentials", response=fake_response(code), body=None)

    with patch_status_probe(side_effect=error):
        result = server.local_status()

    assert result.startswith("Status: DOWN")
    assert f"auth failed (HTTP {code})" in result
    assert "OPENAI_API_KEY" in result


def test_not_found_is_down_with_path_hint():
    settings.openai_base_url = "http://localhost:9999/v1"

    with patch_status_probe(
        side_effect=openai.NotFoundError("Not found", response=fake_response(404), body=None)
    ):
        result = server.local_status()

    assert result.startswith("Status: DOWN")
    assert f"endpoint returned 404 at {settings.openai_base_url}" in result
    assert "wrong path/port?" in result


def test_generic_failure_is_down_with_exception_details():
    with patch_status_probe(side_effect=ValueError("unexpected payload shape")):
        result = server.local_status()

    assert result.startswith("Status: DOWN")
    assert "ValueError" in result and "unexpected payload shape" in result


# --- Read-only, non-billable guarantees ------------------------------------------


@pytest.mark.parametrize("side_effect", [None, ConnectionRefusedError("Connection refused")])
def test_status_never_writes_usage_log(tmp_path, side_effect):
    log_file = tmp_path / "mcp_usage.jsonl"
    settings.usage_log_path = str(log_file)
    settings.model.name = "unsloth/Qwen4-35B-A3B-GGUF"

    client = fake_status_client(
        ids=["unsloth/Qwen4-35B-A3B-GGUF"] if side_effect is None else None,
        side_effect=side_effect,
    )

    with mock.patch.object(server, "OpenAI", return_value=client):
        result = server.local_status()

    assert result != ""
    assert not log_file.exists(), (
        f"status calls must be non-billable and unlogged, but {log_file} was written"
    )


# --- Matching helper contract -----------------------------------------------------


@pytest.mark.parametrize(
    ("configured", "served_ids", "expected"),
    [
        # exact equality
        ("unsloth/Qwen4-35B-A3B-GGUF", ["unsloth/Qwen4-35B-A3B-GGUF"], True),
        # quant-tag suffix must not prevent a match (server echoes untagged IDs)
        ("unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S", ["unsloth/Qwen4-35B-A3B-GGUF"], True),
        # openai/ provider prefix is stripped before comparison
        ("openai/Qwen4-test-model", ["Qwen4-test-model"], True),
        # a served ID may be a prefix of the configured bare base form
        ("unsloth/Qwen4-35B-A3B-GGUF", ["unsloth"], True),
        # genuinely absent models must never false-positive into a MATCH
        ("other-org/MODEL-Q8_0", ["unsloth/Qwen4-35B-A3B-GGUF"], False),
        ("some-model", [], False),
    ],
)
def test_model_matches_served_contract(configured, served_ids, expected):
    matched, closest = server._model_matches_served(configured, served_ids)
    assert matched is expected, f"unexpected match result for {configured!r} vs {served_ids!r}"
    if not matched:
        assert closest in served_ids or closest is None


def test_closest_match_is_stable_under_ties():
    """Tie-break must be deterministic (first listing order) so output never flips."""
    configured = "prefix/model"
    served_ids = ["model-x", "model-y"]  # equal ratios; first in list order wins

    matched, closest = server._model_matches_served(configured, served_ids)

    assert not matched
    assert closest == "model-x"
