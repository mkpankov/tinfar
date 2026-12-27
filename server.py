#!/usr/bin/env python3
"""
FastMCP Server for Local LLM Integration
Exposes a local LLM as an MCP tool for Claude Code to delegate tasks.
Provider routing (direct OpenAI-compatible or LiteLLM) and externalized configuration.
"""

import difflib
import json
import math
import os
import re
import threading
import time
from datetime import datetime
from enum import StrEnum
from typing import Any

import litellm
from fastmcp import FastMCP
from openai import (
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    NotFoundError,
    OpenAI,
    PermissionDeniedError,
)

from config import OPENAI_COMPATIBLE_PARAMS, settings

# Initialize MCP server
mcp = FastMCP("Local LLM Server")


def _watchdog():
    """Simple watchdog that exits if the parent process disappears."""
    parent_pid = os.getppid()
    while True:
        time.sleep(10)
        # If the parent PID changes, it usually means the original parent died
        # and we were reparented (usually to PID 1 on Unix).
        if os.getppid() != parent_pid:
            os._exit(0)


# Start watchdog in a daemon thread so it doesn't block exit
threading.Thread(target=_watchdog, daemon=True).start()

# Configure LiteLLM (used only when provider=litellm)
litellm.api_key = settings.openai_api_key
litellm.api_base = settings.openai_base_url

# Read-only status probe timeout: a hung /v1/models endpoint must not stall the tool.
STATUS_TIMEOUT_SECONDS = 10.0


def _usage_log_prev_path(log_path: str) -> str:
    """Sibling backup path for size-rotated usage logs (single `.prev` generation)."""
    base, ext = os.path.splitext(log_path)
    return f"{base}.prev{ext}"


def _rotate_usage_log_if_over_cap() -> None:
    """Move the active usage log to its single `.prev` backup when it exceeds the cap.

    No-op when `settings.usage_log_max_bytes` is 0 (rotation disabled) or the log does
    not yet exceed the cap; a rotation failure warns and falls back to plain append,
    mirroring the existing write-failure print behavior. Single-writer contract: all
    logging happens in-process, so no locking is needed here.
    """
    cap = settings.usage_log_max_bytes
    if cap <= 0:
        return
    try:
        size = os.path.getsize(settings.usage_log_path)
    except OSError:
        return
    if size <= cap:
        return
    prev_path = _usage_log_prev_path(settings.usage_log_path)
    try:
        os.replace(settings.usage_log_path, prev_path)
    except OSError as e:
        print(f"[server] Failed to rotate usage log: {e}; appending without rotation")


def log_mcp_usage(
    tool_name: str,
    task_type: str,
    duration: float,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    status: str = "success",
    error: str | None = None,
    model: str | None = None,
    reasoning_tokens: int | None = None,
):
    """Log MCP tool usage to a JSONL file.

    `model` and `reasoning_tokens` are additive optional keys written only when
    provided (legacy readers tolerate their absence; readers never fabricate them).
    Before the append, the active log is size-rotated to a single `.prev` backup when
    it exceeds `settings.usage_log_max_bytes`.
    """
    entry = {
        "timestamp": datetime.now().isoformat(),
        "tool": tool_name,
        "task_type": task_type,
        "duration_seconds": round(duration, 3),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "status": status,
        "error": error,
    }
    if model is not None:
        entry["model"] = model
    if reasoning_tokens is not None:
        entry["reasoning_tokens"] = reasoning_tokens
    try:
        _rotate_usage_log_if_over_cap()
        with open(settings.usage_log_path, "a") as f:
            f.write(json.dumps(entry) + "\n")
    except Exception as e:
        # Fallback to printing if logging fails
        print(f"Error writing to log file: {e}")


def resolve_model(passed_model: str | None = None) -> str:
    """Resolve the model name, applying auto-prefixing if needed."""
    model_name = passed_model or settings.model.name

    # Auto-prefix with provider if missing (LiteLLM requirement)
    if "/" not in model_name:
        if "11434" in settings.openai_base_url or "ollama" in settings.openai_base_url.lower():
            # Use openai/ prefix even for Ollama to leverage the /v1 OpenAI-compatible endpoint
            return f"openai/{model_name}"
        elif "1234" in settings.openai_base_url:  # LM Studio default
            return f"openai/{model_name}"

    # If it was explicitly passed as ollama/, convert it to openai/ to avoid
    # LiteLLM's native ollama provider which has issues with the /v1 path.
    if model_name.startswith("ollama/"):
        return f"openai/{model_name[7:]}"

    return model_name


def llm_complete(
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    top_p: float | None = None,
    thinking: bool | None = None,
    timeout_seconds: float | None = None,
) -> tuple[str, dict[str, int]]:
    """Single call site for completions; internal routing on settings.provider.

    Returns (content, usage), where usage holds prompt/completion token counts
    when the provider reports them, otherwise an empty dict. `thinking=None`
    sends no template kwargs, preserving prior behavior for internal callers.

    The deadline resolves per request: explicit `timeout_seconds` wins over the
    server-wide `settings.request_timeout_seconds`. Non-positive or NaN values
    fail closed here with an actionable error before any backend I/O.
    """
    target_model = model or settings.model.name
    temp = temperature if temperature is not None else settings.model.temperature
    top_p = top_p if top_p is not None else settings.model.top_p
    max_tok = max_tokens if max_tokens is not None else settings.model.max_tokens

    resolved_timeout = (
        timeout_seconds if timeout_seconds is not None else settings.request_timeout_seconds
    )
    if math.isnan(resolved_timeout) or resolved_timeout <= 0:
        source = (
            "timeout_seconds" if timeout_seconds is not None else "request_timeout_seconds (config)"
        )
        raise ValueError(f"{source} must be positive and finite, got {resolved_timeout!r}")

    if settings.provider == "direct":
        return _complete_direct(
            messages, target_model, temp, top_p, max_tok, thinking, resolved_timeout
        )
    return _complete_litellm(
        messages, target_model, temp, top_p, max_tok, thinking, resolved_timeout
    )


def _templated_messages(
    prompt: str,
    context: str | None,
    task_type: str | None,
    system_message: str | None,
) -> list[dict[str, Any]]:
    """Render prompts.yaml templating into chat messages.

    Single source of truth for the consolidated templated path (local_complete's
    `context=`/`task_type=` keywords) and its compatibility alias
    (query_local_llm_with_context), so both surfaces issue identical requests. The
    template resolves by task_type, falling back to `general` when unset or unknown;
    an explicit system_message always wins over the template's. User text is rendered
    through `{context}`/`{prompt}` placeholders, with a missing context becoming an
    empty string — quirks of the original query path are preserved intentionally
    (hardening is a Phase 3 decision).
    """
    template_cfg = settings.prompts.get(task_type or "general", settings.prompts["general"])
    sys_msg = system_message or template_cfg.system_message
    return [
        {"role": "system", "content": sys_msg},
        {
            "role": "user",
            "content": template_cfg.user_template.format(context=context or "", prompt=prompt),
        },
    ]


def _complete_direct(
    messages: list[dict[str, Any]],
    model_name: str,
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    thinking: bool | None,
    timeout: float,
) -> tuple[str, dict[str, int]]:
    """OpenAI SDK against an OpenAI-compatible endpoint (provider=direct)."""
    native_kwargs = {
        "model": model_name,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    if top_p is not None:
        native_kwargs["top_p"] = top_p

    # Fail closed: recognized options go through extra_body unless they are
    # already forwarded as a first-class parameter (then silently skipped);
    # unrecognized ones are dropped and warned about (never silently honored).
    extra_body = {}
    unrecognized = []
    for key, value in settings.model.custom_options.items():
        if key not in OPENAI_COMPATIBLE_PARAMS:
            unrecognized.append(key)
        elif key not in native_kwargs:
            extra_body[key] = value

    if unrecognized:
        print(
            f"[server] provider='direct': dropping unrecognized custom_options "
            f"{', '.join(sorted(unrecognized))}; switch providers or remove these keys."
        )

    if thinking is not None:
        # Per-request reasoning toggle (verified against Unsloth Studio; the server
        # default is thinking-on and reasoning is billed against max_tokens first).
        extra_body["chat_template_kwargs"] = {"enable_thinking": thinking}

    # max_retries=0: the SDK retries APITimeoutError twice by default, which would
    # stall ~3x the resolved cap before erroring — and timeouts don't cancel
    # server-side work, so retries re-queue behind the busy inference slot.
    response = OpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=timeout,
        max_retries=0,
    ).chat.completions.create(
        **native_kwargs,
        extra_body=extra_body if extra_body else None,
    )
    return _extract_result(response)


def _complete_litellm(
    messages: list[dict[str, Any]],
    model_name: str,
    temperature: float,
    top_p: float | None,
    max_tokens: int,
    thinking: bool | None,
    timeout: float,
) -> tuple[str, dict[str, int]]:
    """LiteLLM router path (provider=litellm), forwarding custom_options as before."""
    if thinking is not None:
        print(
            f"[server] provider='litellm': ignoring 'thinking'={thinking}; "
            "per-request thinking control requires provider='direct'."
        )

    completion_args = {
        "model": resolve_model(model_name),
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        **settings.model.custom_options,
    }
    if top_p is not None:
        completion_args["top_p"] = top_p

    # Set last so the resolved deadline wins over any timeout/request_timeout/
    # max_retries entries spread from custom_options above; max_retries=0 mirrors
    # the direct path so a timed-out call cannot amplify ~3x before erroring.
    completion_args["timeout"] = timeout
    completion_args["max_retries"] = 0

    response = litellm.completion(**completion_args)
    return _extract_result(response)


# Tag families documented in the repo (ARCH.md example + NOTES.md probe): reasoning
# delimiters seen across inference backends. Keep narrow and fully anchored.
_REASONING_TAG_NAMES = ("think", "thinking")


class ReasoningTagResidueError(ValueError):
    """Raised when orphaned reasoning-tag delimiters survive tag stripping."""


def strip_reasoning_tags(text: str) -> str:
    """Remove inline reasoning-tag wrappers from completion output.

    Narrow defensive code for backends that leak reasoning as inline tags (DeepSeek,
    vLLM/LM Studio/Ollama builds). This deployment exposes reasoning only in a
    separate message field, so this is normally a no-op; it is pinned by tests and
    must stay anchored to complete delimiters of known families — never generic
    '<...>' stripping that could delete legitimate markup or code.

    Delimiters match with the optional slash on either side of the name
    (`< think>`, `< /think >`, `</thinking>`), covering both template conventions
    seen across backends. Balanced blocks are stripped together; any leftover
    orphaned delimiter is residue: raise instead of returning questionable output
    (fail-closed), since a truncated thinking block must not reach the caller as prose.
    """
    for name in _REASONING_TAG_NAMES:
        balanced = re.compile(rf"(?i)<\s*/?\s*{name}\s*>.*?<\s*/?\s*\s*{name}\s*>")
        text = balanced.sub("", text)

    for name in _REASONING_TAG_NAMES:
        match = re.search(rf"(?i)<\s*/?\s*{name}\s*>", text)
        if match is not None:
            raise ReasoningTagResidueError(
                f"orphaned reasoning-tag delimiter '{match.group(0)}' in local-llm "
                f"output after tag stripping; refusing to return suspicious content"
            )
    return text


class FileAccessError(ValueError):
    """Raised when a path passed to read_and_concatenate cannot be read safely."""


# Fail-closed size guard for file reads: MIN_CHARS_PER_TOKEN translates byte sizes into
# a conservative upper bound on tokens. UTF-8 bytes >= characters, and BPE tokenizers
# average ~3-4 chars/token on code/English, so dividing by 2 overestimates tokens — the
# fail-closed direction: near boundaries over-reject rather than ever under-count.
MIN_CHARS_PER_TOKEN = 2


class ContextBudgetExceededError(FileAccessError):
    """Raised when a read_and_concatenate selection exceeds the configured context budget."""


class OutputWriteError(ValueError):
    """Raised when a path passed to write_output cannot be written safely."""


def _estimate_file_tokens(path: str, byte_size: int) -> int:
    """Conservative token estimate for one file's contribution to a read request."""
    banner_bytes = len(f"=== {path} ===\n".encode())
    return (byte_size + banner_bytes + MIN_CHARS_PER_TOKEN - 1) // MIN_CHARS_PER_TOKEN


def read_and_concatenate(file_paths: list[str]) -> str:
    """Read the given files and return their text as one concatenated string.

    Sandbox policy (ARCH.md fail-closed enforcement #2): the allowed set is exactly
    the paths passed in this call; no project-root confinement applies. Every path is
    validated before any byte is read, and all validation failures are collected and
    reported at once in a single actionable error naming each offending path with its
    reason (missing/not-found or non-regular-file). Symlinks are resolved to targets:
    a symlink to a regular file reads that target; a symlink to a directory fails the
    regular-file check. Decoding is strict UTF-8 and fail-closed: binary or non-UTF-8
    content raises FileAccessError rather than being silently replaced.

    Size guard (fail-closed, Phase 2 MVP): before any byte is read, each file's size is
    estimated as bytes / MIN_CHARS_PER_TOKEN plus the one-line banner overhead, and the
    total across all files in this call is compared against settings.model.max_context_tokens
    (config knob). A selection exceeding the budget raises ContextBudgetExceededError — a
    FileAccessError subclass with its own reason — naming the budget, estimated total, per-file
    sizes, and mitigation; no truncation or chunking happens here (Phase 4 items).

    Output format (fixed, documented here so sugar tools can rely on it): each file is
    preceded by a one-line banner `=== <path> ===` using the path string exactly as
    passed to this function, files are separated by a blank line, and caller ordering is
    preserved. Single-file input still gets its banner; empty files are allowed (banner
    with no body); an empty input list returns "" as a documented no-op.
    """
    if not file_paths:
        return ""

    problems = []
    for path in file_paths:
        resolved = os.path.realpath(path)
        if not os.path.exists(resolved):
            problems.append(f"'{path}': not found")
        elif not os.path.isfile(resolved):
            problems.append(f"'{path}': not a regular file")

    if problems:
        raise FileAccessError("cannot read files for concatenation:\n" + "\n".join(problems))

    budget = settings.model.max_context_tokens
    per_file_sizes = []
    estimated_total = 0
    for path in file_paths:
        resolved = os.path.realpath(path)
        byte_size = os.stat(resolved).st_size
        estimated = _estimate_file_tokens(path, byte_size)
        per_file_sizes.append((path, byte_size, estimated))
        estimated_total += estimated

    if estimated_total > budget:
        breakdown = "\n".join(
            f"  '{path}': {byte_size:,} bytes (~{estimated:,} tokens)"
            for path, byte_size, estimated in per_file_sizes
        )
        raise ContextBudgetExceededError(
            "cannot read files for concatenation: selection exceeds context budget of "
            f"{budget:,} tokens (estimated {estimated_total:,}, over by "
            f"{estimated_total - budget:,}):\n{breakdown}\n"
            "mitigation: reduce the file selection; chunking support is planned."
        )

    parts = []
    for path in file_paths:
        try:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        except UnicodeDecodeError as e:
            raise FileAccessError(
                f"non-UTF-8 (binary) content in '{path}'; refusing to decode with "
                f"replacement characters ({e})"
            ) from e
        parts.append(f"=== {path} ===\n{content}")

    return "\n\n".join(parts)


def write_output(content: str, output_path: str) -> None:
    """Write completion text verbatim to output_path; refuse fail-closed before touching disk.

    Sandbox policy (ARCH.md fail-closed enforcement #2): the allowed set is exactly the one
    path passed in this call; no project-root confinement applies and no other path is ever
    opened. Validation runs before any I/O: an existing target is classified and rejected —
    a directory fails as "not a regular file", any symlink (dangling or not) is refused so
    nothing is ever written through links, and any existing regular file fails closed as
    "already exists" (overwrite policy is refuse, never silent clobber). Non-existent paths
    proceed; missing parent directories are auto-created, with an actionable error if an
    existing intermediate component is not a directory.

    The write uses O_EXCL creation so the exclusive create is the authoritative refuse-if-exists
    guard against a race between validation and open. Empty content is written verbatim here:
    the non-empty rule lives at tool level (`local_complete`), not in this helper. It returns None
    because nothing about a file needs to travel back into context; callers report confirmations
    themselves from what they passed in, so no file state crosses the call boundary.
    """
    if os.path.islink(output_path):
        raise OutputWriteError(
            f"'{output_path}': target is a symlink; refusing to write through links"
        )

    resolved = os.path.realpath(output_path)
    if os.path.exists(resolved):
        if not os.path.isfile(resolved):
            raise OutputWriteError(f"'{output_path}': exists but is not a regular file")
        raise OutputWriteError(f"'{output_path}': already exists; refusing to overwrite")

    ancestor = os.path.dirname(os.path.abspath(output_path))
    while ancestor:
        if os.path.exists(ancestor):
            if not os.path.isdir(ancestor):
                raise OutputWriteError(
                    f"cannot write to '{output_path}': path component "
                    f"'{ancestor}' exists but is not a directory"
                )
            break
        ancestor = os.path.dirname(ancestor)

    try:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)) or ".", exist_ok=True)
    except OSError as e:
        raise OutputWriteError(f"cannot create directories for '{output_path}': {e}") from e

    try:
        with open(output_path, "x", encoding="utf-8") as f:
            f.write(content)
    except FileExistsError as e:  # raced past pre-check; O_EXCL is the authoritative guard
        raise OutputWriteError(f"'{output_path}': already exists; refusing to overwrite") from e
    except OSError as e:  # disk-full, permissions, etc.
        raise OutputWriteError(f"cannot write to '{output_path}': {e}") from e


def _extract_result(response) -> tuple[str, dict[str, int]]:
    """Normalize a completion response into (content, usage_dict).

    `reasoning_tokens` is captured only when the backend actually reports it under
    `usage.completion_tokens_details` — never fabricated where details are absent.
    """
    usage = getattr(response, "usage", None)
    usage_dict = {}
    if usage is not None:
        usage_dict["prompt_tokens"] = getattr(usage, "prompt_tokens", 0) or 0
        usage_dict["completion_tokens"] = getattr(usage, "completion_tokens", 0) or 0
        details = getattr(usage, "completion_tokens_details", None)
        if details is not None:
            reported = getattr(details, "reasoning_tokens", None)
            if isinstance(reported, int) and not isinstance(reported, bool):
                usage_dict["reasoning_tokens"] = reported

    # reasoning_content (hidden deliberation on thinking-enabled responses) is never
    # read here: extraction stays content-only so hidden reasoning cannot reach the
    # caller even when the server emits it.
    content = response.choices[0].message.content
    if isinstance(content, str):
        content = strip_reasoning_tags(content)
    return content, usage_dict


@mcp.tool()
def local_complete(
    prompt: str,
    system_message: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
    model: str | None = None,
    thinking: bool = False,
    output_path: str | None = None,
    timeout_seconds: float | None = None,
    context: str | None = None,
    task_type: str | None = None,
) -> str:
    """Raw single-shot completion against the local LLM (passthrough with defaults).

    Send `prompt` plus an optional system message and return the reply. Reasoning is
    off by default: this deployment thinks even when the sampling profile says
    otherwise, so enabling it would burn reasoning tokens against max_tokens first
    and can push step-by-step prose into the visible content. Only set
    thinking=True for tasks that benefit from deliberation; the resulting visible
    steps are expected under that choice. An empty or whitespace-only reply is a
    failure (likely a reasoning budget consuming all of max_tokens), returned as an
    actionable error rather than partial success.

    Pass `output_path` to have the completed text written verbatim to that file
    instead of being returned into context; missing parent directories are created,
    and any existing target is refused (never overwritten). The reply is then only a
    confirmation naming the character count and path — never the raw completion — so
    nothing bloats context. No file is ever created when the completion failed or was
    empty. Sugar tools reuse this contract in Phase 3.

    Passing `context=` or `task_type=` opts into prompts.yaml templating: the matching
    template's system message (unless overridden by `system_message`) and its user
    template with `{context}`/`{prompt}` placeholders are rendered, then the same
    sampling/output/timeout controls still apply. A missing `task_type` resolves the
    `general` template; unknown types fall back to it silently. Prompt-only calls — no
    `context` and no `task_type` — behave exactly as before. Templated completion was
    consolidated from the former `query_local_llm_with_context`, which remains a thin
    backward-compatible alias for existing client configurations.

    Timeouts are bounded per request: unless `timeout_seconds` overrides them, calls
    get `request_timeout_seconds` from config (default 55 seconds). Exceeding the
    deadline surfaces as an actionable error instead of stalling past Kilo's MCP
    client limit.
    """
    start_time = time.time()
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = None
    # Pure resolution (no I/O): recorded on success and error entries alike.
    resolved_model = resolve_model(model)

    try:
        if context is not None or task_type is not None:
            messages = _templated_messages(prompt, context, task_type, system_message)
        else:
            sys_msg = system_message or settings.prompts["general"].system_message
            messages = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": prompt},
            ]

        content, usage = llm_complete(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            thinking=thinking,
            timeout_seconds=timeout_seconds,
        )

        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        reasoning_tokens = usage.get("reasoning_tokens")

        if not content or not content.strip():
            duration = time.time() - start_time
            log_mcp_usage(
                "local_complete",
                task_type or "general",
                duration,
                prompt_tokens,
                completion_tokens,
                status="error",
                error="empty content",
                model=resolved_model,
                reasoning_tokens=reasoning_tokens,
            )
            return (
                f"Error querying local LLM: '{model or settings.model.name}' returned "
                "no content; thinking can consume the entire max_tokens budget before "
                "any answer is produced. Retry with a larger max_tokens."
            )

        duration = time.time() - start_time

        if output_path is not None:
            try:
                write_output(content, output_path)
            except OutputWriteError as e:
                log_mcp_usage(
                    "local_complete",
                    task_type or "general",
                    duration,
                    prompt_tokens,
                    completion_tokens,
                    status="error",
                    error=str(e),
                    model=resolved_model,
                    reasoning_tokens=reasoning_tokens,
                )
                return f"Error writing output to '{output_path}': {str(e)}"
            log_mcp_usage(
                "local_complete",
                task_type or "general",
                duration,
                prompt_tokens,
                completion_tokens,
                model=resolved_model,
                reasoning_tokens=reasoning_tokens,
            )
            return f"Wrote {len(content)} characters to '{output_path}'"

        log_mcp_usage(
            "local_complete",
            task_type or "general",
            duration,
            prompt_tokens,
            completion_tokens,
            model=resolved_model,
            reasoning_tokens=reasoning_tokens,
        )

        return content

    except Exception as e:
        duration = time.time() - start_time
        log_mcp_usage(
            "local_complete",
            task_type or "general",
            duration,
            status="error",
            error=str(e),
            model=resolved_model,
            reasoning_tokens=reasoning_tokens,
        )
        return f"Error querying local LLM: {str(e)}"


@mcp.tool()
def query_local_llm_with_context(
    prompt: str,
    context: str,
    task_type: str = "general",
    system_message: str | None = None,
    model: str | None = None,
    thinking: bool = False,
    timeout_seconds: float | None = None,
) -> str:
    """Compatibility alias for templated completion via `local_complete`.

    The consolidated entry point is `local_complete(prompt, context=...,
    task_type=...)`: the same prompts.yaml rendering plus every sampling/output/
    timeout control of the raw tool. This wrapper stays a thin backward-compatible
    surface so existing client configurations work untouched; prefer the consolidated
    form for new calls. Use `task_type` to select a prompts.yaml entry (e.g.
    "code_review"); unknown types silently fall back to the general template. Usage is
    logged under this tool's own name, and failures are wrapped with this prefix.
    Reasoning is off by default; only set thinking=True for tasks that benefit from
    deliberation. Timeouts are bounded per request: unless `timeout_seconds` overrides
    them, calls get `request_timeout_seconds` from config (default 55 seconds).
    Exceeding the deadline surfaces as an actionable error instead of stalling past
    Kilo's MCP client limit.
    """
    start_time = time.time()
    prompt_tokens = 0
    completion_tokens = 0
    reasoning_tokens = None
    # Pure resolution (no I/O): recorded on success and error entries alike.
    resolved_model = resolve_model(model)

    try:
        messages = _templated_messages(prompt, context, task_type, system_message)

        content, usage = llm_complete(messages, thinking=thinking, timeout_seconds=timeout_seconds)

        prompt_tokens = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        reasoning_tokens = usage.get("reasoning_tokens")

        duration = time.time() - start_time
        log_mcp_usage(
            "query_local_llm_with_context",
            task_type,
            duration,
            prompt_tokens,
            completion_tokens,
            model=resolved_model,
            reasoning_tokens=reasoning_tokens,
        )

        return content

    except Exception as e:
        duration = time.time() - start_time
        log_mcp_usage(
            "query_local_llm_with_context",
            task_type,
            duration,
            status="error",
            error=str(e),
            model=resolved_model,
            reasoning_tokens=reasoning_tokens,
        )
        return f"Error querying local LLM with context: {str(e)}"


@mcp.tool()
def local_summarize(
    text: str | None = None,
    file_paths: list[str] | None = None,
    style: str | None = None,
    max_length: int | None = None,
    output_path: str | None = None,
    thinking: bool = False,
    timeout_seconds: float | None = None,
) -> str:
    """Condense inline text or files into a summary without reading content into context.

    Provide exactly one of `text=` (inline text to summarize) or `file_paths=` (paths read
    server-side via the shared fail-closed file-read contract). Both set is an actionable
    error; neither is an actionable error. No auto-detection decides which path applies, and
    blank or whitespace-only input does not count as provided.
    File selection is passed through with its `=== path ===` banners intact, so multi-file
    summaries keep per-file attribution; missing, non-regular, binary, or over-budget files
    surface as the underlying read errors before any completion is attempted.

    `style` selects a prompts.yaml template (task type): "brief", "detailed" (default),
    "bullet_points", or "executive". Unknown styles are an actionable error listing the
    valid ones — never silently falls back to the general template. `max_length` is a word
    budget rendered into the request as prompt-level guidance only ("in at most N words or
    fewer"); sampling parameters are untouched, and hard token enforcement is planned
    separately.

    Pass `output_path` to have the summary written verbatim to that file instead of being
    returned (reuses `local_complete`'s write contract: confirmation-only reply, existing
    targets refused, no file on failure). Thinking is off by default; set `thinking=True`
    only for summaries that benefit from deliberation. Per-request deadline via
    `timeout_seconds`, otherwise config's `request_timeout_seconds` applies. Summaries of
    whitespace-only text or of an all-empty file selection (no content beyond its
    `=== path ===` banners) are rejected before any completion attempt — there is nothing
    to summarize in either case.

    Delegated calls are logged under tool=local_complete with task_type=summarize_<style>,
    so sugar usage stays visible in stats via the task dimension. Pre-delegation validation
    and file-read failures return actionable errors without completing or logging, mirroring
    local_status's non-billable treatment.
    """
    valid_styles = ("brief", "detailed", "bullet_points", "executive")
    resolved_style = style if style is not None else "detailed"

    files_given = bool(file_paths)
    text_given = bool(text and text.strip())

    if text_given and files_given:
        return (
            "Provide exactly one of text= or file_paths=, not both; both were given. "
            "text= is for inline content to summarize, file_paths= for paths read server-side."
        )

    if not text_given and not files_given:
        return (
            "Provide exactly one of text= (inline text to summarize) or file_paths= "
            "(list of paths to summarize)."
        )

    if style is not None and resolved_style not in valid_styles:
        return f"Unknown style '{style}'; valid styles are: {', '.join(valid_styles)}."

    if max_length is not None:
        if not isinstance(max_length, int) or isinstance(max_length, bool):
            return f"max_length must be a positive integer, got {max_length!r}"
        if max_length <= 0:
            return f"max_length must be positive, got {max_length}"

    if files_given:
        try:
            source_text = read_and_concatenate(file_paths)
        except (FileAccessError, OSError) as e:
            return f"Cannot summarize the requested files:\n{e}"

        banner_lines = {f"=== {path} ===" for path in file_paths}
        content_lines = [
            line for line in source_text.splitlines() if line not in banner_lines and line.strip()
        ]
        if not content_lines:
            return (
                "The file selection contains no text to summarize; every selected file is "
                "empty or whitespace-only."
            )
    else:
        source_text = text

    instruction = "Summarize the following content."
    if max_length is not None:
        instruction = f"Summarize the following content in at most {max_length} words or fewer."

    return local_complete(
        prompt=instruction,
        context=source_text,
        task_type=f"summarize_{resolved_style}",
        thinking=thinking,
        timeout_seconds=timeout_seconds,
        output_path=output_path,
    )


class ExtractFormat(StrEnum):
    """Allowed output formats for local_extract's structured extraction requests."""

    JSON = "json"
    YAML = "yaml"
    MARKDOWN_TABLE = "markdown_table"


@mcp.tool()
def local_extract(
    text: str | None = None,
    file_paths: list[str] | None = None,
    fields: list[str] | None = None,
    output_format: ExtractFormat | None = None,
    thinking: bool = False,
    timeout_seconds: float | None = None,
    output_path: str | None = None,
) -> str:
    """Extract requested fields from inline text or files as structured output.

    Provide exactly one of `text=` (inline content to extract from) or `file_paths=` (paths read
    server-side via the shared fail-closed file-read contract). Both set is an actionable error;
    neither is an actionable error. No auto-detection decides which path applies, and blank or
    whitespace-only input does not count as provided. File selection is passed through with its
    `=== path ===` banners intact, so multi-file extractions keep per-file attribution; missing,
    non-regular, binary, or over-budget files surface as the underlying read errors before any
    completion is attempted.

    `fields=` lists the field names to extract (each rendered as a `- <field>` line in the
    request); it is required — missing/empty list → actionable error naming the parameter. Every
    entry must be a non-empty string after stripping and free of control characters (tab, newline,
    carriage return); offending entries are rejected together with an actionable listing. Leading
    and trailing whitespace is stripped for rendering only; order preserved, no silent dedup.
    `output_format` is optional and defaults to "json" (most machine-consumable); it is typed as
    the `ExtractFormat` string enum ("json", "yaml", "markdown_table") and accepts either an enum
    member or its value. Unknown or invalid values are an actionable error listing the valid ones —
    never a silent fallback to the general template.

    Output is raw passthrough like summarize: no format-specific validation, only local_complete's
    standard failure handling (empty-output fail-closed + reasoning-tag stripping). The leader
    model reviews extraction results. Format guidance lives in the request as prompt-level text
    only — sampling/config untouched.

    Pass `output_path` to have the extraction written verbatim to that file instead of being
    returned (reuses `local_complete`'s write contract: confirmation-only reply, existing targets
    refused, no file on failure). Thinking is off by default; set `thinking=True` only for
    extractions that benefit from deliberation. Per-request deadline via `timeout_seconds`,
    otherwise config's `request_timeout_seconds` applies. Extractions of whitespace-only text or
    an all-empty file selection (no content beyond the `=== path ===` banners) are rejected before
    any completion attempt — there is nothing to extract in either case.

    Delegated calls are logged under tool=local_complete with task_type=extract, so sugar usage
    stays visible in stats via the task dimension. Pre-delegation validation and file-read errors
    return actionable errors without completing or logging, mirroring local_status's non-billable
    treatment.
    """
    format_directives = {
        ExtractFormat.JSON: "Return the result as JSON.",
        ExtractFormat.YAML: "Return the result as YAML.",
        ExtractFormat.MARKDOWN_TABLE: "Return the result as a markdown table.",
    }

    files_given = bool(file_paths)
    text_given = bool(text and text.strip())

    if text_given and files_given:
        return (
            "Provide exactly one of text= or file_paths=, not both; both were given. "
            "text= is for inline content to extract from, file_paths= for paths read server-side."
        )

    if not text_given and not files_given:
        return (
            "Provide exactly one of text= (inline text to extract from) or file_paths= "
            "(list of paths to extract from)."
        )

    if not isinstance(fields, list) or not fields:
        return (
            "fields= is required: provide a non-empty list of field names to extract from the "
            "source content."
        )

    invalid_entries = [
        entry
        for entry in fields
        if not isinstance(entry, str) or not entry.strip() or any(ch in entry for ch in "\t\n\r")
    ]
    if invalid_entries:
        rendered = ", ".join(repr(entry) for entry in invalid_entries)
        return (
            f"Every entry in fields= must be a non-empty string without control characters; "
            f"rejected entries: {rendered}."
        )

    if output_format is None:
        resolved_format = ExtractFormat.JSON
    else:
        try:
            resolved_format = ExtractFormat(output_format)
        except ValueError:
            return (
                f"Invalid output_format '{output_format}'; it must be a string in the whitelist "
                f"{', '.join(member.value for member in ExtractFormat)}."
            )

    if files_given:
        try:
            source_text = read_and_concatenate(file_paths)
        except (FileAccessError, OSError) as e:
            return f"Cannot extract the requested fields from these files:\n{e}"

        banner_lines = {f"=== {path} ===" for path in file_paths}
        content_lines = [
            line for line in source_text.splitlines() if line not in banner_lines and line.strip()
        ]
        if not content_lines:
            return (
                "The file selection contains no text to extract; every selected file is empty or "
                "whitespace-only."
            )
    else:
        source_text = text

    fields_block = "\n".join(f"- {field.strip()}" for field in fields)
    instruction = (
        f"Extract the following fields from the content below:\n{fields_block}\n\n"
        f"{format_directives[resolved_format]}"
    )

    return local_complete(
        prompt=instruction,
        context=source_text,
        task_type="extract",
        thinking=thinking,
        timeout_seconds=timeout_seconds,
        output_path=output_path,
    )


@mcp.tool()
def local_transform(
    text: str | None = None,
    file_paths: list[str] | None = None,
    instruction: str | None = None,
    thinking: bool = False,
    timeout_seconds: float | None = None,
    output_path: str | None = None,
) -> str:
    """Apply a single-step transformation to inline text or files.

    Provide exactly one of `text=` (inline content to transform) or `file_paths=` (paths read
    server-side via the shared fail-closed file-read contract). Both set is an actionable error;
    neither is an actionable error. No auto-detection decides which path applies, and blank or
    whitespace-only input does not count as provided. File selection is passed through with its
    `=== path ===` banners intact, so multi-file transformations keep per-file attribution; missing,
    non-regular, binary, or over-budget files surface as the underlying read errors before any
    completion is attempted.

    `instruction` is required and describes the transformation (e.g. "Convert to JSON"). Missing or
    whitespace-only → actionable error naming the parameter. It is free-form text rendered verbatim
    into the request after stripping; there are no per-entry content constraints because it renders
    as a single prompt slot, not as list items — braces and backslashes inside it arrive as
    already-substituted format values, never through another rendering pass. Variance lives entirely
    in the caller's instruction: all calls share the one `transform` template (system message +
    Context/Task user frame). No output-format selection here; output is raw passthrough with only
    local_complete's standard failure handling.

    Pass `output_path` to have the transformed result written verbatim to that file instead of being
    returned (reuses `local_complete`'s write contract: confirmation-only reply, existing targets
    refused, no file on failure). Thinking is off by default; set `thinking=True` only for tasks
    that benefit from deliberation. Per-request deadline via `timeout_seconds`, otherwise config's
    `request_timeout_seconds` applies. Transformations of whitespace-only text or an all-empty file
    selection (no content beyond the `=== path ===` banners) are rejected before any completion
    attempt — there is nothing to transform in either case.

    Delegated calls are logged under tool=local_complete with task_type=transform, so sugar usage
    stays visible in stats via the task dimension. Pre-delegation validation and file-read errors
    return actionable errors without completing or logging, mirroring local_status's non-billable
    treatment.
    """
    files_given = bool(file_paths)
    text_given = bool(text and text.strip())

    if text_given and files_given:
        return (
            "Provide exactly one of text= or file_paths=, not both; both were given. "
            "text= is for inline content to transform, file_paths= for paths read server-side."
        )

    if not text_given and not files_given:
        return (
            "Provide exactly one of text= (inline text to transform) or file_paths= "
            "(list of paths to transform)."
        )

    if not isinstance(instruction, str) or not instruction.strip():
        return (
            "instruction= is required: provide a non-empty instruction describing "
            "the transformation."
        )

    if files_given:
        try:
            source_text = read_and_concatenate(file_paths)
        except (FileAccessError, OSError) as e:
            return f"Cannot transform the requested files:\n{e}"

        banner_lines = {f"=== {path} ===" for path in file_paths}
        content_lines = [
            line for line in source_text.splitlines() if line not in banner_lines and line.strip()
        ]
        if not content_lines:
            return (
                "The file selection contains no text to transform; every selected file is empty or "
                "whitespace-only."
            )
    else:
        source_text = text

    return local_complete(
        prompt=instruction.strip(),
        context=source_text,
        task_type="transform",
        thinking=thinking,
        timeout_seconds=timeout_seconds,
        output_path=output_path,
    )


@mcp.tool()
def get_local_llm_usage_stats() -> str:
    """Retrieve and summarize usage statistics for the local LLM MCP server.

    Aggregates the active usage log plus its `.prev` size-rotation backup when both
    exist, so history isn't silently split across generations. Non-billable: like
    local_status, this never writes a usage entry of its own. Token totals count
    successful entries only and malformed JSONL lines are skipped; the per-model
    section is omitted when no entry carries a model, and reasoning tokens are
    reported only when at least one success actually reported them.
    """
    prev_path = _usage_log_prev_path(settings.usage_log_path)
    log_files = [path for path in (settings.usage_log_path, prev_path) if os.path.exists(path)]
    if not log_files:
        return "No usage data found yet."

    stats = {
        "total_requests": 0,
        "successful_requests": 0,
        "failed_requests": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_reasoning_tokens": 0,
        "reasoning_reported": False,
        "total_duration": 0.0,
        "tool_usage": {},
        "task_usage": {},
        "model_usage": {},
    }

    try:
        for log_path in log_files:
            try:
                with open(log_path) as f:
                    for line in f:
                        try:
                            entry = json.loads(line)
                        except json.JSONDecodeError:
                            continue
                        stats["total_requests"] += 1
                        if entry.get("status") == "success":
                            stats["successful_requests"] += 1
                            stats["total_prompt_tokens"] += entry.get("prompt_tokens", 0)
                            stats["total_completion_tokens"] += entry.get("completion_tokens", 0)
                            reasoning = entry.get("reasoning_tokens")
                            if reasoning is not None:
                                stats["reasoning_reported"] = True
                                stats["total_reasoning_tokens"] += reasoning
                            stats["total_duration"] += entry.get("duration_seconds", 0.0)

                            tool = entry.get("tool", "unknown")
                            stats["tool_usage"][tool] = stats["tool_usage"].get(tool, 0) + 1
                            task = entry.get("task_type", "unknown")
                            stats["task_usage"][task] = stats["task_usage"].get(task, 0) + 1
                        else:
                            stats["failed_requests"] += 1

                        # Per-model counts every recorded request: error entries carry
                        # the model too (D2), and D4 shows the section when any entry
                        # has one. Token math above stays success-only; tool/task
                        # sections keep their original success-only meaning.
                        model = entry.get("model")
                        if model:
                            stats["model_usage"][model] = stats["model_usage"].get(model, 0) + 1
            except OSError:
                # An unreadable generation (permissions, vanished mid-scan) is skipped
                # rather than failing the whole report when another file still reads.
                continue

        if stats["successful_requests"] == 0:
            return (
                f"Usage Log Summary:\n"
                f"Total Requests: {stats['total_requests']}\n"
                f"Successful: 0\n"
                f"Failed: {stats['failed_requests']}"
            )

        avg_duration = stats["total_duration"] / stats["successful_requests"]
        total_tokens = stats["total_prompt_tokens"] + stats["total_completion_tokens"]

        success_rate = stats["successful_requests"] / stats["total_requests"] * 100
        summary = [
            "### Local LLM Usage Summary",
            f"- **Total Requests**: {stats['total_requests']}",
            f"- **Success Rate**: {success_rate:.1f}%",
            f"- **Total Tokens**: {total_tokens:,} "
            f"({stats['total_prompt_tokens']:,} prompt, "
            f"{stats['total_completion_tokens']:,} completion)",
        ]
        if stats["reasoning_reported"] and stats["total_completion_tokens"] > 0:
            reasoning_share = (
                stats["total_reasoning_tokens"] / stats["total_completion_tokens"] * 100
            )
            summary.append(
                f"- **Reasoning Tokens**: {stats['total_reasoning_tokens']:,} "
                f"({reasoning_share:.1f}% of completion tokens)"
            )
        summary.extend(
            [
                f"- **Avg Duration**: {avg_duration:.2f}s",
                "\n#### Usage by Tool:",
            ]
        )
        for tool, count in stats["tool_usage"].items():
            summary.append(f"- {tool}: {count}")
        summary.append("\n#### Usage by Task Type:")
        for task, count in stats["task_usage"].items():
            summary.append(f"- {task}: {count}")
        if stats["model_usage"]:
            summary.append("\n#### Usage by Model:")
            for model_name, count in stats["model_usage"].items():
                summary.append(f"- {model_name}: {count}")
        return "\n".join(summary)
    except Exception as e:
        return f"Error reading usage stats: {str(e)}"


# --- Health/status probe (local_status tool) ---------------------------------------


def _build_status_client():
    """OpenAI client for the read-only /v1/models status probe."""
    return OpenAI(
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=STATUS_TIMEOUT_SECONDS,
    )


def _probe_models(client):
    """Probe /v1/models; returns (served_ids, latency_s). Exceptions propagate."""
    start = time.monotonic()
    listing = client.models.list()
    latency_s = time.monotonic() - start
    data = getattr(listing, "data", None) or []
    served_ids = [m.id for m in data if getattr(m, "id", None)]
    return served_ids, latency_s


def _classify_failure(exc: Exception) -> str:
    """Map a probe failure to an actionable DOWN message; fail closed, never silent success."""
    base_url = settings.openai_base_url
    if isinstance(exc, (APITimeoutError, TimeoutError)):
        return (
            f"timed out after {STATUS_TIMEOUT_SECONDS:g}s — endpoint slow or "
            f"unresponsive at {base_url}"
        )
    if isinstance(exc, (APIConnectionError, ConnectionRefusedError, OSError)):
        return f"connection refused or unreachable at {base_url} — is Unsloth Studio running?"
    if isinstance(exc, AuthenticationError):
        return "auth failed (HTTP 401) — check OPENAI_API_KEY in .env"
    if isinstance(exc, PermissionDeniedError):
        return "auth failed (HTTP 403) — check OPENAI_API_KEY in .env"
    if isinstance(exc, NotFoundError):
        return f"endpoint returned 404 at {base_url} — wrong path/port?"
    return f"status probe failed ({type(exc).__name__}: {exc}) at {base_url}"


def _model_matches_served(configured_model: str, served_ids: list[str]) -> tuple[bool, str | None]:
    """Match the configured default model against served IDs; returns (matched, closest_id).

    A served ID matches when it equals the configured name as-is or without its quant-tag
    suffix (after stripping any `openai/` provider prefix), or is a prefix of that bare base:
    the server echoes model IDs without quant tags, so exact-string matching false-negatives.
    On mismatch, closest_id is the served ID with the highest similarity ratio to the base
    (stable tie-break: first in listing order); None when no IDs were served at all.
    """
    if not served_ids:
        return False, None

    stripped = configured_model.removeprefix("openai/")
    base = stripped.split(":", 1)[0]
    candidates = {stripped}
    if base != stripped:
        candidates.add(base)

    if any(served_id in candidates or base.startswith(served_id) for served_id in served_ids):
        return True, None

    closest = max(
        served_ids, key=lambda served_id: difflib.SequenceMatcher(None, base, served_id).ratio()
    )
    return False, closest


@mcp.tool()
def local_status() -> str:
    """Check local LLM server health and list the models it serves.

    Diagnostic, non-billable probe of the OpenAI-compatible /v1/models endpoint (auth via
    OPENAI_API_KEY). It runs no generation, writes no output files, and is not logged to
    the usage journal; a failure returns an actionable DOWN message instead of any partial
    result. The match line compares the configured default model against what the server
    actually serves (quant tags may be dropped in served IDs).
    """
    try:
        client = _build_status_client()
        served_ids, latency_s = _probe_models(client)
    except Exception as exc:
        return f"Status: DOWN — {_classify_failure(exc)}"

    configured_model = settings.model.name
    matched, closest_id = _model_matches_served(configured_model, served_ids)
    match_line = "MATCH" if matched else f"NO-MATCH (closest: {closest_id or 'none'})"

    lines = [
        f"Status: OK (reachable in {latency_s:.2f}s)",
        f"Endpoint: {settings.openai_base_url}",
        f"Provider: {settings.provider}",
        "",
        f"Served models ({len(served_ids)}):",
    ]
    if served_ids:
        lines.extend(f"  - {served_id}" for served_id in served_ids)
    else:
        lines.append("  (none)")
    lines.extend(["", f"Configured default model: {configured_model} — {match_line}"])
    return "\n".join(lines)


if __name__ == "__main__":
    mcp.run()
