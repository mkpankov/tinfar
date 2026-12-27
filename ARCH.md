# Local LLM Offloading Architecture

## Setup Overview

**Host**: Unsloth Studio (local inference server)  
**Client**: Kilo Code in VSCode (with frontier model as orchestrator)

## Why This Exists

Kilo Code's custom agents still inherit the harness system prompt, permissions, and global rules. Running a small local model inside another agent harness adds unnecessary tool schemas and context injections that waste VRAM and confuse small models.

The solution: **a file-aware passthrough MCP server** that lets the main model act as a context router while delegating mechanical tasks to a local SLM.

## Core Principle

The architecture follows a clean routing pattern: the main model (Kilo Code + Frontier) uses grep/glob to identify relevant files, then calls MCP tools with file paths instead of pasting content into context. The MCP server reads those files off disk, sends them as a single-shot request to Unsloth Studio, strips reasoning tags, and returns results — optionally writing output directly to disk if requested. The main model reviews the returned output and synthesizes the final response without ever seeing raw file contents in its own context window.

## Document Policy

**No code snippets appear in this document.** ARCH.md describes architecture, decisions, constraints, and behavior — not implementation details. Code examples belong in source files or EXPERIMENT.md (for validation scripts). If you find yourself wanting to show "how the code works," that belongs in a PR description or inline comment, not here.

## File-Aware Passthrough Benefits

- **Eliminates harness bloat**: No second coding agent with tool schemas
- **Keeps file I/O out of main context**: Main model doesn't need to read/paste file contents
- **Direct disk writes**: Can write output to files without round-tripping through context
- **Tag stripping**: Removes `<think>` tags and other artifacts before returning

## Unsloth Studio Integration

Unsloth provides an OpenAI-compatible API endpoint (typically `http://localhost:8888/v1` or similar). This means:
- Standard OpenAI SDK client works with minor base URL config
- No special authentication needed for local inference
- Context window management is critical (see TODO.md)
- `local_status()` probes the same OpenAI-compatible `/v1/models` endpoint both providers use to confirm reachability and list served models, without any generation or usage logging

## Target Design Decisions

Based on existing projects analyzed:

### API Architecture: Core + Sugar Layer

**Core primitive**:
- `local_complete(prompt, system_message?, temperature?, max_tokens?, model?, thinking?, timeout_seconds?)` — raw completion; per-request reasoning toggle forwarded to the backend, off by default (empty output fails closed)
  - Passing trailing `context=` / `task_type=` opts into prompts.yaml templating on the same surface: the matching template's system message (overridable via `system_message`) and its `{context}`/`{prompt}` user template are rendered, then every control above still applies. A missing `task_type` resolves `general`; unknown types fall back to it silently. Prompt-only calls behave exactly as before.

`query_local_llm_with_context(prompt, context, task_type="general", system_message?, model?, thinking?, timeout_seconds?)` remains a thin backward-compatible alias — frozen signature, its own error prefix and usage-log tool name, rendering delegated to the shared helper so both surfaces issue identical requests. Existing client configurations keep working untouched; new callers should use the consolidated form above.

These tools give the main model full flexibility and map directly to what any local LLM can do. Phase 3 sugar tools must set an explicit `thinking` default when added (off by default), mirroring the core primitive. Every completion call is bounded by a deadline: the `request_timeout_seconds` config knob (default 55 seconds) unless raised per request via `timeout_seconds`, so exceeded deadlines surface as actionable errors rather than transport-level client timeouts.

**Sugar layer** (higher-level conveniences from `mcp-local-llm`):
Each sugar tool is a thin wrapper that selects a `task_type` template and formats parameters appropriately:

| Sugar Tool | Maps To Core | Preset Behavior |
|------------|-------------|-----------------|
| `local_summarize(text|file_paths, style?, max_length?)` | `local_complete(task_type=summarize_<style>)` | Summarization templates (`brief/detailed/bullet_points/executive`) |
| `local_draft(task, context, format?, tone?)` | `local_complete(task_type=...)` | Draft generation with format/tone hints |
| `local_classify(text, categories[], allow_multiple?, explain?)` | `local_complete(task_type=...)` | Classification with category constraints |
| `local_extract(text|file_paths, fields[], output_format?)` | `local_complete(task_type=extract)` | Structured extraction (json/yaml/markdown_table) |
| `local_transform(text|file_paths, instruction)` | `local_complete(task_type=transform)` | Single-step transformation |
| `local_complete(prompt, system?, max_tokens?, temperature?, thinking?)` | `local_complete` core primitive | Raw passthrough with optional defaults; reasoning off by default |
| `local_status()` | *(special)* | Connection health check + available models |

The sugar layer exists because the main model shouldn't have to craft prompts from scratch for common delegation patterns — but it can always drop down to core tools when needed.

### Inherited from `local-llm-delegation-mcp` (don't rebuild)

The following infrastructure is already present in the reference implementation and should be reused or adapted:

| Component | What delegation-mcp provides | Decision |
|-----------|------------------------------|----------|
| **FastMCP server** | MCP boilerplate, tool registration via `@mcp.tool()`, stdio transport | ✅ Reuse pattern directly |
| **Watchdog thread** | Detects orphaned process when parent dies (`_watchdog()` in `server.py:23`) | ✅ Keep — prevents zombie processes |
| **Usage tracking** | JSONL logging of tool calls, token counts, duration, errors; `get_local_llm_usage_stats()` tool for summarization | ✅ Reuse entirely — adapt to remove LiteLLM-specific fields if needed |
| **Prompt templates** | YAML-based `prompts.yaml` with `task_type` routing and `{context}`/`{prompt}` placeholders | ✅ Extend this into our sugar layer registry |
| **Configuration hierarchy** | Pydantic Settings + YAML config + env var overrides | ✅ Simplify to single OpenAI endpoint, drop multi-provider complexity |
| **Model name resolution** | Auto-prefixing logic for Ollama/LM Studio endpoints (`resolve_model()`) | ⚠️ Adapt — unsloth uses standard OpenAI-compatible paths, no prefix magic needed |

### Inherited from `local-llm-delegation-mcp` — Provider Support

We want **both**: LiteLLM capability (for future multi-provider flexibility) AND a direct OpenAI-compatible path for unsloth and any other local endpoint. We use a unified interface with internal routing based on config.

#### Implementation Strategy

Single call site `llm_complete()` in MCP server code. Internal routing is decided by config: check `settings.provider` (`"direct"` or `"litellm"`), resolve model name via existing logic, then dispatch to either the OpenAI SDK client (for direct endpoints) or LiteLLM's completion interface (for multi-provider routing).

#### Provider Options

| Config Value | Backend | Use Case |
|--------------|---------|----------|
| `direct` | `openai` SDK → Unsloth Studio or any OpenAI-compatible local endpoint | Default; simplest path for unsloth |
| `litellm` | LiteLLM router | Future: mix of cloud providers, fallback chains, cost tracking across backends |

#### What "direct" Means

Unsloth Studio exposes an OpenAI-compatible API at a configurable port (e.g., `http://localhost:8888/v1`). The name is arbitrary — we could point this same code path at:
- vLLM's OpenAI-compat mode
- LM Studio server
- Ollama via its `/v1` endpoint
- Any local inference runtime that mimics OpenAI Chat Completions

So `direct` just means "OpenAI SDK pointing at a non-LiteLLM managed endpoint." Unsloth is simply our current default target.

### What We're Adapting from delegation-mcp

- ✅ Configuration system: reuse Pydantic Settings + YAML hierarchy, add `provider` field
- ⚠️ Model name resolution: simplify if needed; LiteLLM-style prefix logic kept for future multi-provider support

The sugar layer exists because the main model shouldn't have to craft prompts from scratch for common delegation patterns — but it can always drop down to core tools when needed.

### File-Aware Extension (new capability)

Extend both layers with optional `file_paths[]` parameter:
- Sugar tools accept files directly instead of inline text
- Core tools remain file-agnostic (caller concatenates or passes paths separately if using raw mode)
- Direct disk writes via `output_path?` on any tool that benefits from it

The shared file-read contract sugar tools rely on is fail-closed at server level: the allowed set for reading is exactly the files explicitly passed in a call — no broader confinement applies; every path is validated before any I/O, and all validation failures are reported together with actionable reasons naming each offending path. Decoding is strict UTF-8, so binary or non-text content fails closed rather than being silently mangled. Each file's contribution is attributed in the request by a one-line banner naming it, and files are separated so the local LLM can distinguish them from each other. File reads are rejected when their estimated size exceeds the configured context budget (`model.max_context_tokens`); rationale and evidence live in NOTES.md.

The output-write contract has the same per-call scope: writes touch exactly the one path passed for this call. Every write target is validated before any I/O — an existing target is refused fail-closed rather than silently clobbered, and missing parent directories are created so a valid target needs no prior manual setup. On success the tool returns only a confirmation naming the character count and path; completion text itself never travels back through this option, keeping direct disk writes context-free even when output exceeds what the leader model would have wanted in its window.

## Fail-Closed Principle (Critical Safety Requirement)

The MCP server must **fail closed** whenever the local SLM cannot produce reliable output. The leader model should never have to second-guess or re-check results — if there's any ambiguity, error out immediately with actionable information.

### Enforcement Strategy

**1. Explicit Ambiguity Detection**
When the SLM recognizes it can't resolve a constraint in its prompt:
- Return structured error response (not partial success)
- Include: what was ambiguous, why it matters, suggested disambiguation
- Example: `"Error: Task requires selecting between X and Y, but neither option is specified in context"`

**2. Unexpected Behavior Detection (Sandboxed Execution)**
For cases where the SLM doesn't recognize ambiguity but acts unpredictably:
- Give the SLM access **only to files explicitly passed by the leader model** (`file_paths[]`)
- Enforce R/W/RW access at the MCP server level based on tool type:
  - Read-only tools (`local_summarize`, `local_extract`, etc., without `output_path`): can read from provided files, cannot write anywhere
  - Write tools (`output_path` parameter): can write only to that specific path
  - Raw completion (`local_complete`): no filesystem access unless explicitly enabled per-call
- Validate all paths before any I/O — reject paths outside allowed set with clear error
- Log violations as warnings (potential injection attempts or misconfigured tasks)

**3. Output Validation Layer**
Before returning any result to the leader model:
- Check for empty/null outputs → treat as failure
- Detect unexpected formatting patterns specific to task type
- Strip reasoning tags (`< think>`, etc.) consistently across all responses
- If validation fails, surface error rather than passing questionable output

### Why This Matters

Without fail-closed behavior, the leader model might accept degraded local LLM outputs thinking they're correct — wasting tokens on reviewing garbage. Better to spend one extra round-trip asking for clarification than integrating bad work downstream.

## Current Runtime Configuration

**Note**: At present, the MCP server and the SLM executor run within a single process using the same model as Kilo Code's leader (384,000 token context). This means:
- No separate model loading/unloading overhead for offloaded tasks
- Context window is large enough that file chunking strategies are not needed yet
- Future optimization may involve splitting inference across processes or dedicated SLM endpoints if latency/memory becomes a constraint

This simplifies initial development but should be revisited when moving to production with multiple models or external SLM services.

## Key Constraints

1. **Unsloth model loading**: Constant loading/unloading may be required when switching models or if memory is constrained *(currently N/A due to 384K single-process setup)*
2. **Tag stripping**: Must handle Unsloth-specific output formatting artifacts
3. **Fail-closed enforcement**: Must validate outputs and sandbox file access consistently

See TODO.md for experiments needed to validate assumptions.