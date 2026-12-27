# Notes

Collection of non-binding notes and scratchpad observations for this project.

Notes here are **not** authoritative specifications or architecture decisions. To promote a note into canonical documentation, move it to [ARCH.md](./ARCH.md) with supporting rationale.

Use this space for:
- Rough ideas before they're worth formalizing
- Open questions that need experimentation (see [TODO.md](./TODO.md))
- Temporary observations during exploration
- Conversational notes that may or may not survive review

## Unsloth endpoint connection test (2026-12-13)

Verified against `http://localhost:8888/v1` (Unsloth Studio, WSL mirrored networking):

- Auth: `/v1/models` returns 401 without a token; works with the configured
  Bearer key (kept out of tracked files — lives in gitignored `.env`)
- Models served: `unsloth/Qwen4-35B-A3B-GGUF` (+ `:UD-IQ1_S`, `:UD-IQ2_M` variants)
  and `continuous-lab/FastEdit`. Context metadata for the Qwen4 model: native 1,048,576,
   server-side cap reported as 384,000 / max_context_length 131,840
   (superseded by the 2026-12-17 probe — see 'Size guard for file reads')
- End-to-end completion through `server.llm_complete` (provider=direct, OpenAI SDK)
  succeeds and reports token usage
- The original MLX-optimized baseline (naming `openai/Qwen3-Coder-...-MLX-8bit`, which this
  endpoint does not serve — 404 "not downloaded") is preserved in the tracked template
  `config.apple.yaml`. The machine-specific choice therefore lives in the gitignored,
  untracked runtime file `config.local.yaml`:
  `model.name: unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S` (overrides the tracked template per
  config policy). Unsloth Studio can download models on demand, so a different target is
  possible without touching tracked files (the WSL/Unsloth baseline itself is preserved
  in the tracked `config.wsl.yaml`)

### `local_status()` live smoke (2026-12-17)

Against the real endpoint (`http://localhost:8888/v1`, provider=direct):
`Status: OK (reachable in 0.29s)` listing all four served IDs — including tagged
variants, so `/v1/models` does list `:UD-IQ1_S`/`:UD-IQ2_M` even though completion
responses echo the untagged base name. The configured `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S`
reported MATCH via exact-ID equality; the quant-tag-drop and prefix rules cover either
served-ID shape without change. Non-billable confirmed: zero `local_status` entries in
`mcp_usage.jsonl` after the live call, and no completion was attempted (all paths mocked
in `tests/test_local_status_offline.py`).

## Real-workflow delegation smoke (2026-12-20)

Live end-to-end run of the Phase 2 workflow (`TODO.md:22`) from a Kilo session with the
registered `tinfar` MCP server against `http://localhost:8888/v1` (provider=direct,
`unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S`, 12 GB VRAM):

- **Workflow**: grep for `max_context_tokens|ContextBudgetExceededError|MIN_CHARS_PER_TOKEN|_estimate_file_tokens`
  → identified `server.py`, `config.py`, `config.yaml`, `tests/test_file_io_offline.py` →
  delegated a 5-part review of the context budget guard to the local model, then checked
  every claim (config default/override, ceiling formula, check-before-read ordering, all 7
  named tests, TOCTOU/symlink race notes) against the source. Output was accurate and
  review-worthy with no hallucinated symbols or tests.
- **Bounded call meets the <60s latency target**: `local_complete(thinking=False,
  max_tokens=1200)` on 2,227 prompt tokens returned 992 completion tokens in **11.86s**,
  logged as `success` in `mcp_usage.jsonl`.
- **Unbounded `query_local_llm_with_context` exceeds the client timeout**: it calls
  `llm_complete(messages)` without `thinking=False` (`server.py:539`), so Unsloth's
  server-side default (thinking ON) applied. The same review prompt spent **12,836
  completion tokens** (mostly hidden reasoning) over **142.2s**; Kilo's MCP client gave up
  at 60s with `MCP error -32001: Request timed out`.
- **Client timeout does not cancel server-side work**: `_complete_direct` sets no OpenAI
  client `timeout` (`server.py:170`, SDK default 600s). After the client timeout, Unsloth
  kept streaming and the handler eventually logged `success`. A second tiny `local_complete`
  ("PONG", `thinking=False`, 3 completion tokens) queued behind it on the single inference
  slot and also timed out client-side (70.7s total, finishing 0.65s after the first call).
- **File-path passthrough still not reachable over MCP**: `read_and_concatenate` and its
  size guard have no MCP consumer yet (Phase 3 sugar tools), so the leader still had to read
  the grep-identified files into its own context and inline them into `prompt`/`context`.
  Context-free file delegation (`ARCH.md:16`) cannot be exercised end-to-end until a tool
  accepts `file_paths[]`.

Implications for next items: default `thinking=False` (or a bounded thinking budget) on
context/sugar tools, explicit request timeouts below the MCP client limit, and `file_paths[]`
wiring before claiming context-free delegation.

### Resolution: `query_local_llm_with_context` thinking default (2026-12-20)

The unbounded-call timeout above traced back to `query_local_llm_with_context` calling
`llm_complete(messages)` with no `thinking` argument, so Unsloth's server-side default
(thinking ON) applied. Fixed: the tool now takes a trailing `thinking: bool = False` and
forwards it verbatim, mirroring `local_complete`'s shipped pattern; offline tests in
`tests/test_llm_complete_offline.py` pin both the default (extra_body sends
`chat_template_kwargs={"enable_thinking": False}`) and explicit `thinking=True`. ARCH.md
now requires an explicit `thinking` default on Phase 3 sugar tools. Per-iteration note: the
running MCP server must be restarted to pick this up; per-request timeout remains a separate
TODO item, and `provider=litellm` will warn-and-ignore `thinking=False` defaults exactly as
it already warns on explicit ones there.

## Qwen4 recommended sampling parameters

Per Unsloth's model card — support varies by inference framework:

| Mode | temperature | top_p | top_k | min_p | presence_penalty | repetition_penalty |
|------|-------------|-------|-------|-------|------------------|--------------------|
| Thinking | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 1.0 |
| Non-thinking | 0.7 | 0.80 | 20 | 0.0 | 1.5 | 1.0 |

Mapping to this repo's config path (`provider=direct` whitelist in config.py):

- `top_k` is forwarded as extra body; current config already sets it to 20
- `presence_penalty`/`frequency_penalty` are whitelisted; `min_p` and
  `repetition_penalty` are **not** in `OPENAI_COMPATIBLE_PARAMS`, so they'd be
  dropped+warned under direct — adding them to the whitelist (or switching backends)
  is needed to actually apply these sets
- Current config (`config.wsl.yaml`) uses the non-thinking row (temperature 0.7, top_p 0.8);
  pick thinking vs non-thinking per delegated task type when tuning
- Resolved 2026-12-13: the Ollama-style knobs (`num_ctx`, `num_predict`, `repeat_penalty`)
  were dropped with warnings under provider=direct and have been removed from the machine
   config; context handling is left to the Unsloth Studio server cap (384K reported —
   superseded by the 2026-12-17 probe, see 'Size guard for file reads')

## Unsloth tag-artifact probe (2026-12-13)

Empirical findings from a read-only probe suite against `http://localhost:8888/v1`
(plan: `.kilo/plans/1797179625434-unsloth-tag-artifact-experiment.md`). Each probe is a
single chat-completion request, temperature 0.7 / top_p 0.8, model
`unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S`, small `max_tokens`. Throwaway scripts under
`/tmp/kilo`, not committed; no tracked code or config changed.

- **No inline thinking tags anywhere.** No probe's `content` contained `<think>`,
  `<thinking>`, or any other reasoning delimiter, and none appeared in `reasoning_content`
  either. This deployment exposes reasoning as a separate message field
  (`message.reasoning_content`, null when disabled) plus token accounting at
  `usage.completion_tokens_details.reasoning_tokens` — tag-stripping regexes over
  `content` have nothing to match here
- **The server thinks by default.** Despite the config profile being non-thinking, thinking
  was active on every request with no switch: E1 ("PONG") spent 44 of 48 completion tokens
  as reasoning. Completions bill reasoning against `max_tokens` first (E4: 219 of 256), and
  `content` can come back entirely empty when the budget is burned on reasoning alone (E6)
- **Per-request toggle works, no restart needed.** `"chat_template_kwargs":
  {"enable_thinking": false}` disabled thinking cleanly; `true` keeps it on. Control text
  `/no_think`/`/think` in the user message does not suppress the reasoning field
- **Response shape quirks:** every `message` carries `refusal`, `tool_calls`, `audio`
  (all null); the echoed `model` drops the quantization tag (`unsloth/Qwen4-35B-A3B-GGUF`
  even when `:UD-IQ1_S` was requested)

### Probe log (verbatim, trimmed excerpts)

- **E1 — clean baseline.** Prompt: `Reply with exactly one line: PONG` (max_tokens 128).
  Content `"PONG"`, finish_reason `stop`; hidden reasoning attached anyway (44 of 48 tokens),
  establishing this server always populates `reasoning_content` when thinking is on
- **E2 — reasoning under current config.** Prompt: `Think step by step about how many months
  are in a year, then give the number only.` (max_tokens 256). finish_reason `length`; hidden
  deliberation in `reasoning_content`, visible enumeration truncated mid-stream in content:
  `A year is divided into months, which begin with January and end with December. Counting
  them in order: January (1), February (2), March (3),` — no tags; reasoning consumed 221 of
  256 tokens. Can't disambiguate template-spill from prompt-induced visible steps, but
  `content` does carry reasoning-style prose without any wrapper
- **E3a — `chat_template_kwargs.enable_thinking: true`.** Same prompt as E2: unchanged
  behavior (reasoning on, visible steps in content `Step by step:\n1. A year is defined as
  one full orbit of the Earth around the Sun...`), finish_reason `length`, 204 reasoning tokens
- **E3b — `chat_template_kwargs.enable_thinking: false`.** Content `"12"`,
  `reasoning_content: null`, `reasoning_tokens: 0`, finish_reason `stop` → honored per request
- **E3c/d — control text.** `/no_think\n<prompt>` still produced `reasoning_content` (129
  tokens) but a terse answer (`A year is divided into 12 months: January through December.`
  then `12`); `/think\n...` was indistinguishable from default. Not a reliable mechanism here
- **E4 — code-output baseline.** Prompt: `Write a Python function that returns the first ten
  Fibonacci numbers.` (max_tokens 256). Content opens with a legitimate ```python fence,
  truncated at length mid-code (`def first_ten_fibonacci():` … `fib = [0, 1]`). No tag
  artifacts; hidden reasoning contains a full draft implementation. Negative result worth
  recording: no comparison operators or generics appeared in visible content (truncated
  early), so `<`-preservation evidence comes from E5 and standard code fences
- **E5 — markup echo baseline.** Small HTML snippet request (max_tokens 128). Content is
  verbatim clean markup, tags intact: `<div>\n  <h1>Hello</h1>\n  <p>This is a paragraph.</p>
  </div>` — legitimate `<` sequences a sanitizer must not strip; no artifacts injected
- **E6 — truncation edge case.** Long Euclid-proof request, max_tokens 96 (deliberately below
  the plan's 128–256 range to force truncation). finish_reason `length`, `content: ""` — all
  budget on reasoning; `reasoning_content` cut mid-word: `... Lemma: every integer > 1 has a`.
  No orphaned/unclosed tag fragments exist in this output format at all (tags never appear)

### Findings summary

1. Do artifacts appear under current config? Yes, but not as tags — hidden reasoning is on
   by default in a separate field, and `content` can carry step-by-step prose with no
   delimiter. Under `enable_thinking: false`, `content` is clean
2. Tag families/delimiters observed inline? None — no thinking-tag delimiters in any probe
3. Reasoning ever a separate field? Yes — always-present `message.reasoning_content` plus
   `usage.completion_tokens_details.reasoning_tokens`
4. Thinking toggleable per request via the API? Yes — `"chat_template_kwargs":
   {"enable_thinking": true|false}`; control text (`/think`, `/no_think`) does not disable it
5. Truncated outputs? finish_reason `length`; `reasoning_content` cut mid-sentence/mid-word,
   `content` may be empty when thinking exhausts the budget; no unclosed tags because none are
   emitted

Implication for the sanitizer work: tag-stripping regexes can never fire on this server's
output (no inline tags); what actually prevents reasoning reaching visible content is
per-request `enable_thinking: false`, and any client budgeting must assume reasoning tokens
are billed against `max_tokens` first. Deployment-specific: conclusions apply to this Unsloth
 Studio setup as of today, not to llama.cpp generally.

## File path reading & concatenation (implemented 2026-12-15)

`server.read_and_concatenate(file_paths)` ships from plan
`.kilo/plans/1797184128788-file-path-reading-concatenation-plan.md` as an internal helper only —
no MCP tool surface added. Rationale: core tools stay file-agnostic per ARCH.md, and an exposed
read tool would still return content into the caller's context (same premium-token cost as the
harness Read tool) while widening traversal surface before any consumer exists. First consumers
are the Phase 3 sugar tools (`local_summarize` and friends — Phase 3 checklist in TODO.md), which call it server-side so raw
file content never enters the leader model's context; pinned by `tests/test_file_io_offline.py`.

- **Concatenation format (fixed)**: each file is preceded by a one-line banner `=== <path> ===`
  using the passed path string as given (not the resolved realpath), files are separated by a
  blank line, caller order preserved; single-file input still gets its banner. Chosen so the
  local LLM can attribute content to individual files — no escaping machinery added for the
  accepted minor risk that a file containing a literal `=== ... ===` line collides with a banner
  (every delimiter scheme has one).
- **Sandbox policy**: allowed set = exactly the paths passed in this call; per-call scope, no
  project-root confinement (resolved decision from the plan interview). Every path is validated
  before any byte is read — `os.path.realpath` resolve → exists → regular file — and failures are
  aggregated into one actionable error naming each offending path with its reason instead of
  fail-fast on the first, so a bad call costs a single round-trip. Symlink-to-regular-file reads
  its target; symlink-to-directory fails the regular-file check. Decoding is strict UTF-8 and
  fail-closed on binary content (no silent replacement). Empty files are allowed; an empty input
  list is a documented no-op returning `""`.
- **Deferred by design**: output-writing option (TODO line 15), size/chunking limits (Phase 4,
  TODO lines 31–32 — chunking still pending; the size budget knob shipped with the guard decision
  below), usage-log integration for reads, wiring into any existing tool.

## Output writing to disk (implemented 2026-12-17)

`server.write_output(content, output_path)` ships from plan
`.kilo/plans/1797355128315-output-to-disk-plan.md`, pairing with the read helper above: an internal
helper plus a new optional `output_path` parameter on `local_complete`. Surface rationale (plan
interview): Phase 2 sugar tools are the later consumers, so ship the helper now and let them reuse
it; exposing `output_path` on the core raw-completion tool proves the pattern before sugar wiring.
Pinned by `tests/test_output_write_offline.py` and additions to `tests/test_llm_complete_offline.py`.

- **Write contract (exactly-the-passed-path)**: allowed set = exactly the one path passed in this
  call; per-call scope, no project-root confinement — mirrors the documented read policy. Every
  target is validated before any I/O: symlinks (any target, dangling or not) are rejected first so
  nothing ever writes through links, then existing paths are classified fail-closed — directory →
  "not a regular file", existing regular file → refuse to overwrite ("already exists"). Overwrite
  policy is refuse, never silent clobber. Missing parents auto-created; an existing non-directory
  intermediate component fails actionably, naming it.
- **Mechanism**: `open(..., "x")` — O_EXCL creation atomically double-guards refuse-if-exists (an
  EEXIST race past the pre-check reformats to the same actionable error) with no temp-file + rename
  machinery. The TOCTOU window between the pre-check and the open is accepted; locking was
  deliberately not added for this local single-user server. A partial file on disk-full/crash
  mid-write is an accepted minor risk (same class as the read-side banner-collision risk); no
  cleanup/retry machinery now.
- **Tool-level behavior**: `local_complete` checks empty/whitespace-only content first, so a failed
  completion never creates a file. On successful write it returns only a confirmation — character
  count + path, never raw completion content — and logs usage as success; a rejected write returns an
  actionable error string and logs usage as error. The path is shown exactly as passed (consistent
  with read banners). Empty content stays writable at the helper level — the non-empty rule lives at
  tool level so Phase 3 sugar tools keep their own emptiness policy.
- **Deferred by design**: output-path audit entries in the JSONL usage log, size/chunking limits
  (Phase 4 chunking items in TODO.md), and `output_path` wiring on Phase 3 sugar tools (Phase 3 checklist in
  TODO.md). No config knob added (allowlist, overwrite toggle) — a schema change needs an explicit user decision.

## Size guard for file reads (implemented 2026-12-17)

`read_and_concatenate` now enforces a fail-closed size budget on server-side file reads, from plan
`.kilo/plans/1797524735030-size-guard-context-window-plan.md` (TODO Phase 2 MVP). No MCP tool consumes the
helper yet; enforcement lives inside the shared read contract so every future path-taking sugar tool inherits
protection. Inline `context=` strings on `query_local_llm_with_context` are caller-supplied text, not file
reads — out of scope; output writes are unaffected.

- **Budget knob**: `model.max_context_tokens: int = 384_000` on `ModelSettings` (config.py) — YAML-settable,
  per-machine overridable in the gitignored `config.local.yaml`. Documented in `config.yaml`'s schema-header
  comment; not emitted as an active key there since the Pydantic default covers every machine. Default value
  is a user decision.
- **Measurement**: tokens estimated as bytes / `MIN_CHARS_PER_TOKEN = 2` (module constant in server.py), plus
  the one-line banner overhead per file. UTF-8 bytes >= characters and Qwen BPE averages ~3–4 chars/token on
  code/English, so this overestimates tokens — fail-closed direction: near boundaries it may over-reject,
  never under-count the window. No ratio knob for MVP; Phase 4 experiments may tune it.
- **Aggregation**: total across all files in the call vs budget (the context window is a property of the whole
  request). Stat-based check runs before any byte is read, so oversized sets never pay full I/O. Per-file
  sizes are included in the error message so callers can narrow selection actionably; a single file over
  budget is caught by the aggregate check — no separate per-file rule needed.
- **Rejection shape**: new `ContextBudgetExceededError(FileAccessError)` raises with budget, estimated total
  (and over-by amount), per-path byte/token breakdown, and mitigation ("reduce the file selection; chunking
  support is planned"). Distinct subclass keeps existing generic FileAccessError consumers working. No
  truncation, no partial reads, no usage-log coupling at helper level (logging lives at tool level).
  Truncation/chunking remain Phase 4 items (TODO lines 31–32).
- **Pinned by**: `tests/test_file_io_offline.py` size-guard section — under-budget reads succeed unchanged,
  exactly-at-budget allowed (boundary), aggregate over budget across many small files rejected with every
  path/size/budget named, single large file among tiny ones rejected, subclass behavior asserted, plus
  default sanity and a YAML override honored through the settings load path.

### Effective cap probe (2026-12-17)

Probed the configured endpoint read-only before finalizing docs (`GET /v1/models`, Bearer key from the
gitignored `.env`, never printed/logged):

| Model | reported max_context_length |
|-------|-----------------------------|
| `unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S` (and the plain variant) | 141,056 |
| `continuous-lab/FastEdit` | 40,960 |

Authoritative statement: as of this probe the server reports an effective cap of **141,056 tokens** for the
served Qwen4 variants. The earlier records here (2026-12-13: "server-side cap reported as 384,000 /
max_context_length 131,840") contradicted each other and this probe; they are superseded for cap decisions
(native context per the model card remains 1,048,576). User decision (2026-12-17): keep the code default at
384,000 and set no local override on this machine — if a hard per-machine limit is ever needed,
`max_context_tokens` in `config.local.yaml` is the remediation path; no code change required.

Commit `d9e1fd9` reordered the TODO phases (MVP integration surfaced first); stale TODO line/phase references
in earlier sections of these notes were corrected inline alongside this decision.

## Tag-stripping policy (implemented 2026-12-13)

`server.strip_reasoning_tags()` ships from plan `.kilo/plans/1797178317069-local-complete-tag-stripping.md`:
family-anchored delimiters (`think`, `thinking`) with the optional slash on either side of the
name, covering `< think>`, `< /think >`, and `</ thinking>` conventions seen across backends.
Applied centrally in `_extract_result()` so both tools benefit; per the probe above this is a
verified no-op on the current deployment — pinned by offline tests. Balanced blocks are stripped;
a leftover orphaned delimiter raises `ReasoningTagResidueError` (fail-closed, ARCH enforcement
#3) instead of passing questionable output. Extraction stays content-only: `reasoning_content`
is never read, so hidden reasoning cannot reach the caller even when thinking is enabled;
`local_complete` defaults to `thinking=False`, forwarded as `chat_template_kwargs.enable_thinking`
per request on provider=direct (warned+ignored under litellm).

## Consolidated completion surfaces onto `local_complete` (implemented 2026-12-20)

Implemented from plan `.kilo/plans/1797784446004-surface-consolidation-local-complete.md`, resolving
the Phase 2 TODO item. The two public completion tools overlapped heavily and every new parameter
drifted silently onto the other side (thinking default and per-request timeouts both landed at
different times on each). User-confirmed design (Option B): keep `query_local_llm_with_context` as a
thin backward-compatible alias.

- **One surface**: `local_complete` gained trailing optional `context=`/`task_type=`, making
  templating opt-in — active iff either keyword is set; prompt-only calls run the old raw path
  unchanged. Rendering semantics are pinned to today's query path: unknown `task_type` silently falls
  back to `general`, and a context-only call resolves the `general` template whose `{prompt}`-only
  user template drops the context — these quirks are preserved intentionally (hardening is a Phase 3
  decision).
- **Shared helper**: `_templated_messages()` is now the single source of truth for prompts.yaml
  rendering; both surfaces go through it, so their requests are provably identical. Pinned by Scenario
  5 in `tests/test_llm_complete_offline.py`: byte-equal request kwargs between the alias and the
  consolidated call across `code_review`/`documentation`/`refactor`, explicit-system-message override,
  unknown-type silent fallback, context-only resolution, and raw-path message equality. The prompt-only
  path deliberately keeps its own two-line construction rather than routing through the helper with
  `context=None` — that would change template selection where a machine-local prompts.yaml diverges
  from the tracked one.
- **Alias stays frozen-thin**: signature and defaults unchanged; body delegates rendering to the shared
  helper and forwards `thinking`/`timeout_seconds` to `llm_complete`. Error prefix (`Error querying
  local LLM with context`) and usage-log tool name (`query_local_llm_with_context`) preserved, so the
  existing pinned tests in `test_timeout_offline.py` pass unmodified. Deprecation is documentation-level
  (docstring points at the consolidated form), not enforced removal. For stats continuity on the unified
  surface, `local_complete`'s usage log now records `task_type or "general"` as the task dimension —
  prompt-only calls still log `general` as before, templated ones log their real type, matching the
  alias's behavior (review polish, 2026-12-20).
- **Follow-up observation**: the pre-existing unused `model` parameter on both tools is never forwarded
  to `llm_complete` — same drift class, but fixing it is a behavior change, not consolidation; noted and
  out of scope here. Phase 3 sugar tools build on `local_complete` only, and this consolidation is the
   enabler for `file_paths[]` passthrough (server-side file reads can attach as templated context without
   a standalone read tool dumping content into leader context).

## Local summarize sugar tool (implemented 2026-12-20)

Shipped the first Phase 3 sugar tool, `local_summarize`, from plan
`.kilo/plans/1797786051119-local-summarize-sugar-tool-plan.md`. User-confirmed design decisions:

- **Input contract**: two separate kwargs `text=` / `file_paths=`, exactly one required. Both set or
  neither → actionable error naming both options; no auto-detection decides "is this a path?".
  Empty string counts as not provided, so it can't sneak past the mutual-exclusion check.
- **Style mapping**: four prompts.yaml templates (`summarize_brief`, `summarize_detailed`,
  `summarize_bullet_points`, `summarize_executive`) added next to the existing entries; unknown style →
  actionable error listing the valid ones, never a silent fallback to `general` (deliberate divergence
  from `local_complete`'s lenient task_type handling — sugar tools should fail closed on bad input).
- **`max_length`**: word budget rendered into the request as prompt-level guidance only ("in at most N
  words or fewer"); sampling parameters untouched. Hard token enforcement stays a Phase 4 item.
  Non-positive or non-integer values are rejected with an actionable error naming the value.
- **Surface**: full Phase 3 surface — `output_path` (reuses `local_complete`'s write contract),
  explicit `thinking=False` default per ARCH.md, per-request `timeout_seconds`. `focus?` skipped
  (not in the TODO; addable later without breaking anything).
- **Delegation**: the tool validates inputs, reads files through the shared fail-closed
  `read_and_concatenate` contract (banners, size guard, strict UTF-8), then calls `local_complete(prompt=...,
  context=..., task_type=summarize_<style>)` as a plain Python call. Templated rendering, emptiness
  check, output writing, usage logging, and error wrapping all stay single-sourced in `local_complete` —
  no duplicated completion flow (the drift class documented above). Default style when omitted:
  `summarize_detailed`; no fifth style-less template was added. Usage logs under tool=local_complete
  with task_type=summarize_\<style>, so sugar calls stay visible in stats via the task dimension.
  Pre-delegation validation and file-read failures return actionable errors without completing or
  logging, mirroring local_status's non-billable treatment.
- **Empty-input policy**: whitespace-only `text=` or an all-empty `file_paths` selection (no
  non-whitespace content beyond the banners after the read) fails closed before any completion attempt —
  ARCH enforcement #3 applied upstream of delegation.
- **Operational note**: a running MCP server must be restarted to pick up the new tool and its four
  prompts.yaml templates.

Pinned by `tests/test_local_summarize_offline.py` (offline, patched client): input validation matrix,
per-style template rendering, default style, word-budget guidance in the rendered user message, file
reads through the shared contract with banner attribution, missing/directory/binary/over-budget reads
propagating before any completion attempt, empty-input fail-closed, thinking-off default forwarding,
output_path confirmation/write/refuse/no-file-on-failure semantics, usage-log entry shape, and that
validation failures write no usage entry. Full suite plus ruff check/format gates green at ship time.

## Local extract sugar tool (implemented 2026-12-27)

Shipped the second Phase 3 sugar tool, `local_extract`, from plan
`.kilo/plans/1798373280350-local-extract-sugar-tool.md`. User-confirmed design decisions:

- **Contract mirrors `local_summarize`**: input surface is exactly one of `text=` / `file_paths=`,
  mutually exclusive, no auto-detection; blank/whitespace-only input does not count as given; neither
  or both → actionable error. Same non-billable treatment for pre-delegation validation and
  file-read failures. The plan's shorthand signatures (`local_extract(file_path, ...)` in TODO.md,
  `(text, fields[], output_format?)` in ARCH.md) are superseded by the implemented surface; both docs
  were updated to match.
- **Single `extract` template**: one prompts.yaml entry holds the whole behavior — the field list is
  rendered server-side as `- <field>` lines plus a format directive ("Return the result as JSON/YAML/
  a markdown table") into the `{prompt}` slot; fields and format guidance are prompt-level only, with
  no `response_format` enforcement (sampling/config untouched). A per-format template was rejected:
  all formats share the system role.
- **`fields=` required, raw passthrough output**: missing/empty list → actionable error naming the
  parameter; every entry must be a non-empty string after stripping and free of control characters
  (tab/newline/carriage return — internal ones would split one field into extra request lines),
  offending entries rejected together with an actionable listing. Leading/trailing whitespace is
  stripped for rendering only, order preserved and no silent dedup. `output_format` defaults
  to `"json"` (most machine-consumable); it is typed as an `ExtractFormat` str-enum
  (`json`/`yaml`/`markdown_table`) accepting either an enum member or its value, unknown or invalid
  values → error listing valid ones, never a silent fallback. No format-specific output validation: only the standard
  `local_complete` failure handling applies, and the leader model reviews extraction results.
- **Delegation**: validates inputs, reads files through the shared fail-closed `read_and_concatenate`
  contract (banners, size guard, strict UTF-8), then calls `local_complete(prompt=..., context=...,
  task_type="extract")` as a plain Python call — templated rendering, emptiness check, output
  writing, usage logging, and error wrapping all stay single-sourced in `local_complete`. Logged under
  tool=local_complete with task_type=extract, so sugar usage stays visible in stats via the task
  dimension. Empty-input policy mirrors summarize: whitespace-only text or an all-empty selection is
  rejected before any completion attempt.
- **Operational note**: a running MCP server must be restarted to pick up the new tool and its
  prompts.yaml `extract` template.

Pinned by `tests/test_local_extract_offline.py` (offline, patched client): input validation matrix,
fields requiredness and entry validation, format whitelist and default directive, extract template
rendering (system message + field-list/format-directive in the user message), file reads through the
shared contract with banner attribution, missing/directory/binary/over-budget reads propagating before
any completion attempt, empty-input fail-closed, thinking-off default forwarding, timeout forwarding,
output_path confirmation/write/refuse/no-file-on-failure semantics, usage-log entry shape, and that
validation failures write no usage entry. Full suite plus ruff check/format gates green at ship time.

## Local transform sugar tool (implemented 2026-12-27)

Shipped the third Phase 3 sugar tool, `local_transform`, from plan
`.kilo/plans/1798375368612-local-transform-sugar-tool.md`. User-confirmed design decisions:

- **Contract mirrors `local_summarize`/`local_extract` exactly**: input surface is exactly one of
  `text=` / `file_paths=`, mutually exclusive, no auto-detection; blank/whitespace-only input does not
  count as given; neither or both → actionable error. Same non-billable treatment for pre-delegation
  validation and file-read failures. The plan's shorthand signatures (TODO.md's `(text/file,
  instruction)`, ARCH.md's shorthand row) are superseded by the implemented surface; both docs were
  updated to match.
- **Single `transform` template**: one prompts.yaml entry holds the whole behavior — no style or
  format selectors. Variance lives entirely in the caller's `instruction`, which renders into the
  `{prompt}` slot of the shared "Context/Task" user frame; there are no per-style templates because
  instruction-driven template selection was judged out of scope (one template suffices). The system
  message asks for the transformed result only — no preamble, no commentary about the task.
- **`instruction=` required, free-form**: missing or whitespace-only → actionable error naming the
  parameter ("provide a non-empty instruction describing the transformation"). It renders verbatim
  into the request after `strip()`. No per-entry content constraints (unlike extract's `fields`,
  which render as `- <field>` lines): it is a single prompt slot, not a list, so braces and
  backslashes inside instructions are safe — they arrive as already-substituted format values, never
  through another rendering pass. No output-format selection: output is raw passthrough with only
  `local_complete`'s standard failure handling.
- **Delegation**: validates inputs, reads files through the shared fail-closed `read_and_concatenate`
  contract (banners, size guard, strict UTF-8), then calls `local_complete(prompt=..., context=...,
  task_type="transform")` as a plain Python call — templated rendering, emptiness check, output
  writing, usage logging, and error wrapping all stay single-sourced in `local_complete`. Logged under
  tool=local_complete with task_type=transform, so sugar usage stays visible in stats via the task
  dimension. Empty-input policy mirrors summarize/extract: whitespace-only text or an all-empty
  selection (no content beyond its banners) is rejected before any completion attempt. No separate
  `model=`/`system_message=` parameters — sampling/template selection belongs to `local_complete`.
- **Operational note**: a running MCP server must be restarted to pick up the new tool and its
  prompts.yaml `transform` template.

Pinned by `tests/test_local_transform_offline.py` (offline, patched client): input validation matrix,
instruction requiredness/blank/non-string rejection with verbatim-after-strip rendering, file reads
through the shared contract with banner attribution, missing/directory/binary/over-budget reads propagating before any completion attempt, empty-input fail-closed, transform template rendering (system message +
{context}/{prompt} substitution, brace/backslash instruction safety), thinking-off default forwarding,
timeout forwarding, output_path confirmation/write/refuse/no-file-on-failure semantics, usage-log
entry shape, and that validation failures write no usage entry. Full suite plus ruff check/format
gates green at ship time.

## Usage tracking — full extension (implemented 2026-12-27)

Shipped from plan `.kilo/plans/1798377358853-usage-tracking-full-extension.md`, resolving the Phase 4
TODO item (line 37). The baseline (`log_mcp_usage()` JSONL entries + `get_local_llm_usage_stats()`
aggregation) already existed and was stale in TODO; this pass hardened it with new dimensions, log
retention, and — for the first time — a test suite pinning the stats reader itself.

Design decisions (user-confirmed in plan interview):

- **Additive-only schema**: entries gain optional `model` and `reasoning_tokens`; existing keys are
  never renamed/removed/re-typed, so legacy entries remain valid input and no migration runs. Readers
  tolerate absence via `.get(..., default)`; malformed JSONL lines are skipped by readers.
- **Model value** = the name actually sent: `resolve_model(model)` (`None` → `settings.model.name`),
  logged at tool level on success *and* error entries (resolution is I/O-free, so it survives failures).
  Reusing the existing helper keeps LiteLLM prefix logic honest; `llm_complete()`'s return arity is
  unchanged (the model is resolved at the tools, not returned by the call).
- **`reasoning_tokens` capture**: read defensively from `usage.completion_tokens_details.reasoning_tokens`
  only when the backend reports it — never fabricate a count where details are absent. This deployment
  always reports them under thinking-enabled responses (2026-12-13 probe, notes above), so stats can now
  show thinking budget consumption; `message.reasoning_content` stays unread (content-only extraction).
- **Stats surface**: new per-model breakdown section (omitted when no entry carries a model) and
  reasoning-tokens total + % of completion tokens (omitted when never reported); existing semantics stay
  pinned — token totals count successful entries only, malformed lines skipped. Stats remain non-billable
  like `local_status`.
- **Retention**: opt-in `usage_log_max_bytes: int = 0` config knob (config.py + YAML load block after the
  `request_timeout_seconds` pattern; negative values rejected fail-closed with a print). When positive, an
  append that finds the active log already over the cap rotates it to a single `.prev` backup first —
  deterministic, no timestamp parsing, disk bounded at ~2× cap, safe under the in-process single-writer
  contract. Rotation failure falls back to plain append (mirrors the existing write-failure print). Stats
  aggregate active + existing `.prev`, so history isn't silently split across generations. A single
  `.prev` means older generations are unrecoverable after two rotations — the user-chosen bounded-disk
  tradeoff.

Evidence: pinned by `tests/test_usage_tracking_offline.py` (producer entry shape with/without backend
reasoning details, explicit-model override, empty-content and exception error paths on both producer
surfaces, legacy-entry stats compatibility, success rate / success-only token math / avg duration /
per-tool / per-task / per-model grouping, malformed-line skip, missing-file and all-failed paths,
rotation semantics including second-rotation backup replacement and cap-0 no-op, cross-generation stats
reads, and the config knob load path). Pre-existing usage-shape tests in test_local_summarize_offline.py
and test_timeout_offline.py pass unmodified. Operational note: a running MCP server must be restarted to
pick up the new fields and knob.

Post-implementation review pass (two sequential subagent reviews over the implementation and the
tests/docs surfaces; no blockers) landed minor hardening on top of the above: `usage_log_max_bytes`
rejects bool values (bool passes `isinstance(int)` and would resolve to a 1-byte cap that rotates on
every append) and non-finite floats (YAML `.NaN` would raise on `int()` conversion); a backend that
reports `reasoning_tokens` as a bool is logged as absent rather than a fabricated 1/0; an unreadable
`.prev` generation no longer aborts the whole stats report (per-file OSError skip) — bounded-disk
retention stays honest under permission or mid-scan-vanish edge cases; and the per-model breakdown now
counts every recorded request, since error entries carry the model too per D2, while token math and the
tool/task sections keep their original success-only meaning.
