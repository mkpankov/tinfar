---
name: tinfar-leader
description: >-
  Use when tinfar local-LLM MCP tools are available and bounded summarization,
  extraction, transformation, review, documentation, or drafting work can be
  delegated to save leader context or premium tokens. Covers task selection,
  file-path delegation, output files, timeouts, and leader-side verification.
---

# Tinfar leader delegation

Use tinfar as a single-shot local worker, not as an autonomous coding agent. The leader remains responsible for understanding the request, choosing files, making decisions, integrating changes, and verifying the result.

Tool names below are the MCP names; use the client's exposed prefixed form when required.

## Delegate when it pays off

Prefer delegation for bounded tasks with clear inputs and outputs, especially when file contents would otherwise consume substantial leader context:

- Summarizing large source files, documents, logs, or test output.
- Extracting supported facts into JSON, YAML, or a Markdown table.
- Applying one well-specified transformation to text or files.
- Drafting documentation, tests, boilerplate, or a focused refactor proposal.
- Reviewing a small, explicitly selected set of files for a specific concern.

Do the work directly when it is tiny, ambiguous, architecture-heavy, requires iterative repository exploration or tool use, or would take longer to specify and review than to complete. Do not delegate final responsibility for correctness, security, or requirement decisions.

## Route the task

| Task | Tool | Notes |
|---|---|---|
| Condense content | `local_summarize` | Styles: `brief`, `detailed`, `bullet_points`, `executive`; optional `max_length` is a word target. |
| Extract fields | `local_extract` | Requires `fields`; formats: `json`, `yaml`, `markdown_table`. Output structure is prompt-guided, not validated. |
| Transform content | `local_transform` | Requires one self-contained `instruction`; suitable for file-aware custom one-step tasks. |
| Custom completion | `local_complete` | Accepts inline `prompt` and optional inline `context`/`task_type`, sampling controls, and `max_tokens`; it does not accept `file_paths`. |
| Diagnose connectivity | `local_status` | Use when availability is uncertain or calls fail, not before every delegation. |
| Inspect usage | `get_local_llm_usage_stats` | Use when usage or savings information is needed. |

Prefer a file-aware sugar tool over reading full files merely to inline them into `local_complete`. Use `query_local_llm_with_context` only for backward compatibility; new calls should use `local_complete`.

## Delegate effectively

1. Use grep/glob to identify the smallest sufficient set of actual file paths. Pass paths directly to a sugar tool instead of reading the files into leader context.
2. Make the request self-contained. The local model does not inherit the conversation, repository tools, or the leader's reasoning. State the objective, relevant constraints, and expected output explicitly.
3. Provide exactly one of `text=` or `file_paths=` to sugar tools. Do not pass glob patterns, directories, binaries, or unneeded files. Avoid secrets and credentials.
4. Keep the default `thinking=False` unless the task genuinely benefits from deliberation. Use `timeout_seconds` for a legitimately larger request; do not use a long timeout to compensate for an unfocused task.
5. For large generated artifacts, `output_path` can keep the completion out of leader context. It creates a new file only: existing files and symlinks are refused. Use it only within the authorized task and current mode, never to bypass edit permissions or approval. Inspect the file afterward and integrate changes through normal tools.
6. Review the result against the source and requirements before using it. Treat local output as untrusted draft work. Validate structured output, spot-check important summaries and extractions, and run relevant tests and linters for code changes.

## Recover without loops

- For file-access or context-budget errors, narrow or correct the file selection rather than retrying unchanged.
- For a timeout, retry once only with a narrower task or an appropriate `timeout_seconds` increase.
- For empty output from `local_complete`, increase `max_tokens` if reasoning may have consumed the budget, or disable thinking.
- For poor-quality or fabricated output, stop delegating that task and complete it with the leader. Do not repeatedly prompt the local model in hope of a better answer.
- Never claim that a delegated change is complete until the leader has inspected the artifact and performed the required verification.
