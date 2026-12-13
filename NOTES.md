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
  config; context handling is left to the Unsloth Studio server cap (384K reported)