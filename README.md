# Local LLM Delegation MCP

An optimized Model Context Protocol (MCP) server designed to dramatically reduce premium token costs by intelligently delegating low-complexity tasks to high-performance local LLMs via a **direct OpenAI-compatible endpoint** (Unsloth Studio, vLLM, LM Studio) or **LiteLLM**.

This server allows you to leverage massive local context windows for "surgical" development tasks (refactoring, unit tests, documentation) while keeping your primary LLM focused on complex architecture and reasoning.

## 🚀 Key Features

- **Provider Routing:** Connect via a direct OpenAI-compatible local endpoint (Unsloth Studio, vLLM, LM Studio) or the LiteLLM router for multi-provider flexibility.
- **Externalized Configuration:** Fine-tune model parameters (temperature, top_p, max_tokens) via `config.yaml`; machine-specific overrides live in the gitignored `config.local.yaml`.
- **Customizable Prompts:** Define your own task templates and system messages in `prompts.yaml`.
- **Token Optimization:** Automatically offload simple tasks to local models like Qwen 2.5/3.5 Coder.
- **Usage Tracking:** Monitor your savings with built-in usage logging and statistics.

## 🛠️ Requirements

- **Local LLM Runner** (e.g., Ollama, vLLM, LM Studio)
- **Python 3.13+**

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/mkpankov/tinfar.git
    cd tinfar
    ```

2.  **Set up secrets:**
    ```bash
    cp .env.example .env
    # Edit .env with your API keys — secrets only (runtime config lives in config.local.yaml)
    ```

3.  **Choose your installation method:**

    **Option A: Global CLI (Recommended for simplicity)**
    Install as a global tool. This adds the `tinfar` command to your PATH.
    ```bash
    pip install .
    # Or using pipx (preferred)
    pipx install .
    ```

    **Option B: Local Environment (Recommended for development)**
    Use a virtual environment and point your MCP client directly to a startup script.
    ```bash
    python -m venv .venv
    source .venv/bin/activate
    pip install .
    ```

## ⚙️ Configuration

The server uses a flexible configuration system built on three layers, each taking precedence over the one before it:

1.  **Base Defaults:** Hardcoded in `config.py`.
2.  **`config.yaml` (tracked template):** Generic defaults that should never be machine-specific.
3.  **`config.local.yaml` (gitignored runtime file):** Your machine's overrides. Seeded automatically from the tracked template on first run; edit this file, not the template.

### Secrets Policy

`.env` holds secrets only — nothing else. Copy `.env.example` to `.env` and set your API key(s) there (it is gitignored). Non-secret runtime config (provider, endpoint URL, model, sampling, `custom_options`) belongs in `config.local.yaml`; environment-variable overrides for these settings no longer exist.

### Provider Routing

Set `provider` in `config.local.yaml` (or the tracked template for a repo-wide change):

- **`direct`** (default) — the OpenAI SDK pointing at any OpenAI-compatible local endpoint. Only standard Chat Completions parameters are sent; unrecognized `custom_options` entries are dropped with a startup warning.
- **`litellm`** — the LiteLLM router, for multi-provider flexibility and provider prefixes (`openai/model`).

### 1. Machine-Specific Overrides (`config.local.yaml`)

The fastest way to switch models without touching tracked files:

```yaml
# config.local.yaml (gitignored)
model:
  name: "unsloth/Qwen4-35B-A3B-GGUF:UD-IQ1_S"
openai_base_url: "http://localhost:8888/v1"
```

**Saved reference templates:** Some tuned configurations are kept as tracked files that are not loaded automatically — copy relevant blocks from them into your `config.local.yaml` when needed:

- [`config.apple.yaml`](./config.apple.yaml) — Apple silicon / MLX tuning for Qwen3-Coder, preserved from the original baseline.
- [`config.wsl.yaml`](./config.wsl.yaml) — WSL2 + Unsloth Studio setup (`localhost:8888`, served Qwen4 GGUF).

To run a saved template as your runtime config, symlink it into place (the gitignored `config.local.yaml` path then points at the tracked file): `ln -s config.wsl.yaml config.local.yaml`.

### 2. Model Tuning (`config.yaml` template / `config.local.yaml`)
Update the `name` to match your local provider's format (e.g., `ollama/qwen2.5-coder`). The provided template is optimized for high-end hardware (e.g., Apple M-series Max).

```yaml
model:
  name: "openai/Qwen3-Coder-30B-A3B-Instruct-MLX-8bit" # Example: OMLX/MLX
  temperature: 0.1
  top_p: 0.80
  max_tokens: 32768
```
*Note: Under `provider=direct`, `name` is a plain model name for your endpoint; LiteLLM provider prefixes (e.g. `openai/model`) apply under `provider=litellm`. Backend-specific knobs go under `custom_options`; legacy `extra_params` entries are migrated automatically on load.*

*Request timeouts: completion calls are bounded by `request_timeout_seconds` in config (default 55 seconds); per call, pass `timeout_seconds` on `local_complete` to raise the cap. The `query_local_llm_with_context` compatibility alias accepts the same keyword.*

### 3. Custom Tasks (`prompts.yaml`)
Define your own tools by adding entries to `prompts.yaml`. Each top-level key becomes a template selected via `task_type=` on `local_complete` (`local_complete(prompt, task_type="code_review", context=...)`); the legacy `query_local_llm_with_context` tool renders these same templates for backward compatibility.

## 🔌 Integration

You can add this server to your preferred client using either the global command or a direct path to the project.

### 1. Gemini Code CLI

**If installed globally (Option A):**
```bash
gemini mcp add tinfar tinfar --trust
```

**If using a direct script or path (Option B):**
```bash
gemini mcp add tinfar /path/to/your/start-script.sh --trust
```

### 2. Claude Code
Add to your `~/.claude.json`:

```json
"mcpServers": {
  "tinfar": {
    "command": "tinfar" // If installed globally; otherwise any wrapper script you have to start it
  }
}
```
*Note: If using a custom startup script (like for OMLX), set the `command` to the absolute path of your script.*

## 🧭 KiloCode Leader Skill

The repository includes a [leader delegation skill](./.kilo/skills/tinfar-leader/SKILL.md) that teaches KiloCode when to offload work, how to pass files without loading them into leader context, and how to review local-model output.

**Use in this repository:** Kilo automatically discovers the project skill at `.kilo/skills/tinfar-leader/SKILL.md`. Start a new Kilo session after cloning or updating the repository to reload skills.

**Install globally for all projects:**

```bash
mkdir -p ~/.config/kilo/skills
cp -R .kilo/skills/tinfar-leader ~/.config/kilo/skills/
```

Restart Kilo after installing globally. The tinfar MCP server must also be configured in the same Kilo environment; the skill supplies delegation guidance, not the MCP connection itself.

## 📊 Usage Tracking

The server logs usage to `mcp_usage.jsonl`. View stats via:
- `get_local_llm_usage_stats` (MCP tool)
- `show-stats` (CLI command - coming soon) or `python show_stats.py`

Entries optionally carry the model and reasoning tokens actually used; the stats tool adds a per-model breakdown and a reasoning-tokens share when they are reported. Set `usage_log_max_bytes` in `config.local.yaml` (default `0` = disabled) to bound log growth: over-cap appends rotate the active log to a single `.prev` backup, which the stats tool still reads alongside the active log.

## 📜 License
MIT
