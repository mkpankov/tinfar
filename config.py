import math
import os
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Keys recognized per backend, used to validate custom_options at startup and
# to decide which options are safe to forward as Chat Completions parameters.
OPENAI_COMPATIBLE_PARAMS = frozenset(
    {
        "temperature",
        "top_p",
        "top_k",
        "n",
        "max_tokens",
        "max_completion_tokens",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "logit_bias",
        "seed",
        "response_format",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "stream_options",
        "reasoning_effort",
    }
)

LITELLM_PARAMS = frozenset(
    OPENAI_COMPATIBLE_PARAMS
    | {
        "model",
        "messages",
        "api_key",
        "api_base",
        "client",
        "timeout",
        "request_timeout",
        "max_retries",
        "num_retries",
        "stream",
        "logprobs",
        "top_logprobs",
        "custom_auth_headers",
        "use_chat_template",
        "response_model",
        # Ollama-specific knobs passed through on the LiteLLM path.
        "num_ctx",
        "num_predict",
        "repeat_penalty",
        "mirostat",
        "mirostat_tau",
        "mirostat_eta",
        "min_new_tokens",
        "min_keep",
        "keep_alive",
    }
)


class ModelSettings(BaseModel):
    name: str = "qwen2.5-7b-instruct"
    temperature: float = 0.7
    max_tokens: int = -1
    max_context_tokens: int = 384_000
    top_p: float | None = None
    custom_options: dict[str, Any] = Field(default_factory=dict)


class PromptTemplate(BaseModel):
    system_message: str
    user_template: str = "Context:\n{context}\n\nTask:\n{prompt}"


def _migrate_legacy_model_config(raw: dict[str, Any]) -> dict[str, Any]:
    """Fold deprecated extra_params keys into first-class fields/custom_options."""
    migrated = dict(raw)
    legacy = migrated.pop("extra_params", None)
    if not isinstance(legacy, dict):
        return migrated

    custom_options = dict(migrated.get("custom_options") or {})
    for key, value in legacy.items():
        if key == "temperature":
            migrated["temperature"] = value
            destination = "temperature"
        elif key == "top_p":
            migrated["top_p"] = value
            destination = "top_p"
        else:
            custom_options[key] = value
            destination = f"custom_options.{key}"
        print(
            f"[config] Migrated deprecated 'extra_params.{key}' -> '{destination}'. "
            "Update config.yaml to the new schema."
        )
    migrated["custom_options"] = custom_options
    return migrated


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge mappings; scalars and lists in `override` replace wholesale."""
    merged = dict(base)
    for key, value in override.items():
        existing = merged.get(key)
        if isinstance(existing, dict) and isinstance(value, dict):
            merged[key] = _deep_merge(existing, value)
        else:
            merged[key] = value
    return merged


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Secrets only. `.env` must never carry non-secret runtime config; everything
    # else is YAML-driven (tracked template + untracked local overrides).
    openai_api_key: str = Field(default="none", validation_alias="OPENAI_API_KEY")

    openai_base_url: str = "http://localhost:8888/v1"

    # Completion backend: "direct" uses the OpenAI SDK against any
    # OpenAI-compatible endpoint; "litellm" routes via LiteLLM.
    provider: Literal["direct", "litellm"] = "direct"

    # Retention for mcp_usage.jsonl. 0 (default) disables rotation — the log grows
    # unbounded; when positive, an append that finds the active log already over the
    # cap rotates it to a single `.prev` backup first, bounding disk use to ~2x the cap.
    usage_log_max_bytes: int = 0

    # Server-wide deadline for completion calls (seconds). Every call fails
    # closed with an actionable timeout error rather than waiting the SDK's
    # 600s default; per-request `timeout_seconds` on the core tools overrides it.
    request_timeout_seconds: float = 55.0

    # Paths (Default to absolute paths relative to this file)
    config_path: str = Field(default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    local_config_path: str = Field(
        default=os.path.join(os.path.dirname(__file__), "config.local.yaml"),
        description="Untracked machine-specific runtime overrides; seeded on first run.",
    )
    prompts_path: str = Field(default=os.path.join(os.path.dirname(__file__), "prompts.yaml"))
    usage_log_path: str = Field(default=os.path.join(os.path.dirname(__file__), "mcp_usage.jsonl"))

    # Internal state (loaded from YAML)
    model: ModelSettings = Field(default_factory=ModelSettings)
    prompts: dict[str, PromptTemplate] = Field(default_factory=dict)

    def load_yaml_configs(self):
        """Load settings from YAML files if they exist.

        Precedence (highest wins): built-in defaults -> tracked `config.yaml`
        template -> untracked `config.local.yaml` runtime overrides, which is
        seeded from the template on first run. Secrets are read from `.env` only.
        """
        # Ensure we look for .env in the project root as well
        env_file = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(env_file):
            # Manually trigger load_dotenv to ensure env vars are populated
            # since Pydantic might have already initialized with CWD defaults
            from dotenv import load_dotenv

            load_dotenv(env_file, override=True)

        self._seed_local_config()

        config_data: dict[str, Any] = {}
        for path in (self.config_path, self.local_config_path):
            if not os.path.exists(path):
                continue
            with open(path) as f:
                loaded = yaml.safe_load(f)
            if isinstance(loaded, dict) and loaded:
                config_data = _deep_merge(config_data, loaded)

        model_raw = config_data.get("model")
        if isinstance(model_raw, dict):
            self.model = ModelSettings(**_migrate_legacy_model_config(model_raw))

        # provider is settable from YAML only; there is no env override by policy.
        yaml_provider = config_data.get("provider")
        if isinstance(yaml_provider, str):
            if yaml_provider in ("direct", "litellm"):
                self.provider = yaml_provider
            else:
                print(
                    f"[config] Ignoring invalid provider '{yaml_provider}' "
                    f"in YAML config; using '{self.provider}'."
                )

        base_url = config_data.get("openai_base_url")
        if isinstance(base_url, str) and base_url.strip():
            self.openai_base_url = base_url.strip()

        timeout_override = config_data.get("request_timeout_seconds")
        if isinstance(timeout_override, (int, float)):
            self.request_timeout_seconds = float(timeout_override)

        max_bytes_override = config_data.get("usage_log_max_bytes")
        if (
            isinstance(max_bytes_override, (int, float))
            and not isinstance(max_bytes_override, bool)  # bools are ints, never a cap
        ):
            as_float = float(max_bytes_override)
            if math.isnan(as_float) or math.isinf(as_float):
                print(
                    f"[config] Ignoring non-finite usage_log_max_bytes={max_bytes_override!r} "
                    "in YAML config; rotation stays disabled (0)."
                )
            else:
                resolved_cap = int(as_float)
                if resolved_cap < 0:
                    print(
                        f"[config] Ignoring negative usage_log_max_bytes={resolved_cap} in YAML "
                        "config; rotation stays disabled (0)."
                    )
                else:
                    self.usage_log_max_bytes = resolved_cap

        if os.path.exists(self.prompts_path):
            with open(self.prompts_path) as f:
                prompts_data = yaml.safe_load(f)
                if prompts_data:
                    self.prompts = {k: PromptTemplate(**v) for k, v in prompts_data.items()}

        # Ensure default prompts exist
        if "general" not in self.prompts:
            self.prompts["general"] = PromptTemplate(
                system_message="You are a helpful assistant. Provide concise, accurate responses.",
                user_template="{prompt}",
            )

        self.validate_custom_options()

    def _seed_local_config(self) -> None:
        """Create the untracked runtime config file from the tracked template."""
        if os.path.exists(self.local_config_path):
            return
        if not os.path.exists(self.config_path):
            return
        header = (
            "# Machine-local runtime overrides — gitignored, seeded from the tracked\n"
            "# config.yaml template on first run. Values here take precedence over it.\n"
            "# Secrets belong only in .env; this file must never contain API keys.\n"
        )
        with open(self.config_path) as f:
            template = f.read()
        with open(self.local_config_path, "w") as f:
            f.write(header + template)
        print(
            f"[config] Seeded '{os.path.basename(self.local_config_path)}' from the tracked "
            f"config template; put machine-specific overrides in it."
        )

    def validate_custom_options(self) -> None:
        """Warn once per custom_options key not recognized for the active provider."""
        known = OPENAI_COMPATIBLE_PARAMS if self.provider == "direct" else LITELLM_PARAMS
        for key in sorted(self.model.custom_options):
            if key not in known:
                print(
                    f"[config] Warning: custom_options '{key}' is not recognized for provider "
                    f"'{self.provider}'. It will be dropped at runtime; "
                    f"switch providers or remove this key."
                )


# Global settings instance
settings = Settings()
settings.load_yaml_configs()
