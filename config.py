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


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Core Environment Variables (backwards compatible)
    openai_api_key: str = Field(default="none", validation_alias="OPENAI_API_KEY")
    openai_base_url: str = Field(
        default="http://localhost:8888/v1",
        validation_alias="OPENAI_BASE_URL",
    )
    local_model_name: str | None = Field(default=None, validation_alias="LOCAL_MODEL_NAME")

    # Completion backend: "direct" uses the OpenAI SDK against any
    # OpenAI-compatible endpoint; "litellm" routes via LiteLLM.
    provider: Literal["direct", "litellm"] = "direct"

    # Paths (Default to absolute paths relative to this file)
    config_path: str = Field(default=os.path.join(os.path.dirname(__file__), "config.yaml"))
    prompts_path: str = Field(default=os.path.join(os.path.dirname(__file__), "prompts.yaml"))
    usage_log_path: str = Field(default=os.path.join(os.path.dirname(__file__), "mcp_usage.jsonl"))

    # Internal state (loaded from YAML)
    model: ModelSettings = Field(default_factory=ModelSettings)
    prompts: dict[str, PromptTemplate] = Field(default_factory=dict)

    def load_yaml_configs(self):
        """Load settings from YAML files if they exist."""
        # Ensure we look for .env in the project root as well
        env_file = os.path.join(os.path.dirname(__file__), ".env")
        if os.path.exists(env_file):
            # Manually trigger load_dotenv to ensure env vars are populated
            # since Pydantic might have already initialized with CWD defaults
            from dotenv import load_dotenv

            load_dotenv(env_file, override=True)

        if os.path.exists(self.config_path):
            with open(self.config_path) as f:
                config_data = yaml.safe_load(f)
            if isinstance(config_data, dict):
                if "model" in config_data:
                    self.model = ModelSettings(**_migrate_legacy_model_config(config_data["model"]))

                # provider is also settable from config.yaml; the PROVIDER env
                # override takes precedence per the documented hierarchy.
                yaml_provider = config_data.get("provider")
                if isinstance(yaml_provider, str) and not os.environ.get("PROVIDER"):
                    if yaml_provider in ("direct", "litellm"):
                        self.provider = yaml_provider
                    else:
                        print(
                            f"[config] Ignoring invalid provider '{yaml_provider}' "
                            f"in {self.config_path}; using '{self.provider}'."
                        )

        # Override model name if environment variable is set
        if self.local_model_name:
            self.model.name = self.local_model_name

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
