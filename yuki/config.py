"""Configuration loader for yuki.toml and .env without import-time side effects."""

from pathlib import Path
from typing import Any

import tomllib
import os
import re

from pydantic import AliasChoices, BaseModel, Field, field_validator

from dotenv import load_dotenv

from yuki.models import Mode


ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        return ENV_PATTERN.sub(lambda match: os.environ.get(match.group(1), ""), value)

    if isinstance(value, list):
        return [_expand_env(item) for item in value]

    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}

    return value


class AgentConfig(BaseModel):
    name: str = "Yuki"
    locale: str = "en"
    timezone: str = "UTC"
    data_dir: str = "data"
    locales_dir: str = "locales"
    prompts_dir: str | None = None
    soul_file: str = "data/SOUL.md"
    memory_file: str = "data/MEMORY.md"


class LLMConfig(BaseModel):
    provider: str = "openrouter"
    model: str = "anthropic/claude-sonnet-4"
    base_url: str | None = None
    api_key_env: str | None = None
    temperature: float = 0.7
    max_tokens: int = 4096
    timeout_seconds: float = 120.0
    reasoning: str = "none"
    activity_reasoning: str | None = None

    def resolved_base_url(self) -> str:
        if self.base_url:
            return self.base_url.rstrip("/")

        defaults = {
            "openai": "https://api.openai.com/v1",
            "anthropic": "https://api.anthropic.com/v1",
            "openrouter": "https://openrouter.ai/api/v1",
            "ollama": "http://127.0.0.1:11434/v1",
        }
        return defaults.get(self.provider, "https://api.openai.com/v1")

    def resolved_api_key(self) -> str:
        env_name = self.api_key_env
        if not env_name:
            defaults = {
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
            }
            env_name = defaults.get(self.provider, "")

        return os.environ.get(env_name, "").strip() if env_name else ""


class RuntimeConfig(BaseModel):
    activity_interval_seconds: float = Field(
        default=60.0,
        ge=1.0,
        validation_alias=AliasChoices("activity_interval_seconds", "monologue_interval_seconds"),
    )
    message_debounce_seconds: float = Field(default=2.5, ge=0.0)
    typing_hold_seconds: float = Field(default=8.0, ge=0.0)
    dialog_idle_minutes: float = Field(default=15.0, gt=0.0)
    auto_dialog_on_message: bool = True
    quiet_start_hour: int = Field(default=23, ge=0, le=23)
    quiet_end_hour: int = Field(default=8, ge=0, le=23)
    context_token_budget: int = Field(default=24000, ge=2000)
    max_tool_iterations: int = Field(default=8, ge=1, le=32)
    split_delay_min_seconds: float = Field(default=0.6, ge=0.0)
    split_delay_max_seconds: float = Field(default=2.2, ge=0.0)
    background_timeout_seconds: float = Field(default=180.0, ge=5.0)
    mcp_timeout_seconds: float = Field(default=30.0, ge=1.0)


class PushConnectorConfig(BaseModel):
    enabled: bool = False
    host: str = "127.0.0.1"
    port: int = 8766


class TelegramBotConfig(BaseModel):
    enabled: bool = False
    token_env: str = "TELEGRAM_BOT_TOKEN"
    allowed_user_ids: list[int] = Field(default_factory=list)
    primary_user_id: int | None = None
    link_preview: bool = False

    def resolved_token(self) -> str:
        return os.environ.get(self.token_env, "").strip()


class TelegramUserConfig(BaseModel):
    enabled: bool = False
    api_id_env: str = "TELEGRAM_API_ID"
    api_hash_env: str = "TELEGRAM_API_HASH"
    phone_env: str = "TELEGRAM_PHONE"
    session_file: str = "data/telegram.session"
    allowed_user_ids: list[int] = Field(default_factory=list)
    primary_user_id: int | None = None
    link_preview: bool = False

    def resolved_api_id(self) -> int | None:
        raw = os.environ.get(self.api_id_env, "").strip()
        return int(raw) if raw.isdigit() else None

    def resolved_api_hash(self) -> str:
        return os.environ.get(self.api_hash_env, "").strip()

    def resolved_phone(self) -> str:
        return os.environ.get(self.phone_env, "").strip()


class ConnectorsConfig(BaseModel):
    push: PushConnectorConfig = Field(
        default_factory=PushConnectorConfig,
        validation_alias=AliasChoices("push", "web"),
    )
    telegram_bot: TelegramBotConfig = Field(default_factory=TelegramBotConfig)
    telegram_user: TelegramUserConfig = Field(default_factory=TelegramUserConfig)
    custom: list[str] = Field(default_factory=list)


class STTConfig(BaseModel):
    enabled: bool = False
    base_url: str = "https://api.openai.com/v1"
    model: str = "whisper-1"
    api_key_env: str = "STT_API_KEY"

    def resolved_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return (
            os.environ.get(self.api_key_env, "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )


class ImageConfig(BaseModel):
    enabled: bool = False
    provider: str = "openai"
    base_url: str = "https://api.openai.com/v1"
    model: str = "gpt-image-2.6-sunburst"
    api_key_env: str = "OPENAI_API_KEY"
    mcp_url: str = "http://127.0.0.1:5006/mcp"
    mcp_api_key_env: str = "YUKI_MCP_API_KEY"
    references_dir: str = "data/references"
    size: str = "1024x1024"
    quality: str = "medium"
    timeout_seconds: float = 180.0

    def resolved_api_key(self) -> str:
        if self.provider == "mcp":
            return os.environ.get(self.mcp_api_key_env, "").strip() if self.mcp_api_key_env else ""
        if not self.api_key_env:
            return ""
        return (
            os.environ.get(self.api_key_env, "").strip()
            or os.environ.get("OPENAI_API_KEY", "").strip()
        )


class MCPServerConfig(BaseModel):
    command: str | None = None
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    oauth: bool = False
    oauth_scope: str | None = None
    tool_defaults: dict[str, dict[str, Any]] = Field(default_factory=dict)
    watches: list[str] = Field(default_factory=list)
    modes: list[Mode] = Field(default_factory=lambda: ["dialog", "activity"])
    background_allowed: bool = False
    defer: bool = False
    enabled: bool = True
    timeout_seconds: float | None = Field(default=None, ge=1.0)

    @field_validator("modes", mode="before")
    @classmethod
    def _normalize_modes(cls, value: Any) -> Any:
        if not isinstance(value, list):
            return value

        normalized: list[str] = []
        for item in value:
            mode = "activity" if item == "monologue" else item
            if mode not in normalized:
                normalized.append(mode)
        return normalized


class MCPConfig(BaseModel):
    servers: dict[str, MCPServerConfig] = Field(default_factory=dict)
    max_watches: int = Field(default=20, ge=1, le=100)


class YukiConfig(BaseModel):
    base_dir: Path = Field(default_factory=lambda: Path.cwd().resolve(), exclude=True)
    agent: AgentConfig = Field(default_factory=AgentConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
    connectors: ConnectorsConfig = Field(default_factory=ConnectorsConfig)
    stt: STTConfig = Field(default_factory=STTConfig)
    image: ImageConfig = Field(default_factory=ImageConfig)
    mcp: MCPConfig = Field(default_factory=MCPConfig)

    def resolve_path(self, raw: str | Path) -> Path:
        path = Path(raw).expanduser()
        return path if path.is_absolute() else (self.base_dir / path).resolve()

    @property
    def data_path(self) -> Path:
        return self.resolve_path(self.agent.data_dir)

    @property
    def db_path(self) -> Path:
        return self.data_path / "yuki.db"

    @property
    def soul_path(self) -> Path:
        return self.resolve_path(self.agent.soul_file)

    @property
    def memory_path(self) -> Path:
        return self.resolve_path(self.agent.memory_file)

    @property
    def locales_path(self) -> Path:
        return self.resolve_path(self.agent.locales_dir)

    @property
    def prompts_path(self) -> Path:
        if self.agent.prompts_dir:
            return self.resolve_path(self.agent.prompts_dir)

        localized = self.locales_path / self.agent.locale / "prompts"
        if localized.is_dir():
            return localized

        return self.locales_path / "en" / "prompts"

    @property
    def souls_path(self) -> Path:
        localized = self.locales_path / self.agent.locale / "souls"
        if localized.is_dir():
            return localized

        return self.locales_path / "en" / "souls"

    @property
    def activities_path(self) -> Path:
        return self.data_path / "activities"

    @property
    def references_path(self) -> Path:
        return self.resolve_path(self.image.references_dir)

    @property
    def generated_path(self) -> Path:
        return self.data_path / "generated"

    @property
    def mcp_auth_path(self) -> Path:
        return self.data_path / "mcp_auth"


def load_config(config_path: str | Path | None = None, base_dir: str | Path | None = None) -> YukiConfig:
    root = Path(base_dir or os.environ.get("YUKI_HOME") or Path.cwd()).expanduser().resolve()
    load_dotenv(root / ".env")

    path = Path(config_path).expanduser() if config_path else root / "yuki.toml"
    if not path.is_absolute():
        path = (root / path).resolve()

    data: dict[str, Any] = {}
    if path.is_file():
        with open(path, "rb") as file:
            data = _expand_env(tomllib.load(file))
    elif config_path is not None:
        raise FileNotFoundError(f"Config file not found: {path}")

    return YukiConfig(base_dir=root, **data)
