"""Typed configuration loader for environment secrets and YAML configs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from hsp.core.errors import ConfigError


class EnvSecrets(BaseSettings):
    """Environment secrets loaded strictly from .env or environment variables."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    apify_token: SecretStr | None = Field(default=None, alias="APIFY_TOKEN")
    exa_api_key: SecretStr | None = Field(default=None, alias="EXA_API_KEY")
    tavily_api_key: SecretStr | None = Field(default=None, alias="TAVILY_API_KEY")
    gemini_api_key: SecretStr | None = Field(default=None, alias="GEMINI_API_KEY")
    openai_api_key: SecretStr | None = Field(default=None, alias="OPENAI_API_KEY")
    author_hash_salt: str = Field(default="hsp-default-salt-v1", alias="AUTHOR_HASH_SALT")

    def secret_values(self) -> list[str]:
        """Return raw non-empty secret strings for log redaction."""
        values: list[str] = []
        for field_name in (
            "apify_token",
            "exa_api_key",
            "tavily_api_key",
            "gemini_api_key",
            "openai_api_key",
        ):
            val = getattr(self, field_name)
            if val is not None and val.get_secret_value().strip():
                values.append(val.get_secret_value().strip())
        return values


class CostGuardsConfig(BaseModel):
    """Hard caps for API usage to prevent runaway scraping costs."""

    apify_total_max_usd: float = 4.50
    market_total_max_usd: float = 0.60
    lihkg_per_ticker_max_usd: float = 0.35
    lihkg_total_max_usd: float = 1.50
    naver_total_max_usd: float = 1.75
    telegram_total_max_usd: float = 0.65
    exa_max_requests_per_run: int = 100
    tavily_max_requests_per_run: int = 50


class ProjectPathsConfig(BaseModel):
    """Project storage paths."""

    name: str = "hengseng-sentiment-agent"
    db_path: Path = Path("data/hsp.duckdb")
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    reports_dir: Path = Path("reports/generated")


class CollectionConfig(BaseModel):
    """Collection window and safety flags."""

    lookback_days: int = 10
    market_history_range: str = "5y"
    krx_crosscheck_days: int = 10
    allow_mock: bool = False
    dry_run: bool = False


class LihkgConfig(BaseModel):
    top_n_threads_per_ticker: int = 5
    max_replies_per_thread: int = 10
    max_items_search: int = 25
    use_residential_proxy_fallback: bool = True
    enable_ai_labels: bool = False


class NaverConfig(BaseModel):
    max_results_per_ticker: int = 100
    filter_auto_price_alerts: bool = True


class TelegramConfig(BaseModel):
    max_messages_per_channel: int = 80


class ExaConfig(BaseModel):
    category: str = "news"
    num_results_per_query: int = 20
    include_text_chars: int = 1500
    use_highlights: bool = True


class TavilyConfig(BaseModel):
    enabled: bool = False
    topic: str = "news"
    max_results: int = 10


class SettingsConfig(BaseModel):
    """Top-level settings.yaml schema."""

    project: ProjectPathsConfig = Field(default_factory=ProjectPathsConfig)
    collection: CollectionConfig = Field(default_factory=CollectionConfig)
    cost_guards: CostGuardsConfig = Field(default_factory=CostGuardsConfig)
    lihkg: LihkgConfig = Field(default_factory=LihkgConfig)
    naver: NaverConfig = Field(default_factory=NaverConfig)
    telegram: TelegramConfig = Field(default_factory=TelegramConfig)
    exa: ExaConfig = Field(default_factory=ExaConfig)
    tavily: TavilyConfig = Field(default_factory=TavilyConfig)


class SocialSourceSpec(BaseModel):
    id: str
    role: str
    type: str
    actor_slug: str
    actor_id: str | None = None
    fallback_actor_slug: str | None = None
    fallback_actor_id: str | None = None
    notes: str = ""


class SourcesConfig(BaseModel):
    """Validates R-05: at least 2 distinct social sources per exchange."""

    social_sources: dict[str, list[SocialSourceSpec]]
    news_sources: dict[str, Any]
    market_sources: dict[str, Any]

    @model_validator(mode="after")
    def validate_min_two_sources(self) -> "SourcesConfig":
        for exchange in ("HKEX", "KRX"):
            entries = self.social_sources.get(exchange, [])
            unique_ids = {item.id for item in entries}
            if len(unique_ids) < 2:
                raise ConfigError(
                    f"Exchange {exchange} must define at least 2 distinct social sources (got {len(unique_ids)})."
                )
        return self


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"Missing configuration file: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ConfigError(f"Malformed YAML mapping in {path}")
    return data


def load_settings(root_dir: Path | None = None) -> tuple[SettingsConfig, SourcesConfig, EnvSecrets, Path]:
    """Load and validate settings.yaml, sources.yaml, and .env secrets."""
    base = (root_dir or Path.cwd()).resolve()
    settings_data = _load_yaml(base / "config" / "settings.yaml")
    sources_data = _load_yaml(base / "config" / "sources.yaml")
    settings = SettingsConfig.model_validate(settings_data)
    sources = SourcesConfig.model_validate(sources_data)
    secrets = EnvSecrets(_env_file=base / ".env")
    return settings, sources, secrets, base
