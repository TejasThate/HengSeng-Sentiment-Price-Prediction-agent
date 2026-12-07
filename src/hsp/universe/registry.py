"""Ticker universe loader, alias resolver, and exchange metadata registry (R-06, R-07)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, model_validator

from hsp.core.errors import ConfigError


class TickerAliases(BaseModel):
    ticker_code: list[str] = Field(default_factory=list)
    cashtag: list[str] = Field(default_factory=list)
    name: list[str] = Field(default_factory=list)
    nickname: list[str] = Field(default_factory=list)


class AssetSpec(BaseModel):
    ticker: str
    code: str
    apify_symbol: str
    aastocks_code: str | None = None
    asset_name: str
    sector: str = ""
    exchange: Literal["HKEX", "KRX"] = "HKEX"
    calendar_code: str = "XHKG"
    timezone: str = "Asia/Hong_Kong"
    currency: str = "HKD"
    aliases: TickerAliases


class ExchangeSpec(BaseModel):
    calendar_code: str
    timezone: str
    currency: str
    assets: list[AssetSpec]


class UniverseRegistry:
    """Validated registry of 5 HKEX + 5 KRX assets and collision-checked aliases."""

    def __init__(self, exchanges: dict[str, ExchangeSpec]) -> None:
        self.exchanges = exchanges
        self._assets_by_ticker: dict[str, AssetSpec] = {}
        for ex_name in ("HKEX", "KRX"):
            ex = exchanges.get(ex_name)
            if ex is None:
                raise ConfigError(f"Missing exchange '{ex_name}' in universe.yaml")
            if len(ex.assets) != 5:
                raise ConfigError(
                    f"Exchange {ex_name} must define exactly 5 assets (R-06), found {len(ex.assets)}."
                )
            seen_aliases: dict[str, str] = {}
            for asset in ex.assets:
                asset.exchange = ex_name  # type: ignore[assignment]
                asset.calendar_code = ex.calendar_code
                asset.timezone = ex.timezone
                asset.currency = ex.currency
                self._assets_by_ticker[asset.ticker] = asset
                for group in (
                    asset.aliases.ticker_code,
                    asset.aliases.cashtag,
                    asset.aliases.name,
                    asset.aliases.nickname,
                ):
                    for term in group:
                        norm = term.strip().lower()
                        if norm in seen_aliases and seen_aliases[norm] != asset.ticker:
                            # Allow intentional shared nicknames only if explicitly non-unique?
                            # Fail fast on collisions for strict R-07 disambiguation.
                            raise ConfigError(
                                f"Alias collision in {ex_name}: '{term}' maps to both "
                                f"{seen_aliases[norm]} and {asset.ticker}."
                            )
                        seen_aliases[norm] = asset.ticker

    @classmethod
    def from_yaml(cls, path: Path) -> "UniverseRegistry":
        if not path.exists():
            raise ConfigError(f"Missing universe file: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict) or "exchanges" not in raw:
            raise ConfigError(f"Invalid universe YAML structure in {path}")
        exchanges = {k: ExchangeSpec.model_validate(v) for k, v in raw["exchanges"].items()}
        return cls(exchanges)

    def all_assets(self, exchange: str | None = None) -> list[AssetSpec]:
        if exchange is None:
            return list(self._assets_by_ticker.values())
        if exchange not in self.exchanges:
            raise ConfigError(f"Unknown exchange: {exchange}")
        return list(self.exchanges[exchange].assets)

    def get_asset(self, ticker: str) -> AssetSpec:
        if ticker not in self._assets_by_ticker:
            raise ConfigError(f"Unknown ticker: {ticker}")
        return self._assets_by_ticker[ticker]

    def resolve_alias(
        self, text: str, exchange: str
    ) -> tuple[str, Literal["ticker_code", "cashtag", "alias"]] | None:
        """Match text against ticker aliases, returning (ticker, matched_via) or None."""
        if not text:
            return None
        for asset in self.all_assets(exchange):
            if _match_terms(text, asset.aliases.cashtag):
                return asset.ticker, "cashtag"
            if _match_terms(text, asset.aliases.ticker_code):
                return asset.ticker, "ticker_code"
            if _match_terms(text, asset.aliases.name + asset.aliases.nickname):
                return asset.ticker, "alias"
        return None


def _is_ascii_word(term: str) -> bool:
    return all(ord(ch) < 128 for ch in term)


def _match_terms(text: str, terms: list[str]) -> bool:
    low_text = text.lower()
    for raw in terms:
        term = raw.strip()
        if not term:
            continue
        if _is_ascii_word(term):
            escaped = re.escape(term)
            pattern = rf"(?<![A-Za-z0-9]){escaped}(?![A-Za-z0-9])"
            if re.search(pattern, text, flags=re.IGNORECASE):
                return True
        else:
            if term.lower() in low_text:
                return True
    return False
