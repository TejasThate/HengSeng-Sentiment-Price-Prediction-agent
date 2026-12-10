"""Ticker universe loader, contextual alias resolver, and exchange metadata registry (R-06, R-07)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

from hsp.core.errors import ConfigError

_FINANCE_CONTEXT_RE = re.compile(
    r"(주가|주식|종목|실적|목표가|매수|매도|상승|하락|배당|시총|코스피|반도체|HBM|자동차|전기차|반등|폭등|급등|전망|투자|리포트|차트|"
    r"股|港股|恒指|恆指|升|跌|買|賣|業績|目標價|財報|市值|估值|成交|電動車|汽車|新能源|加倉|減持|淡友|牛熊|睇好|睇淡|大漲|大跌|"
    r"芯片|晶片|算力|模型|电报|電報|机构|機構|"
    r"stock|share|shares|price|earnings|revenue|margin|guidance|target|bull|bear|hkex|krx|ev|deliveries|ai|cloud|call|put)",
    flags=re.IGNORECASE,
)


class TickerAliases(BaseModel):
    ticker_code: list[str] = Field(default_factory=list)
    cashtag: list[str] = Field(default_factory=list)
    name: list[str] = Field(default_factory=list)
    nickname: list[str] = Field(default_factory=list)
    ambiguous_terms: list[str] = Field(default_factory=list)
    exclude_context: list[str] = Field(default_factory=list)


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
    """Validated registry of 5 HKEX + 5 KRX assets with contextual disambiguation."""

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
                            raise ConfigError(
                                f"Alias collision in {ex_name}: '{term}' maps to both "
                                f"{seen_aliases[norm]} and {asset.ticker}."
                            )
                        seen_aliases[norm] = asset.ticker

    @classmethod
    def from_yaml(cls, path: Path, aliases_path: Path | None = None) -> "UniverseRegistry":
        if not path.exists():
            raise ConfigError(f"Missing universe file: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        if not isinstance(raw, dict) or "exchanges" not in raw:
            raise ConfigError(f"Invalid universe YAML structure in {path}")
        exchanges = {k: ExchangeSpec.model_validate(v) for k, v in raw["exchanges"].items()}

        # Auto-load sibling config/ticker_aliases.yaml if present
        resolved_aliases = aliases_path or (path.parent / "ticker_aliases.yaml")
        if resolved_aliases.exists():
            with resolved_aliases.open("r", encoding="utf-8") as af:
                alias_raw = yaml.safe_load(af) or {}
            ticker_cfg = alias_raw.get("tickers", {})
            for ex in exchanges.values():
                for asset in ex.assets:
                    entry = ticker_cfg.get(asset.ticker)
                    if not entry:
                        continue
                    extra_aliases = list(entry.get("aliases") or [])
                    ambig = list(entry.get("ambiguous_terms") or [])
                    excl = list(entry.get("exclude_context") or [])
                    ambig_low = {t.strip().lower() for t in ambig}
                    # Merge missing non-ambiguous terms cleanly; move ambiguous terms out of direct aliases
                    existing_codes = {t.strip().lower() for t in asset.aliases.ticker_code}
                    existing_cash = {t.strip().lower() for t in asset.aliases.cashtag}
                    existing_names = {t.strip().lower() for t in asset.aliases.name}
                    existing_nick = {t.strip().lower() for t in asset.aliases.nickname}
                    asset.aliases.ticker_code = [t for t in asset.aliases.ticker_code if t.strip().lower() not in ambig_low]
                    asset.aliases.nickname = [t for t in asset.aliases.nickname if t.strip().lower() not in ambig_low]
                    asset.aliases.name = [t for t in asset.aliases.name if t.strip().lower() not in ambig_low]
                    for term in extra_aliases:
                        low = term.strip().lower()
                        if low in ambig_low:
                            continue
                        if low in existing_codes or low in existing_cash or low in existing_names or low in existing_nick:
                            continue
                        if term.startswith("$") or term.startswith("#"):
                            asset.aliases.cashtag.append(term)
                        elif re.fullmatch(r"\d{4,6}(\.[A-Za-z]{2})?", term):
                            asset.aliases.ticker_code.append(term)
                        else:
                            asset.aliases.name.append(term)
                    asset.aliases.ambiguous_terms = ambig
                    asset.aliases.exclude_context = excl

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

    def resolve_aliases(
        self, text: str, exchange: str
    ) -> list[tuple[str, Literal["ticker_code", "cashtag", "alias"]]]:
        """Extract all context-verified ticker matches in text (supports multi-ticker replies)."""
        if not text:
            return []
        matches: list[tuple[str, Literal["ticker_code", "cashtag", "alias"]]] = []
        for asset in self.all_assets(exchange):
            cleaned_text = _strip_excluded_context(text, asset.aliases.exclude_context)
            if _match_terms(cleaned_text, asset.aliases.cashtag):
                matches.append((asset.ticker, "cashtag"))
                continue
            if _match_terms(cleaned_text, asset.aliases.ticker_code):
                matches.append((asset.ticker, "ticker_code"))
                continue
            if _match_terms(cleaned_text, asset.aliases.name + asset.aliases.nickname):
                matches.append((asset.ticker, "alias"))
                continue
            # Ambiguous terms require financial/stock context and absence of sibling exclusion
            if asset.aliases.ambiguous_terms and _match_terms(cleaned_text, asset.aliases.ambiguous_terms):
                if _FINANCE_CONTEXT_RE.search(cleaned_text):
                    matches.append((asset.ticker, "alias"))
        return matches

    def resolve_alias(
        self, text: str, exchange: str
    ) -> tuple[str, Literal["ticker_code", "cashtag", "alias"]] | None:
        """Match text against ticker aliases, returning highest-priority (ticker, matched_via) or None."""
        hits = self.resolve_aliases(text, exchange)
        return hits[0] if hits else None


def _strip_excluded_context(text: str, exclude_terms: list[str]) -> str:
    """Remove URLs and sibling-company/non-stock phrases before matching ticker aliases."""
    no_urls = re.sub(r"https?://\S+", " ", text or "")
    cleaned = re.sub(r"\s+", " ", no_urls).strip()
    if not exclude_terms:
        return cleaned
    for term in exclude_terms:
        if term:
            cleaned = re.sub(re.escape(term), " ", cleaned, flags=re.IGNORECASE)
    return cleaned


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
