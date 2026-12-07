"""Exa (+ optional Tavily) financial news ingestion with strict date confidence gating (R-04, R-12)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from exa_py import Exa
from tenacity import retry, stop_after_attempt, wait_exponential

from hsp.core.config import SettingsConfig
from hsp.core.errors import IngestionError
from hsp.core.logging import get_logger, redact
from hsp.core.time_utils import lookback_window_utc, now_utc, to_utc
from hsp.ingest.base import CostLedger, hash_payload, new_run_id
from hsp.storage.duckdb_store import DuckDBStore, write_raw_jsonl
from hsp.storage.models import DataOrigin, NewsItem, SourceRun, make_news_id
from hsp.universe.registry import AssetSpec, UniverseRegistry

log = get_logger("hsp.ingest.news")

_TRACKING_PARAMS = {"utm_source", "utm_medium", "utm_campaign", "utm_term", "utm_content", "fbclid", "gclid"}


def canonicalize_url(raw_url: str) -> tuple[str, str]:
    """Normalize URL by stripping tracking query params and extracting clean domain."""
    parsed = urlparse(raw_url.strip())
    clean_query = urlencode(
        [(k, v) for k, v in parse_qsl(parsed.query) if k.lower() not in _TRACKING_PARAMS]
    )
    domain = parsed.netloc.lower().removeprefix("www.")
    canonical = urlunparse((parsed.scheme.lower() or "https", domain, parsed.path.rstrip("/") or "/", "", clean_query, ""))
    return canonical, domain


def parse_exa_published_date(
    published_raw: str | None, retrieved_at_utc: datetime
) -> tuple[datetime | None, Literal["datetime", "date_only", "unknown"], Literal["high", "medium", "low"], datetime]:
    """Handle Exa publishedDate semantics cleanly (Section 3.3 #6).

    Date-only strings (or midnight 00:00:00.000Z placeholders) get date_confidence='low'
    and available_at_utc=retrieved_at_utc so they never leak intraday future timing.
    """
    if not published_raw:
        return None, "unknown", "low", retrieved_at_utc

    raw = published_raw.strip()
    is_date_only = bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw)) or raw.endswith("00:00:00.000Z") or raw.endswith("T00:00:00Z")
    try:
        dt = to_utc(f"{raw}T00:00:00+00:00" if len(raw) == 10 else raw)
    except Exception:
        return None, "unknown", "low", retrieved_at_utc

    if is_date_only:
        return dt, "date_only", "low", retrieved_at_utc

    avail = min(dt, retrieved_at_utc) if dt > retrieved_at_utc else dt
    return dt, "datetime", "high", avail


def normalize_exa_results(
    results: list[dict[str, Any]],
    asset: AssetSpec,
    run_id: str,
    retrieved_at_utc: datetime,
    data_origin: DataOrigin = DataOrigin.REAL,
) -> list[NewsItem]:
    """Convert raw Exa search results into deduplicated NewsItem rows."""
    seen_urls: set[str] = set()
    items: list[NewsItem] = []

    for r in results:
        url = str(r.get("url") or "").strip()
        if not url:
            continue
        canonical, domain = canonicalize_url(url)
        if canonical in seen_urls:
            continue
        seen_urls.add(canonical)

        pub_raw = r.get("published_date") or r.get("publishedDate")
        pub_utc, prec, conf, avail_utc = parse_exa_published_date(
            str(pub_raw) if pub_raw else None, retrieved_at_utc
        )
        highlights_val = r.get("highlights")
        highlights = "\n".join(highlights_val) if isinstance(highlights_val, list) else (str(highlights_val) if highlights_val else None)
        text_val = str(r.get("text") or "").strip() or None

        items.append(
            NewsItem(
                news_id=make_news_id("exa", canonical),
                provider="exa",
                run_id=run_id,
                url=url,
                url_canonical=canonical,
                domain=domain,
                title=str(r.get("title") or "").strip() or canonical,
                highlights=highlights,
                text_excerpt=text_val[:1500] if text_val else None,
                lang="zh" if asset.exchange == "HKEX" else "ko",
                matched_ticker=asset.ticker,
                published_at_raw=str(pub_raw) if pub_raw else None,
                published_at_utc=pub_utc,
                date_precision=prec,
                date_source="exa",
                date_confidence=conf,
                retrieved_at_utc=retrieved_at_utc,
                available_at_utc=avail_utc,
                data_origin=data_origin,
            )
        )
    return items


class ExaCollector:
    """Fetches recent asset news using Exa /search with category='news'."""

    def __init__(
        self,
        api_key: str | None,
        settings: SettingsConfig,
        store: DuckDBStore,
        ledger: CostLedger,
        known_secrets: list[str] | None = None,
    ) -> None:
        self.api_key = api_key
        self.settings = settings
        self.store = store
        self.ledger = ledger
        self.known_secrets = known_secrets or []
        self._client = Exa(api_key=api_key) if api_key else None

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=1, max=6), reraise=True)
    def _query_exa(self, query: str, start_iso: str, end_iso: str) -> list[dict[str, Any]]:
        if self._client is None:
            raise IngestionError("EXA_API_KEY is missing in .env; cannot run live Exa news search.")
        self.ledger.consume_exa_request()
        resp = self._client.search(
            query=query,
            category=self.settings.exa.category,
            num_results=self.settings.exa.num_results_per_query,
            start_published_date=start_iso,
            end_published_date=end_iso,
            contents={
                "text": {"max_characters": self.settings.exa.include_text_chars},
                "highlights": self.settings.exa.use_highlights,
            },
        )
        rows: list[dict[str, Any]] = []
        for item in getattr(resp, "results", []):
            rows.append(
                {
                    "title": getattr(item, "title", None),
                    "url": getattr(item, "url", None),
                    "published_date": getattr(item, "published_date", None),
                    "text": getattr(item, "text", None),
                    "highlights": getattr(item, "highlights", None),
                }
            )
        return rows

    def collect_universe(
        self,
        registry: UniverseRegistry,
        exchange: str | None = None,
        dry_run: bool = False,
    ) -> list[NewsItem]:
        start_utc, end_utc = lookback_window_utc(self.settings.collection.lookback_days)
        start_iso = start_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = end_utc.strftime("%Y-%m-%dT%H:%M:%SZ")

        assets = registry.all_assets(exchange)
        collected: list[NewsItem] = []

        for asset in assets:
            local_name = next((n for n in asset.aliases.name if any(ord(c) >= 128 for c in n)), asset.asset_name)
            queries = [
                f'"{asset.asset_name}" OR "{asset.code}" stock news earnings market',
                f"{local_name} {asset.code} stock news",
            ]
            run_id = new_run_id(f"exa_{asset.code}")
            started_at = now_utc()
            in_hash = hash_payload({"ticker": asset.ticker, "queries": queries, "start": start_iso, "end": end_iso})

            if dry_run:
                raw_path, raw_sha = write_raw_jsonl(
                    self.settings.project.raw_dir, "exa", run_id, [{"dry_run": True, "queries": queries}]
                )
                self.store.record_source_run(
                    SourceRun(
                        run_id=run_id,
                        provider="exa",
                        actor_slug="exa/search",
                        actor_id="exa-py",
                        input_hash=in_hash,
                        started_at=started_at,
                        finished_at=now_utc(),
                        n_items=0,
                        cost_usd=0.0,
                        status="DRY_RUN",
                        raw_path=str(raw_path),
                        raw_sha256=raw_sha,
                        data_origin=DataOrigin.REAL,
                    )
                )
                continue

            raw_rows: list[dict[str, Any]] = []
            for q in queries:
                try:
                    raw_rows.extend(self._query_exa(q, start_iso, end_iso))
                except Exception as exc:
                    msg = redact(str(exc), self.known_secrets)
                    raise IngestionError(f"Exa query failed for {asset.ticker}: {msg}") from exc

            retrieved_at = now_utc()
            raw_path, raw_sha = write_raw_jsonl(self.settings.project.raw_dir, "exa", run_id, raw_rows)
            self.store.record_source_run(
                SourceRun(
                    run_id=run_id,
                    provider="exa",
                    actor_slug="exa/search",
                    actor_id="exa-py",
                    input_hash=in_hash,
                    started_at=started_at,
                    finished_at=retrieved_at,
                    n_items=len(raw_rows),
                    cost_usd=round(len(queries) * 0.005, 4),
                    status="OK" if raw_rows else "EMPTY",
                    raw_path=str(raw_path),
                    raw_sha256=raw_sha,
                    data_origin=DataOrigin.REAL,
                )
            )
            collected.extend(normalize_exa_results(raw_rows, asset, run_id, retrieved_at))

        return collected
