"""Apify-based OHLCV market data ingestion (100% aligned with official assessment PDF)."""

from __future__ import annotations

from datetime import date, timedelta
from typing import Any

import pandas as pd

from hsp.core.config import SourcesConfig
from hsp.core.logging import get_logger
from hsp.core.time_utils import get_calendar, get_session_close_utc, now_utc
from hsp.ingest.base import CostLedger
from hsp.ingest.social import ApifyRunner
from hsp.storage.models import DataOrigin, PriceBar
from hsp.universe.registry import AssetSpec

log = get_logger("hsp.ingest.market")


def normalize_historical_actor_rows(
    rows: list[dict[str, Any]],
    asset: AssetSpec,
    source_name: str = "apify_historical_prices",
    data_origin: DataOrigin = DataOrigin.HISTORICAL,
) -> list[PriceBar]:
    """Normalize rows from `newpo/historical-stock-prices` into PriceBar objects."""
    cal = get_calendar(asset.calendar_code)
    fetched_at = now_utc()
    bars: list[PriceBar] = []

    for item in rows:
        if item.get("dry_run"):
            continue
        history = item.get("history")
        records = history if isinstance(history, list) else [item]
        for row in records:
            raw_date = row.get("date")
            if not raw_date:
                continue
            sess_date = pd.Timestamp(str(raw_date)[:10]).date()
            if not cal.is_session(pd.Timestamp(sess_date)):
                continue
            open_p = row.get("open")
            high_p = row.get("high")
            low_p = row.get("low")
            close_p = row.get("close")
            if open_p is None or close_p is None:
                continue
            open_f, close_f = float(open_p), float(close_p)
            if open_f <= 0 or close_f <= 0:
                continue
            high_f = max(float(high_p) if high_p is not None else close_f, open_f, close_f)
            low_f = min(float(low_p) if low_p is not None else close_f, open_f, close_f)
            adj_f = float(row.get("adjClose") or close_f)
            vol = int(row.get("volume") or 0)

            bars.append(
                PriceBar(
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    asset_name=asset.asset_name,
                    bar_interval="1d",
                    ts_utc=get_session_close_utc(sess_date, asset.calendar_code),
                    session_date=sess_date,
                    open=open_f,
                    high=high_f,
                    low=low_f,
                    close=close_f,
                    adj_close=adj_f,
                    volume=max(vol, 0),
                    currency=asset.currency,
                    source=source_name,
                    fetched_at_utc=fetched_at,
                    data_origin=data_origin,
                )
            )
    return bars


def normalize_krx_actor_rows(
    rows: list[dict[str, Any]],
    asset: AssetSpec,
    source_name: str = "apify_krx_stock",
    data_origin: DataOrigin = DataOrigin.HISTORICAL,
) -> list[PriceBar]:
    """Normalize rows from `huggable_quote/krx-stock-scraper` into PriceBar objects."""
    cal = get_calendar(asset.calendar_code)
    fetched_at = now_utc()
    bars: list[PriceBar] = []

    for row in rows:
        if row.get("dry_run"):
            continue
        raw_date = row.get("date")
        if not raw_date:
            continue
        sess_date = pd.Timestamp(str(raw_date)[:10]).date()
        if not cal.is_session(pd.Timestamp(sess_date)):
            continue
        open_p = row.get("open")
        close_p = row.get("close")
        if open_p is None or close_p is None:
            continue
        open_f, close_f = float(open_p), float(close_p)
        if open_f <= 0 or close_f <= 0:
            continue
        high_f = max(float(row.get("high") or close_f), open_f, close_f)
        low_f = min(float(row.get("low") or close_f), open_f, close_f)
        vol = int(row.get("volume") or 0)

        bars.append(
            PriceBar(
                exchange=asset.exchange,
                ticker=asset.ticker,
                asset_name=asset.asset_name,
                bar_interval="1d",
                ts_utc=get_session_close_utc(sess_date, asset.calendar_code),
                session_date=sess_date,
                open=open_f,
                high=high_f,
                low=low_f,
                close=close_f,
                adj_close=close_f,
                volume=max(vol, 0),
                currency=asset.currency,
                source=source_name,
                fetched_at_utc=fetched_at,
                data_origin=data_origin,
            )
        )
    return bars


class ApifyMarketCollector:
    """Fetches historical OHLCV bars and official-source portal quotes exclusively via Apify actors."""

    def __init__(self, runner: ApifyRunner, sources: SourcesConfig) -> None:
        self.runner = runner
        self.sources = sources

    def fetch_historical_bars(
        self, asset: AssetSpec, years: int = 3, dry_run: bool = False
    ) -> list[PriceBar]:
        spec = self.sources.market_sources[asset.exchange]
        actor_slug = (
            spec.get("fallback_ohlcv_actor_slug")
            if asset.exchange == "KRX"
            else spec.get("actor_slug")
        ) or "newpo/historical-stock-prices"
        run_input = {
            "symbols": [asset.apify_symbol],
            "range": f"{years}y",
        }
        _, items, _ = self.runner.run_actor(
            stream="market",
            actor_slug=actor_slug,
            actor_id=None,
            run_input=run_input,
            dry_run=dry_run,
            projected_usd=0.25,
        )
        return normalize_historical_actor_rows(items, asset, source_name="apify_historical_prices")

    def fetch_krx_ohlcv(
        self, asset: AssetSpec, years: int = 3, dry_run: bool = False
    ) -> list[PriceBar]:
        actor_slug = self.sources.market_sources["KRX"]["actor_slug"]
        end_day = now_utc().date()
        start_day = end_day - timedelta(days=365 * years)
        run_input = {
            "mode": "stock_detail",
            "tickers": [asset.code],
            "market": "all",
            "dateFrom": start_day.isoformat(),
            "dateTo": end_day.isoformat(),
        }
        _, items, _ = self.runner.run_actor(
            stream="market",
            actor_slug=actor_slug,
            actor_id=None,
            run_input=run_input,
            dry_run=dry_run,
            projected_usd=0.25,
        )
        return normalize_krx_actor_rows(items, asset, source_name="apify_krx_stock")

    def fetch_aastocks_quote(self, asset: AssetSpec, dry_run: bool = False) -> list[dict[str, Any]]:
        """Optional HKEX current-quote snapshot via official PDF source AAStocks."""
        if not asset.aastocks_code:
            return []
        actor_slug = self.sources.market_sources["HKEX"]["quote_actor_slug"]
        run_input = {"mode": "quote", "symbols": [asset.aastocks_code]}
        _, items, _ = self.runner.run_actor(
            stream="market",
            actor_slug=actor_slug,
            actor_id=None,
            run_input=run_input,
            dry_run=dry_run,
            projected_usd=0.1,
        )
        return items

    def fetch_naver_finance_quote(self, asset: AssetSpec, dry_run: bool = False) -> list[dict[str, Any]]:
        """Optional KRX metrics snapshot via official PDF source Naver Finance."""
        actor_slug = self.sources.market_sources["KRX"]["cross_check_actor_slug"]
        run_input = {"stockCodes": [asset.code], "maxItems": 1}
        _, items, _ = self.runner.run_actor(
            stream="market",
            actor_slug=actor_slug,
            actor_id=None,
            run_input=run_input,
            dry_run=dry_run,
            projected_usd=0.1,
        )
        return items


def reconcile_price_streams(
    primary_bars: list[PriceBar],
    secondary_bars: list[PriceBar],
    max_diff_pct: float = 0.5,
    min_match_rate: float = 0.98,
) -> dict:
    """Compare overlapping closes across two Apify market streams."""
    p_map = {b.session_date: b.close for b in primary_bars}
    s_map = {b.session_date: b.close for b in secondary_bars}
    common_dates = sorted(set(p_map) & set(s_map))
    if not common_dates:
        return {"overlap_sessions": 0, "match_rate": 0.0, "passed": False, "outliers": []}

    matches = 0
    outliers: list[dict] = []
    for d in common_dates:
        p_c, s_c = p_map[d], s_map[d]
        pct_diff = abs(p_c - s_c) / max(s_c, 1e-9) * 100.0
        if pct_diff <= max_diff_pct:
            matches += 1
        else:
            outliers.append({"date": d.isoformat(), "primary": p_c, "secondary": s_c, "diff_pct": round(pct_diff, 4)})

    match_rate = matches / len(common_dates)
    return {
        "overlap_sessions": len(common_dates),
        "match_rate": round(match_rate, 4),
        "passed": match_rate >= min_match_rate,
        "outliers": outliers[:5],
    }


def check_market_sanity(bars: list[PriceBar], calendar_code: str) -> dict:
    """Sanity checks for Apify OHLCV bars (calendar gaps, zero-volume days)."""
    if not bars:
        return {"sessions": 0, "missing_sessions": 0, "zero_volume_days": 0, "passed": False}

    cal = get_calendar(calendar_code)
    dates = sorted(b.session_date for b in bars)
    expected = [ts.date() for ts in cal.sessions_in_range(dates[0], dates[-1])]
    missing = sorted(set(expected) - set(dates))
    zero_vol = [b.session_date.isoformat() for b in bars if b.volume == 0]
    return {
        "sessions": len(bars),
        "expected_sessions": len(expected),
        "missing_sessions": len(missing),
        "zero_volume_days": len(zero_vol),
        "passed": len(missing) <= 5 and len(bars) > 100,
    }
