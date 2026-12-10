"""Apify-based OHLCV market data ingestion (100% aligned with official assessment PDF)."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pandas as pd

from hsp.core.config import SourcesConfig
from hsp.core.logging import get_logger
from hsp.core.time_utils import get_calendar, get_session_close_utc, now_utc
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
        item_sym = str(item.get("symbol") or "").strip().upper()
        if item_sym and item_sym != asset.apify_symbol.upper():
            continue

        history = item.get("bars") or item.get("history")
        records = history if isinstance(history, list) else [item]
        for row in records:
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
            high_p = row.get("high")
            low_p = row.get("low")
            flags: list[str] = []
            clamped = False
            if high_p is not None and float(high_p) < max(open_f, close_f) - 1e-9:
                clamped = True
                flags.append(f"HIGH_LT_BODY({high_p})")
            if low_p is not None and float(low_p) > min(open_f, close_f) + 1e-9:
                clamped = True
                flags.append(f"LOW_GT_BODY({low_p})")
            raw_vol = row.get("volume")
            if raw_vol is not None and int(raw_vol) < 0:
                flags.append(f"NEG_VOLUME({raw_vol})")
            high_f = max(float(high_p) if high_p is not None else close_f, open_f, close_f)
            low_f = min(float(low_p) if low_p is not None else close_f, open_f, close_f)
            adj_raw = row.get("adj_close") if row.get("adj_close") is not None else row.get("adjClose")
            adj_f = float(adj_raw) if adj_raw is not None else close_f
            vol = int(raw_vol or 0)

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
                    ohlc_clamped=clamped,
                    validation_flags="|".join(flags),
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
        row_ticker = str(row.get("ticker") or "").strip()
        if row_ticker and row_ticker != asset.code:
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
        raw_h = row.get("high")
        raw_l = row.get("low")
        raw_v = row.get("volume")
        flags_k: list[str] = []
        clamped_k = False
        if raw_h is not None and float(raw_h) < max(open_f, close_f) - 1e-9:
            clamped_k = True
            flags_k.append(f"HIGH_LT_BODY({raw_h})")
        if raw_l is not None and float(raw_l) > min(open_f, close_f) + 1e-9:
            clamped_k = True
            flags_k.append(f"LOW_GT_BODY({raw_l})")
        if raw_v is not None and int(raw_v) < 0:
            flags_k.append(f"NEG_VOLUME({raw_v})")
        high_f = max(float(raw_h or close_f), open_f, close_f)
        low_f = min(float(raw_l or close_f), open_f, close_f)
        vol = int(raw_v or 0)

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
                ohlc_clamped=clamped_k,
                validation_flags="|".join(flags_k),
                data_origin=data_origin,
            )
        )
    return bars


class ApifyMarketCollector:
    """Fetches historical OHLCV bars and KRX portal cross-checks exclusively via Apify actors."""

    def __init__(self, runner: ApifyRunner, sources: SourcesConfig) -> None:
        self.runner = runner
        self.sources = sources

    def fetch_historical_bars_batch(
        self, assets: list[AssetSpec], range_str: str = "5y", dry_run: bool = False
    ) -> dict[str, list[PriceBar]]:
        """Batch-fetch OHLCV history for all assets in one Apify actor call (~$0.004 total)."""
        if not assets:
            return {}
        spec = self.sources.market_sources[assets[0].exchange]
        actor_slug = spec.get("actor_slug") or "newpo/historical-stock-prices"
        actor_id = spec.get("actor_id") or "YWZJS3JOlxhGhb9io"
        run_input = {
            "symbols": [a.apify_symbol for a in assets],
            "range": range_str,
            "interval": "1d",
        }
        _, items, _ = self.runner.run_actor(
            stream="market",
            actor_slug=actor_slug,
            actor_id=actor_id,
            run_input=run_input,
            dry_run=dry_run,
            projected_usd=0.05,
        )
        return {
            a.ticker: normalize_historical_actor_rows(items, a, source_name="apify_historical_prices")
            for a in assets
        }

    def fetch_krx_ohlcv_window(
        self, assets: list[AssetSpec], days: int = 10, dry_run: bool = False
    ) -> dict[str, list[PriceBar]]:
        """Fetch recent KRX daily bars via `huggable_quote/krx-stock-scraper` as cross-check."""
        if not assets:
            return {}
        spec = self.sources.market_sources["KRX"]
        actor_slug = spec["cross_check_actor_slug"]
        actor_id = spec.get("cross_check_actor_id")
        end_day = now_utc().date()
        start_day = end_day - timedelta(days=days + 7)
        run_input = {
            "mode": "stock_detail",
            "tickers": [a.code for a in assets],
            "market": "ALL",
            "fromDate": start_day.isoformat(),
            "toDate": end_day.isoformat(),
            "frequency": "daily",
        }
        _, items, _ = self.runner.run_actor(
            stream="market",
            actor_slug=actor_slug,
            actor_id=actor_id,
            run_input=run_input,
            dry_run=dry_run,
            projected_usd=0.45,
        )
        return {
            a.ticker: normalize_krx_actor_rows(items, a, source_name="apify_krx_stock")
            for a in assets
        }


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
