"""Historical OHLCV market data ingestion via yfinance + FinanceDataReader (R-13)."""

from __future__ import annotations

from datetime import date, timedelta

import FinanceDataReader as fdr
import pandas as pd
import yfinance as yf
from tenacity import retry, stop_after_attempt, wait_exponential

from hsp.core.logging import get_logger
from hsp.core.time_utils import get_calendar, get_session_close_utc, now_utc
from hsp.storage.models import DataOrigin, PriceBar
from hsp.universe.registry import AssetSpec

log = get_logger("hsp.ingest.market")


def _normalize_yf_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    if raw_df.empty:
        return raw_df
    df = raw_df.copy()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = [col[0] for col in df.columns]
    return df


class YahooProvider:
    """Fetches daily OHLCV bars from Yahoo Finance aligned to exchange sessions."""

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def fetch_daily(self, asset: AssetSpec, years: int = 3) -> list[PriceBar]:
        end_day = now_utc().date() + timedelta(days=1)
        start_day = end_day - timedelta(days=365 * years + 15)
        raw_df = yf.download(
            asset.yahoo_symbol,
            start=start_day.isoformat(),
            end=end_day.isoformat(),
            interval="1d",
            auto_adjust=False,
            progress=False,
            threads=False,
        )
        df = _normalize_yf_df(raw_df)
        if df.empty:
            log.warning("yahoo_empty_bars", ticker=asset.ticker, symbol=asset.yahoo_symbol)
            return []

        cal = get_calendar(asset.calendar_code)
        fetched_at = now_utc()
        bars: list[PriceBar] = []

        for idx, row in df.iterrows():
            sess_date = pd.Timestamp(idx).date()
            if not cal.is_session(pd.Timestamp(sess_date)):
                continue
            open_p = float(row["Open"])
            high_p = float(row["High"])
            low_p = float(row["Low"])
            close_p = float(row["Close"])
            adj_p = float(row["Adj Close"]) if "Adj Close" in df.columns and pd.notna(row["Adj Close"]) else close_p
            vol = int(row["Volume"]) if pd.notna(row["Volume"]) else 0
            if pd.isna(open_p) or pd.isna(close_p) or close_p <= 0 or open_p <= 0:
                continue

            # Guard tiny upstream floating-point discrepancies in Yahoo high/low
            high_p = max(high_p, open_p, close_p)
            low_p = min(low_p, open_p, close_p)
            ts_utc = get_session_close_utc(sess_date, asset.calendar_code)

            bars.append(
                PriceBar(
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    asset_name=asset.asset_name,
                    bar_interval="1d",
                    ts_utc=ts_utc,
                    session_date=sess_date,
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    close=close_p,
                    adj_close=adj_p,
                    volume=max(vol, 0),
                    currency=asset.currency,
                    source="yahoo",
                    fetched_at_utc=fetched_at,
                    data_origin=DataOrigin.HISTORICAL,
                )
            )
        return bars


class FdrProvider:
    """Fetches KRX daily OHLCV bars via FinanceDataReader as cross-check."""

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=8), reraise=True)
    def fetch_daily(self, asset: AssetSpec, years: int = 3) -> list[PriceBar]:
        if not asset.fdr_symbol:
            return []
        end_day = now_utc().date()
        start_day = end_day - timedelta(days=365 * years + 15)
        df = fdr.DataReader(asset.fdr_symbol, start_day.isoformat(), end_day.isoformat())
        if df.empty:
            log.warning("fdr_empty_bars", ticker=asset.ticker, symbol=asset.fdr_symbol)
            return []

        cal = get_calendar(asset.calendar_code)
        fetched_at = now_utc()
        bars: list[PriceBar] = []
        for idx, row in df.iterrows():
            sess_date = pd.Timestamp(idx).date()
            if not cal.is_session(pd.Timestamp(sess_date)):
                continue
            open_p = float(row["Open"])
            high_p = float(row["High"])
            low_p = float(row["Low"])
            close_p = float(row["Close"])
            vol = int(row["Volume"]) if "Volume" in df.columns and pd.notna(row["Volume"]) else 0
            if pd.isna(open_p) or pd.isna(close_p) or close_p <= 0 or open_p <= 0:
                continue

            high_p = max(high_p, open_p, close_p)
            low_p = min(low_p, open_p, close_p)
            ts_utc = get_session_close_utc(sess_date, asset.calendar_code)
            bars.append(
                PriceBar(
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    asset_name=asset.asset_name,
                    bar_interval="1d",
                    ts_utc=ts_utc,
                    session_date=sess_date,
                    open=open_p,
                    high=high_p,
                    low=low_p,
                    close=close_p,
                    adj_close=close_p,
                    volume=max(vol, 0),
                    currency=asset.currency,
                    source="fdr",
                    fetched_at_utc=fetched_at,
                    data_origin=DataOrigin.HISTORICAL,
                )
            )
        return bars


def reconcile_krx_bars(
    yahoo_bars: list[PriceBar],
    fdr_bars: list[PriceBar],
    max_diff_pct: float = 0.5,
    min_match_rate: float = 0.98,
) -> dict:
    """Compare overlapping Yahoo vs. FDR KRX closes (Section 4.3 rule)."""
    yf_map = {b.session_date: b.close for b in yahoo_bars}
    fdr_map = {b.session_date: b.close for b in fdr_bars}
    common_dates = sorted(set(yf_map) & set(fdr_map))
    if not common_dates:
        return {"overlap_sessions": 0, "match_rate": 0.0, "passed": False, "outliers": []}

    matches = 0
    outliers: list[dict] = []
    for d in common_dates:
        y_c, f_c = yf_map[d], fdr_map[d]
        pct_diff = abs(y_c - f_c) / max(f_c, 1e-9) * 100.0
        if pct_diff <= max_diff_pct:
            matches += 1
        else:
            outliers.append({"date": d.isoformat(), "yahoo": y_c, "fdr": f_c, "diff_pct": round(pct_diff, 4)})

    match_rate = matches / len(common_dates)
    return {
        "overlap_sessions": len(common_dates),
        "match_rate": round(match_rate, 4),
        "passed": match_rate >= min_match_rate,
        "outliers": outliers[:5],
    }


def check_hk_sanity(bars: list[PriceBar], calendar_code: str = "XHKG") -> dict:
    """Sanity checks for single-source HKEX market bars (calendar gaps, zero-volume days)."""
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
