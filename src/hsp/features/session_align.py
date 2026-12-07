"""Leakage-safe exchange session alignment for HKEX (XHKG) and KRX (XKRX) (R-11, N-01)."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel

from hsp.core.errors import LeakageError
from hsp.core.time_utils import align_to_session_bucket
from hsp.ingest.vetting import classify_telegram_message, load_channel_roles
from hsp.storage.duckdb_store import DuckDBStore
from hsp.universe.registry import UniverseRegistry


class SessionBucketRow(BaseModel):
    exchange: Literal["HKEX", "KRX"]
    ticker: str
    session_date: date
    asof_utc: datetime
    n_social_valid: int
    n_lihkg: int
    n_naver: int
    n_telegram: int
    n_telegram_discussion: int
    n_telegram_research_news: int
    n_telegram_news: int
    n_news_total: int
    n_news_high_conf: int
    has_retail_social: bool
    has_institutional_telegram: bool
    has_news: bool
    retail_sentiment_missing: bool
    retail_sentiment_score: float | None = None
    news_sentiment_score: float | None = None
    coverage_ok: bool


def build_asof_session_buckets(
    store: DuckDBStore,
    registry: UniverseRegistry,
    cutoff_utc: datetime | None = None,
    channels_config_path: Path | None = None,
) -> list[SessionBucketRow]:
    """Align valid social posts and news items into (close[t-1], close[t]] session buckets.

    Guarantees truncation invariance: when cutoff_utc is given, all records with
    available_at_utc > cutoff_utc are excluded BEFORE bucketing or counting.
    HKEX Telegram research/news channels are never counted as retail investor sentiment,
    and missing buckets leave sentiment scores as None (never imputed with 0.0 neutral).
    """
    active_roles = load_channel_roles(channels_config_path, vetted_only=True) if channels_config_path else {}

    cur = store.conn.cursor()
    try:
        social_df = cur.execute(
            """
            SELECT post_id, source, exchange, native_id, matched_ticker, text_clean, is_forward,
                   created_at_utc, available_at_utc, is_spam, is_cluster_rep
            FROM social_posts
            """
        ).df()
        news_df = cur.execute(
            """
            SELECT news_id, matched_ticker, date_confidence, retrieved_at_utc, available_at_utc
            FROM news_items
            """
        ).df()
    finally:
        cur.close()

    if cutoff_utc is not None and cutoff_utc.tzinfo is None:
        raise LeakageError("cutoff_utc must be timezone-aware UTC.")

    # Filter strictly by available_at_utc <= cutoff_utc for truncation invariance
    buckets: dict[tuple[str, str, date], dict] = {}

    def _ensure_bucket(ex: str, ticker: str, sess_date: date, close_utc: datetime) -> dict:
        key = (ex, ticker, sess_date)
        if key not in buckets:
            buckets[key] = {
                "exchange": ex,
                "ticker": ticker,
                "session_date": sess_date,
                "asof_utc": close_utc,
                "n_social_valid": 0,
                "n_lihkg": 0,
                "n_naver": 0,
                "n_telegram": 0,
                "n_telegram_discussion": 0,
                "n_telegram_research_news": 0,
                "n_telegram_news": 0,
                "n_news_total": 0,
                "n_news_high_conf": 0,
            }
        return buckets[key]

    if not social_df.empty:
        valid_s = social_df[(~social_df["is_spam"]) & (social_df["is_cluster_rep"])]
        for _, row in valid_s.iterrows():
            avail = pd.Timestamp(row["available_at_utc"]).to_pydatetime()
            if avail.tzinfo is None:
                avail = avail.replace(tzinfo=UTC)
            if cutoff_utc is not None and avail > cutoff_utc:
                continue

            ticker = str(row["matched_ticker"])
            try:
                asset = registry.get_asset(ticker)
            except Exception:
                continue

            src = str(row["source"])
            ch_handle = str(row.get("native_id") or "").split(":", 1)[0].strip().lower()
            ch_role: str | None = None
            if src == "telegram" and active_roles:
                if ch_handle not in active_roles:
                    # Skip deprioritized/rejected channels (e.g. corevalue, yeouido_lab, jin10news)
                    continue
                ch_role = active_roles[ch_handle]

            sess_date, close_utc = align_to_session_bucket(avail, asset.calendar_code)
            if avail > close_utc:
                raise LeakageError(f"Leakage violation: {row['post_id']} available_at_utc > asof_utc")

            b = _ensure_bucket(asset.exchange, ticker, sess_date, close_utc)
            b["n_social_valid"] += 1
            if src == "lihkg":
                b["n_lihkg"] += 1
            elif src == "naver":
                b["n_naver"] += 1
            elif src == "telegram":
                b["n_telegram"] += 1
                cat = classify_telegram_message(
                    str(row.get("text_clean") or ""),
                    bool(row.get("is_forward")),
                    channel_role=ch_role,
                )
                if cat == "investor_discussion":
                    b["n_telegram_discussion"] += 1
                elif cat == "research_news":
                    b["n_telegram_research_news"] += 1
                elif cat == "financial_news":
                    b["n_telegram_news"] += 1

    if not news_df.empty:
        for _, row in news_df.iterrows():
            avail = pd.Timestamp(row["available_at_utc"]).to_pydatetime()
            if avail.tzinfo is None:
                avail = avail.replace(tzinfo=UTC)
            if cutoff_utc is not None and avail > cutoff_utc:
                continue

            ticker = str(row["matched_ticker"])
            try:
                asset = registry.get_asset(ticker)
            except Exception:
                continue

            sess_date, close_utc = align_to_session_bucket(avail, asset.calendar_code)
            if avail > close_utc:
                raise LeakageError(f"News leakage violation: {row['news_id']} available_at_utc > asof_utc")

            b = _ensure_bucket(asset.exchange, ticker, sess_date, close_utc)
            b["n_news_total"] += 1
            if str(row.get("date_confidence")) == "high":
                b["n_news_high_conf"] += 1

    result: list[SessionBucketRow] = []
    for key in sorted(buckets.keys()):
        d = buckets[key]
        has_retail = (d["n_lihkg"] + d["n_naver"] + d["n_telegram_discussion"]) > 0
        has_inst_tg = (d["n_telegram_research_news"] + d["n_telegram_news"]) > 0
        has_news = d["n_news_total"] > 0
        d["has_retail_social"] = has_retail
        d["has_institutional_telegram"] = has_inst_tg
        d["has_news"] = has_news
        d["retail_sentiment_missing"] = not has_retail
        d["retail_sentiment_score"] = None
        d["news_sentiment_score"] = None
        d["coverage_ok"] = has_retail or has_inst_tg or has_news
        result.append(SessionBucketRow(**d))
    return result
