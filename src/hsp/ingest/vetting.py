"""Telegram channel discovery and 100-point quantitative vetting rubric."""

from __future__ import annotations

import csv
import re
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel

from hsp.core.time_utils import now_utc, to_utc
from hsp.ingest.social import ApifyRunner
from hsp.universe.registry import UniverseRegistry

_OPINION_PATTERNS = re.compile(
    r"(매수|매도|상승|하락|목표가|전망|리포트|저평가|고평가|실적|반등|급등|돌파|지지|저항|"
    r"買|賣|升|跌|看好|睇好|睇淡|目標價|業績|估值|反彈|突破|支撐|阻力|"
    r"bull|bear|buy|sell|target|upside|downside|valuation|earnings)",
    flags=re.IGNORECASE,
)


class ChannelEvalResult(BaseModel):
    exchange: Literal["HKEX", "KRX"]
    handle: str
    name: str
    category: str
    accessible: bool
    sample_posts: int
    recent_10d_posts: int
    ticker_matches: int
    distinct_tickers: int
    matched_tickers: list[str]
    opinion_posts: int
    forward_ratio: float
    timestamps_ok: bool
    views_ok: bool
    subscribers: int | None = None
    score_ticker_relevance: float
    score_investor_discussion: float
    score_posting_frequency: float
    score_original_content: float
    score_sentiment_potential: float
    score_accessibility: float
    total_score_100: float
    verdict: Literal["VETTED", "INCOMPATIBLE", "LOW_SIGNAL"]


def score_channel_sample(
    *,
    handle: str,
    name: str,
    exchange: Literal["HKEX", "KRX"],
    category: str,
    rows: list[dict[str, Any]],
    registry: UniverseRegistry,
) -> ChannelEvalResult:
    """Compute the 100-point vetting score from a sample of scraped Apify items."""
    # Separate channel profile rows from message rows if present
    msg_rows = [r for r in rows if not r.get("dry_run") and (r.get("text") or r.get("message"))]
    if not msg_rows:
        return ChannelEvalResult(
            exchange=exchange,
            handle=handle,
            name=name,
            category=category,
            accessible=False,
            sample_posts=0,
            recent_10d_posts=0,
            ticker_matches=0,
            distinct_tickers=0,
            matched_tickers=[],
            opinion_posts=0,
            forward_ratio=0.0,
            timestamps_ok=False,
            views_ok=False,
            subscribers=None,
            score_ticker_relevance=0.0,
            score_investor_discussion=0.0,
            score_posting_frequency=0.0,
            score_original_content=0.0,
            score_sentiment_potential=0.0,
            score_accessibility=0.0,
            total_score_100=0.0,
            verdict="INCOMPATIBLE",
        )

    cutoff = now_utc() - timedelta(days=10)
    recent_10d = 0
    matched_tickers: set[str] = set()
    ticker_hits = 0
    opinion_hits = 0
    forwards = 0
    ts_ok_cnt = 0
    views_ok_cnt = 0
    rich_len_cnt = 0
    subs: int | None = None

    for row in msg_rows:
        text = str(row.get("text") or row.get("message") or "").strip()
        if len(text) >= 40:
            rich_len_cnt += 1
        if row.get("subscribers") or row.get("channelSubscribers"):
            try:
                subs = int(row.get("subscribers") or row.get("channelSubscribers"))
            except (TypeError, ValueError):
                pass

        ts_raw = row.get("date") or row.get("timestamp") or row.get("createdAt")
        if ts_raw:
            try:
                dt = to_utc(str(ts_raw), assume_tz="UTC")
                ts_ok_cnt += 1
                if dt >= cutoff:
                    recent_10d += 1
            except Exception:
                pass

        if row.get("views") is not None:
            views_ok_cnt += 1
        if row.get("forwardedFrom") or row.get("isForward"):
            forwards += 1

        hit = registry.resolve_alias(text, exchange)
        if hit is not None:
            ticker_hits += 1
            matched_tickers.add(hit[0])
        if _OPINION_PATTERNS.search(text):
            opinion_hits += 1

    n = len(msg_rows)
    forward_ratio = forwards / n
    match_ratio = ticker_hits / n
    opinion_ratio = opinion_hits / n

    # 1. HKEX/KRX ticker relevance (25 pts): blend of hit density and distinct universe coverage
    s_ticker = min(25.0, 15.0 * min(1.0, match_ratio * 2.5) + 10.0 * (len(matched_tickers) / 5.0))

    # 2. Actual investor discussion / thesis depth (25 pts)
    cat_bonus = {"investor_discussion": 10.0, "investment_research": 8.0, "market_analysis": 7.0}.get(category, 3.0)
    s_discuss = min(25.0, cat_bonus + 15.0 * min(1.0, opinion_ratio * 1.6))

    # 3. Posting frequency over last 10 days (15 pts)
    s_freq = min(15.0, (recent_10d / max(1, min(n, 15))) * 15.0)

    # 4. Unique/original content (15 pts): penalize channels with >30% forwards
    s_orig = max(0.0, 15.0 * (1.0 - forward_ratio))

    # 5. Sentiment extraction potential (10 pts): rich text + views availability
    rich_ratio = rich_len_cnt / n
    views_ratio = views_ok_cnt / n
    s_sent = min(10.0, 6.0 * rich_ratio + 4.0 * views_ratio)

    # 6. Public accessibility & clean metadata (10 pts)
    ts_ratio = ts_ok_cnt / n
    s_access = 6.0 + 4.0 * ts_ratio

    total = round(s_ticker + s_discuss + s_freq + s_orig + s_sent + s_access, 1)
    verdict: Literal["VETTED", "INCOMPATIBLE", "LOW_SIGNAL"] = (
        "VETTED" if (total >= 50.0 and forward_ratio <= 0.30 and recent_10d >= 2) else "LOW_SIGNAL"
    )

    return ChannelEvalResult(
        exchange=exchange,
        handle=handle,
        name=name,
        category=category,
        accessible=True,
        sample_posts=n,
        recent_10d_posts=recent_10d,
        ticker_matches=ticker_hits,
        distinct_tickers=len(matched_tickers),
        matched_tickers=sorted(matched_tickers),
        opinion_posts=opinion_hits,
        forward_ratio=round(forward_ratio, 3),
        timestamps_ok=ts_ok_cnt > 0,
        views_ok=views_ok_cnt > 0,
        subscribers=subs,
        score_ticker_relevance=round(s_ticker, 1),
        score_investor_discussion=round(s_discuss, 1),
        score_posting_frequency=round(s_freq, 1),
        score_original_content=round(s_orig, 1),
        score_sentiment_potential=round(s_sent, 1),
        score_accessibility=round(s_access, 1),
        total_score_100=total,
        verdict=verdict,
    )


def discover_telegram_channels(
    runner: ApifyRunner,
    keywords: list[str],
    max_found: int = 15,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Discover public Telegram channel usernames via `alexmorain/telegram-channel-scraper`."""
    run_input = {
        "findChannels": keywords,
        "maxFoundChannels": max_found,
        "readFoundChannels": False,
        "resolveUsernames": True,
    }
    _, items, _ = runner.run_actor(
        stream="telegram",
        actor_slug="alexmorain/telegram-channel-scraper",
        actor_id="GEt2zRzZxbWqVpjhx",
        run_input=run_input,
        dry_run=dry_run,
        projected_usd=0.05,
    )
    return [i for i in items if not i.get("dry_run")]


def sample_telegram_channel(
    runner: ApifyRunner,
    handle: str,
    max_posts: int = 15,
    dry_run: bool = False,
) -> list[dict[str, Any]]:
    """Scrape a small sample from a single candidate Telegram channel via pomlabs actor."""
    run_input = {
        "channels": [handle],
        "maxPostsPerChannel": max_posts,
        "includeChannelInfo": True,
    }
    _, items, _ = runner.run_actor(
        stream="telegram",
        actor_slug="pomlabs/telegram-channel-scraper",
        actor_id="hcagb7uhGdnhn2kmd",
        run_input=run_input,
        dry_run=dry_run,
        projected_usd=0.04,
    )
    return items


def write_vetting_csv(results: list[ChannelEvalResult], out_path: Path) -> Path:
    """Persist channel evaluation scorecard as CSV for auditability."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(ChannelEvalResult.model_fields.keys())
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for r in results:
            row = r.model_dump()
            row["matched_tickers"] = "|".join(r.matched_tickers)
            writer.writerow(row)
    return out_path
