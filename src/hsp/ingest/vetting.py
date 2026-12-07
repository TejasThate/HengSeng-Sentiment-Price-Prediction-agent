"""Telegram channel discovery, message categorization, and 30/25/15/15/10/5 vetting rubric."""

from __future__ import annotations

import csv
import re
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from hsp.core.time_utils import now_utc, to_utc
from hsp.ingest.social import ApifyRunner
from hsp.universe.registry import UniverseRegistry
from validation.data_quality import compute_spam_score

_OPINION_PATTERNS = re.compile(
    r"(매수|매도|상승|하락|목표가|전망|리포트|저평가|고평가|실적|반등|급등|돌파|지지|저항|"
    r"買|賣|升|跌|看好|睇好|睇淡|目標價|業績|估值|反彈|突破|支撐|阻力|"
    r"bull|bear|buy|sell|target|upside|downside|valuation|earnings)",
    flags=re.IGNORECASE,
)

_NEWS_PATTERNS = re.compile(
    r"(속보|뉴스|공시|발표|보도|언론|브리핑|특징주|장마감|시황|"
    r"快訊|快讯|新聞|新闻|公告|報道|报道|電報|电报|早知道|聯儲局|美联储|"
    r"breaking|reuters|bloomberg|reportedly|headline|announced|sec filing)",
    flags=re.IGNORECASE,
)


def load_channel_roles(
    config_path: Path, vetted_only: bool = False
) -> dict[str, str]:
    """Load lowercase handle -> signal_role mapping from config/telegram_channels.yaml."""
    if not config_path.exists():
        return {}
    with config_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    roles: dict[str, str] = {}
    for entries in (raw.get("channels") or {}).values():
        for entry in entries:
            if vetted_only and entry.get("vetted") is not True:
                continue
            role = str(entry.get("signal_role") or entry.get("category") or "mixed_analysis_news")
            for key in (entry.get("username"), entry.get("handle")):
                if key:
                    roles[str(key).strip().lower()] = role
    return roles


def classify_telegram_message(
    text: str,
    is_forward: bool = False,
    channel_role: str | None = None,
) -> Literal["investor_discussion", "research_news", "financial_news", "promotional_spam"]:
    """Categorize a Telegram message without mislabeling news/research as retail sentiment.

    Channels with `signal_role` in ('news', 'research_news') are strictly routed to
    financial/institutional research buckets rather than 'investor_discussion'.
    """
    if compute_spam_score(text, is_forward=is_forward) >= 0.5:
        return "promotional_spam"
    if channel_role == "news":
        return "financial_news"
    if channel_role == "research_news":
        return "research_news"
    if channel_role == "mixed_analysis_news":
        if _NEWS_PATTERNS.search(text) and not _OPINION_PATTERNS.search(text):
            return "financial_news"
        if _OPINION_PATTERNS.search(text) and len(text.strip()) >= 80:
            return "investor_discussion"
        return "financial_news"
    if _NEWS_PATTERNS.search(text) and not _OPINION_PATTERNS.search(text):
        return "financial_news"
    if _OPINION_PATTERNS.search(text) or len(text.strip()) >= 80:
        return "investor_discussion"
    return "financial_news"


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
    discussion_posts: int
    news_posts: int
    spam_posts: int
    news_to_discussion_ratio: float
    forward_ratio: float
    timestamps_ok: bool
    views_ok: bool
    subscribers: int | None = None
    score_ticker_relevance: float
    score_investor_discussion: float
    score_posting_frequency: float
    score_original_content: float
    score_engagement_quality: float
    score_historical_availability: float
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
    """Compute the 100-point vetting score (30/25/15/15/10/5 weights) + message categorization."""
    msg_rows = [
        r for r in rows
        if not r.get("dry_run") and r.get("type") not in ("channel", "error") and (r.get("text") or r.get("message"))
    ]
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
            discussion_posts=0,
            news_posts=0,
            spam_posts=0,
            news_to_discussion_ratio=0.0,
            forward_ratio=0.0,
            timestamps_ok=False,
            views_ok=False,
            subscribers=None,
            score_ticker_relevance=0.0,
            score_investor_discussion=0.0,
            score_posting_frequency=0.0,
            score_original_content=0.0,
            score_engagement_quality=0.0,
            score_historical_availability=0.0,
            total_score_100=0.0,
            verdict="INCOMPATIBLE",
        )

    cutoff = now_utc() - timedelta(days=10)
    recent_10d = 0
    matched_tickers: set[str] = set()
    ticker_hits = 0
    discussion_cnt = 0
    news_cnt = 0
    spam_cnt = 0
    forwards = 0
    ts_ok_cnt = 0
    views_ok_cnt = 0
    react_ok_cnt = 0
    subs: int | None = None

    for row in rows:
        if row.get("type") == "channel" and (row.get("subscribers") or row.get("subscriberCount")):
            try:
                subs = int(row.get("subscribers") or row.get("subscriberCount"))
            except (TypeError, ValueError):
                pass

    for row in msg_rows:
        text = str(row.get("text") or row.get("message") or "").strip()
        is_fwd = bool(row.get("forwardedFrom") or row.get("isForwarded") or row.get("isForward"))
        if is_fwd:
            forwards += 1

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
        if row.get("reactionsTotal") or row.get("reactionsCount") or row.get("likes"):
            react_ok_cnt += 1

        hits = registry.resolve_aliases(text, exchange)
        if hits:
            ticker_hits += 1
            for t, _ in hits:
                matched_tickers.add(t)

        msg_cat = classify_telegram_message(text, is_forward=is_fwd)
        if msg_cat == "investor_discussion":
            discussion_cnt += 1
        elif msg_cat == "promotional_spam":
            spam_cnt += 1
        else:
            news_cnt += 1

    n = len(msg_rows)
    forward_ratio = forwards / n
    match_ratio = ticker_hits / n
    discuss_ratio = discussion_cnt / n
    news_to_disc = round(news_cnt / max(1, discussion_cnt), 2)

    # 1. Ticker relevance (30%)
    s_ticker = min(30.0, 18.0 * min(1.0, match_ratio * 2.5) + 12.0 * (len(matched_tickers) / 5.0))
    # 2. Actual investor opinions / discussions (25%)
    cat_bonus = {
        "investor_discussion": 8.0,
        "discussion_research": 7.0,
        "investment_research": 7.0,
        "market_analysis": 6.0,
        "mixed_analysis_news": 6.0,
        "research_news": 5.0,
    }.get(category, 2.0)
    s_discuss = min(25.0, cat_bonus + 17.0 * min(1.0, discuss_ratio * 1.4))
    # 3. Posting frequency over last 10 days (15%)
    s_freq = min(15.0, (recent_10d / max(1, min(n, 15))) * 15.0)
    # 4. Unique / original non-spam content (15%)
    s_orig = max(0.0, 15.0 * (1.0 - min(1.0, forward_ratio + (spam_cnt / n))))
    # 5. Engagement quality (10%): views + reactions presence
    s_eng = min(10.0, 6.0 * (views_ok_cnt / n) + 4.0 * min(1.0, (react_ok_cnt / n) * 2.0))
    # 6. Historical availability & clean timestamps (5%)
    s_hist = min(5.0, 2.5 * (ts_ok_cnt / n) + 2.5 * (recent_10d / n))

    total = round(s_ticker + s_discuss + s_freq + s_orig + s_eng + s_hist, 1)
    verdict: Literal["VETTED", "INCOMPATIBLE", "LOW_SIGNAL"] = (
        "VETTED" if (total >= 50.0 and forward_ratio <= 0.30 and recent_10d >= 2 and (spam_cnt / n) <= 0.25) else "LOW_SIGNAL"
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
        discussion_posts=discussion_cnt,
        news_posts=news_cnt,
        spam_posts=spam_cnt,
        news_to_discussion_ratio=news_to_disc,
        forward_ratio=round(forward_ratio, 3),
        timestamps_ok=ts_ok_cnt > 0,
        views_ok=views_ok_cnt > 0,
        subscribers=subs,
        score_ticker_relevance=round(s_ticker, 1),
        score_investor_discussion=round(s_discuss, 1),
        score_posting_frequency=round(s_freq, 1),
        score_original_content=round(s_orig, 1),
        score_engagement_quality=round(s_eng, 1),
        score_historical_availability=round(s_hist, 1),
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
