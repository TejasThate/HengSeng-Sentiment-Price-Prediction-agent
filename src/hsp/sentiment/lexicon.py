"""Offline multilingual financial lexicon (test/fallback only) & Exa relevance scorer (R-12)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Literal

from hsp.sentiment.models import SentimentResult
from hsp.universe.registry import AssetSpec

_POS_TERMS = re.compile(
    r"(상승|급등|폭등|떡상|반등|돌파|호재|매수|흑자|어닝서프라이즈|목표가\s*상향|저평가|수주|신고가|"
    r"升|大升|暴升|爆升|反彈|突破|利好|買入|加倉|掃貨|睇好|看好|大賺|盈利|目標價上調|強勢|回暖|"
    r"bullish|bull|rally|surge|soar|beat|upgrade|outperform|upside|strong|growth|record\s+high)",
    flags=re.IGNORECASE,
)

_NEG_TERMS = re.compile(
    r"(하락|급락|폭락|떡락|하한가|악재|매도|적자|어닝쇼크|목표가\s*하향|고평가|손절|개미털기|공매도|위기|"
    r"跌|大跌|暴跌|仆街|散水|沽空|淡|睇淡|看淡|利空|止蝕|斬倉|苦主|蟹貨|虧損|下調|疲弱|插水|"
    r"bearish|bear|drop|plunge|crash|miss|downgrade|underperform|downside|weak|loss|risk|lawsuit)",
    flags=re.IGNORECASE,
)

_RUMOR_RE = re.compile(r"(찌라시|카더라|소문|傳聞|传闻|rumor|reportedly|allegedly|unconfirmed)", re.I)
_PROMO_RE = re.compile(r"(리딩방|무료상담|선착순|카톡문의|进群|加群|稳赚|free signal|join vip)", re.I)
_SARCASM_RE = re.compile(r"(ㅋㅋㅋ|ㅎㅎㅎ|笑死|好撚|含撚|開香檳|聰明絕頂|/s\b|yeah right)", re.I)

_FINANCE_RELEVANCE_RE = re.compile(
    r"(stock|share|shares|market|earnings|revenue|guidance|price|trading|hkex|krx|kospi|hang seng|equity|analyst|"
    r"股|港股|市值|業績|財報|營收|股價|股价|市值|"
    r"주가|주식|실적|매출|영업이익|코스피|증권|목표가)",
    flags=re.IGNORECASE,
)


def score_news_relevance(title: str, text: str, asset: AssetSpec) -> float:
    """Compute [0, 1] relevance score for Exa news or social items against target AssetSpec (R-12)."""
    combined = f"{title or ''} {text or ''}".strip()
    if not combined:
        return 0.0
    score = 0.0
    low = combined.lower()
    terms = (
        asset.aliases.ticker_code
        + asset.aliases.cashtag
        + asset.aliases.name
        + asset.aliases.nickname
        + [asset.asset_name, asset.code]
    )
    direct_hits = sum(1 for t in set(terms) if t and t.lower() in low)
    if direct_hits >= 2:
        score += 0.65
    elif direct_hits == 1:
        score += 0.45
    elif asset.aliases.ambiguous_terms and any(t.lower() in low for t in asset.aliases.ambiguous_terms):
        score += 0.25

    if _FINANCE_RELEVANCE_RE.search(combined):
        score += 0.35
    return round(min(1.0, score), 3)


def classify_lexicon(
    post_id: str,
    ticker: str,
    text: str,
    created_at_utc: datetime,
    asset: AssetSpec | None = None,
    title: str = "",
) -> SentimentResult:
    """Deterministic multilingual lexicon fallback strictly for offline tests & cross-check baselines."""
    combined = f"{title} {text}".strip()
    pos_hits = len(_POS_TERMS.findall(combined))
    neg_hits = len(_NEG_TERMS.findall(combined))
    raw_diff = pos_hits - neg_hits
    total_hits = pos_hits + neg_hits

    score = max(-1.0, min(1.0, raw_diff / max(2.0, float(total_hits) + 1.0))) if total_hits > 0 else 0.0
    if score >= 0.15:
        stance: Literal["bullish", "neutral", "bearish"] = "bullish"
    elif score <= -0.15:
        stance = "bearish"
    else:
        stance = "neutral"

    conf = min(0.85, 0.35 + 0.15 * min(3, total_hits)) if total_hits > 0 else 0.25
    rel = score_news_relevance(title, text, asset) if asset is not None else 0.75
    is_promo = bool(_PROMO_RE.search(combined))

    return SentimentResult(
        post_id=post_id,
        ticker=ticker,
        backend="lexicon",
        model_version="lexicon-v1",
        prompt_version="lexicon-v1",
        stance=stance,
        score=round(score, 4),
        confidence=round(conf, 3),
        relevance=rel,
        is_opinion=not is_promo,
        is_rumor=bool(_RUMOR_RE.search(combined)),
        is_promo=is_promo,
        sarcasm_suspected=bool(_SARCASM_RE.search(combined)),
        text_en="",
        created_at_utc=created_at_utc,
    )
