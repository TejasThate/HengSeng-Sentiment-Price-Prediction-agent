"""Offline multilingual financial lexicon (test/fallback only) & Exa relevance scorer (R-12)."""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime
from typing import Any, Iterable, Literal

from hsp.sentiment.models import SentimentResult
from hsp.universe.registry import AssetSpec


def compute_text_hash(text: str) -> str:
    """Compute canonical normalized SHA-256 prefix for reproducible text provenance."""
    norm = re.sub(r"\s+", " ", (text or "").strip())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]


def compute_prob_entropy(p_bull: float, p_neut: float, p_bear: float) -> float:
    """Shannon entropy (nats, max=ln(3)≈1.0986) for calibrated 3-class sentiment probabilities."""
    vals = [max(1e-12, float(p)) for p in (p_bull, p_neut, p_bear)]
    total = sum(vals)
    probs = [v / total for v in vals]
    return round(float(-sum(p * math.log(p) for p in probs)), 4)

_NEGATED_LONG_RE = re.compile(
    r"(?:\b(?:not|never|don't|dont|avoid|stop|no)\s+(?:buying|buy|going\s+long|long|adding|holding)\b|"
    r"(?:不會|唔會|沒有|不要|別)\s*(?:買入|加倉|買進|做多|入貨|揸貨)|"
    r"(?:안\s*삼|안\s*사|사지\s*마|매수\s*(?:안|금지|보류)|홀딩\s*안))",
    flags=re.IGNORECASE,
)
_NEGATED_SHORT_RE = re.compile(
    r"(?:\b(?:not|never|don't|dont|avoid|no)\s+(?:shorting|short|selling|sell)\b|"
    r"(?:不會|唔會|沒有|不要|別)\s*(?:沽空|做空|賣出|清倉)|"
    r"(?:매도\s*(?:안|금지)|공매도\s*(?:안|금지)))",
    flags=re.IGNORECASE,
)
_POS_LONG_RE = re.compile(
    r"(?:\b(?:i'm\s+long|i\s+am\s+long|going\s+long|staying\s+long|long\s+position|bought|buying|added\s+shares|accumulating|holding\s+shares|bought\s+calls?)\b|"
    r"(?:매수|추매|물타기|매집|분할매수|보유\s*중|홀딩|롱\s*포지션|콜\s*매수)|"
    r"(?:買入|買進|加倉|建倉|掃貨|揸貨|揸緊|入貨|做多|重倉|持有|买入|建仓))",
    flags=re.IGNORECASE,
)
_POS_SHORT_RE = re.compile(
    r"(?:\b(?:i'm\s+short|i\s+am\s+short|going\s+short|short\s+position|shorting|short\s+sell|sold\s+all|selling|trimmed|bought\s+puts?)\b|"
    r"(?:공매도|인버스|숏\s*포지션|전량\s*매도|매도\s*중|손절|익절\s*완료|풋\s*매수)|"
    r"(?:沽空|做空|空倉|賣出|清倉|止蝕|斬倉|減倉|卖出|减仓|清仓))",
    flags=re.IGNORECASE,
)


def extract_post_position(text: str) -> Literal["long", "short", "mixed", "none"]:
    """Extract explicit position-taking stance (`long`/`short`/`mixed`/`none`) from post text."""
    if not text or not text.strip():
        return "none"
    cleaned = _NEGATED_LONG_RE.sub(" ", text)
    cleaned = _NEGATED_SHORT_RE.sub(" ", cleaned)
    has_long = bool(_POS_LONG_RE.search(cleaned))
    has_short = bool(_POS_SHORT_RE.search(cleaned))
    if has_long and has_short:
        return "mixed"
    if has_long:
        return "long"
    if has_short:
        return "short"
    return "none"


def summarize_ticker_positions(texts: Iterable[str]) -> dict[str, Any]:
    """Aggregate post-mined explicit position cues per ticker (`long`/`short`/`mixed`/`none`)."""
    n_posts = 0
    n_long = 0
    n_short = 0
    n_mixed = 0
    for txt in texts:
        n_posts += 1
        pos = extract_post_position(txt)
        if pos == "long":
            n_long += 1
        elif pos == "short":
            n_short += 1
        elif pos == "mixed":
            n_mixed += 1

    if n_long > 0 and n_short == 0 and n_mixed == 0:
        dominant: Literal["long", "short", "mixed", "none"] = "long"
    elif n_short > 0 and n_long == 0 and n_mixed == 0:
        dominant = "short"
    elif n_long > n_short and n_long >= 2:
        dominant = "long"
    elif n_short > n_long and n_short >= 2:
        dominant = "short"
    elif n_long > 0 or n_short > 0 or n_mixed > 0:
        dominant = "mixed"
    else:
        dominant = "none"

    return {
        "position": dominant,
        "n_posts": n_posts,
        "n_long": n_long,
        "n_short": n_short,
        "n_mixed": n_mixed,
        "n_position_posts": n_long + n_short + n_mixed,
    }


def stance_to_position(stance: str) -> Literal["long", "short", "none"]:
    """Map model PositionSignal (`LONG_BIAS`/`SHORT_BIAS`/`FLAT`) to normalized `long`/`short`/`none`."""
    up = str(stance or "").strip().upper()
    if up in ("LONG_BIAS", "LONG"):
        return "long"
    if up in ("SHORT_BIAS", "SHORT"):
        return "short"
    return "none"

_POS_TERMS = re.compile(
    r"(상승|급등|폭등|떡상|반등|돌파|호재|매수|흑자|어닝서프라이즈|목표가\s*상향|저평가|수주|신고가|"
    r"골든크로스|상한가|자사주\s*소각|소각|줍줍|순매수|저점\s*매수|우상향|불장|슈팅|가즈아|매집|바닥|"
    r"升|大升|暴升|爆升|反彈|突破|利好|買入|加倉|掃貨|睇好|看好|大賺|盈利|目標價上調|強勢|回暖|"
    r"bullish|bull|rally|surge|soar|beat|upgrade|outperform|upside|strong|growth|record\s+high)",
    flags=re.IGNORECASE,
)

_NEG_TERMS = re.compile(
    r"(하락|급락|폭락|떡락|하한가|악재|매도|적자|어닝쇼크|목표가\s*하향|고평가|손절|개미털기|공매도|위기|"
    r"데드크로스|하락장|나락|작살|골로|유상증자|증발|싸늘|안티|거품|개미지옥|투매|상폐|박살|물량\s*떠넘|"
    r"跌|大跌|暴跌|仆街|散水|沽空|淡|睇淡|看淡|利空|止蝕|斬倉|苦主|蟹貨|虧損|下調|疲弱|插水|"
    r"bearish|bear|drop|plunge|crash|miss|downgrade|underperform|downside|weak|loss|risk|lawsuit)",
    flags=re.IGNORECASE,
)

_RUMOR_RE = re.compile(r"(찌라시|카더라|소문|傳聞|传闻|rumor|reportedly|allegedly|unconfirmed)", re.I)
_PROMO_RE = re.compile(r"(리딩방|무료상담|선착순|카톡문의|进群|加群|稳赚|free signal|join vip)", re.I)
_SARCASM_RE = re.compile(
    r"(ㅋㅋㅋ|ㅎㅎㅎ|웃긴말|누가\s*믿|참\s*잘도|笑死|好撚|含撚|開香檳|聰明絕頂|/s\b|yeah right)",
    re.I,
)

_FINANCE_RELEVANCE_RE = re.compile(
    r"(stock|share|shares|market|earnings|revenue|guidance|price|trading|hkex|krx|kospi|hang seng|equity|analyst|"
    r"股|港股|市值|業績|財報|營收|股價|股价|市值|"
    r"주가|주식|실적|매출|영업이익|코스피|증권|목표가)",
    flags=re.IGNORECASE,
)


def score_news_relevance(title: str, text: str, asset: AssetSpec) -> float:
    """Compute [0, 1] relevance score for Exa news or social items against target AssetSpec (R-12)."""
    raw_combined = f"{title or ''} {text or ''}".strip()
    combined = re.sub(r"https?://\S+", " ", raw_combined).strip()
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
    cleaned_neg = _NEGATED_LONG_RE.sub(" ", combined)
    cleaned_neg = _NEGATED_SHORT_RE.sub(" ", cleaned_neg)
    pos_hits = len(_POS_TERMS.findall(cleaned_neg))
    neg_hits = len(_NEG_TERMS.findall(cleaned_neg))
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
    sarcasm = bool(_SARCASM_RE.search(combined))

    # Derive calibrated 3-class probabilities from lexicon hit counts cleanly
    e_bull = math.exp(1.2 * pos_hits)
    e_bear = math.exp(1.2 * neg_hits)
    e_neut = math.exp(1.0 if total_hits == 0 else 0.35)
    z = e_bull + e_bear + e_neut
    p_bull, p_neut, p_bear = e_bull / z, e_neut / z, e_bear / z
    ent = compute_prob_entropy(p_bull, p_neut, p_bear)

    is_abstained = False
    abstain_reason: str | None = None
    if asset is not None and rel < 0.45:
        is_abstained = True
        abstain_reason = "LOW_ENTITY_RELEVANCE"
    elif sarcasm:
        is_abstained = True
        abstain_reason = "SARCASM_SUSPECTED"
    elif stance != "neutral" and conf < 0.40:
        is_abstained = True
        abstain_reason = "LOW_CONFIDENCE"

    return SentimentResult(
        post_id=post_id,
        ticker=ticker,
        backend="lexicon",
        model_version="lexicon-v2",
        prompt_version="lexicon-v2",
        stance=stance,
        score=round(score, 4),
        confidence=round(conf, 3),
        prob_bullish=round(p_bull, 4),
        prob_neutral=round(p_neut, 4),
        prob_bearish=round(p_bear, 4),
        entropy=ent,
        calibrated_confidence=round(max(p_bull, p_neut, p_bear), 4),
        is_abstained=is_abstained,
        abstain_reason=abstain_reason,
        text_hash=compute_text_hash(combined),
        relevance=rel,
        is_opinion=not is_promo,
        is_rumor=bool(_RUMOR_RE.search(combined)),
        is_promo=is_promo,
        sarcasm_suspected=sarcasm,
        text_en="",
        created_at_utc=created_at_utc,
    )
