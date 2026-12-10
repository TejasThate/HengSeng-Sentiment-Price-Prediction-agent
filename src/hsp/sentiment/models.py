"""Pydantic contracts for per-post sentiment and session bucket aggregations (Section 8.2)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from hsp.storage.models import _require_tz_aware


class SentimentResult(BaseModel):
    """Schema-constrained per-post or per-article sentiment prediction."""

    post_id: str
    ticker: str
    backend: str
    model_version: str
    prompt_version: str
    stance: Literal["bullish", "neutral", "bearish"]
    score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    prob_bullish: float | None = Field(default=None, ge=0.0, le=1.0)
    prob_neutral: float | None = Field(default=None, ge=0.0, le=1.0)
    prob_bearish: float | None = Field(default=None, ge=0.0, le=1.0)
    entropy: float | None = Field(default=None, ge=0.0)
    calibrated_confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    is_abstained: bool = False
    abstain_reason: str | None = None
    text_hash: str = ""
    relevance: float = Field(ge=0.0, le=1.0)
    is_opinion: bool = True
    is_rumor: bool = False
    is_promo: bool = False
    sarcasm_suspected: bool = False
    text_en: str = ""
    created_at_utc: datetime

    @field_validator("created_at_utc")
    @classmethod
    def check_utc(cls, v: datetime, info) -> datetime:
        return _require_tz_aware(v, info.field_name)  # type: ignore[return-value]


class BucketSentiment(BaseModel):
    """Session-bucket sentiment metrics (close[t-1], close[t]] per ticker and source stream."""

    exchange: Literal["HKEX", "KRX"]
    ticker: str
    source: str
    session_date: date
    asof_utc: datetime
    n_posts: int = Field(ge=1)
    n_unique_authors: int = Field(ge=1)
    n_eff: float = Field(gt=0.0)
    s_raw: float = Field(ge=-1.0, le=1.0)
    s_weighted: float = Field(ge=-1.0, le=1.0)
    s_shrunk: float = Field(ge=-1.0, le=1.0)
    bullishness: float
    disagreement: float = Field(ge=0.0)
    mention_z: float
    coverage_ok: bool
    n_abstained: int = Field(default=0, ge=0)
    days_with_posts: int = Field(default=0, ge=0)
    coverage_score: float = Field(default=1.0, ge=0.0, le=1.0)
    has_truncated_source: bool = False
    effective_weight_scale: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("asof_utc")
    @classmethod
    def check_utc(cls, v: datetime, info) -> datetime:
        return _require_tz_aware(v, info.field_name)  # type: ignore[return-value]
