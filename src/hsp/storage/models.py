"""Canonical Pydantic v2 data contracts matching Section 8 of the Engineering Blueprint."""

from __future__ import annotations

import hashlib
from datetime import date, datetime
from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

from hsp.core.errors import LeakageError


class DataOrigin(str, Enum):
    """Data provenance enum enforced on every persisted row (N-02)."""

    REAL = "real"
    HISTORICAL = "historical"
    SYNTHETIC = "synthetic"
    MOCK = "mock"


def _require_tz_aware(dt: datetime | None, field_name: str) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        raise LeakageError(f"Field '{field_name}' must be timezone-aware UTC; naive datetime rejected.")
    return dt


def hash_author(raw_author: str | None, salt: str) -> str:
    """Anonymize author handles/IDs into a salted SHA-256 digest (N-05)."""
    if not raw_author:
        return "anonymous"
    return hashlib.sha256(f"{salt}|{raw_author}".encode("utf-8")).hexdigest()[:24]


def make_post_id(source: str, native_id: str) -> str:
    """Deterministic SHA-1 primary key sha1(source|native_id)."""
    return hashlib.sha1(f"{source}|{native_id}".encode("utf-8")).hexdigest()


def make_news_id(provider: str, canonical_url: str) -> str:
    """Deterministic SHA-1 primary key for deduplicated news articles."""
    return hashlib.sha1(f"{provider}|{canonical_url}".encode("utf-8")).hexdigest()


class SourceRun(BaseModel):
    """Metadata record for every external API batch (R-03, R-22)."""

    run_id: str
    provider: str
    actor_slug: str | None = None
    actor_id: str | None = None
    build: str | None = None
    input_hash: str
    dataset_id: str | None = None
    started_at: datetime
    finished_at: datetime
    n_items: int = 0
    cost_usd: float = 0.0
    status: Literal["OK", "FAILED", "DRY_RUN", "TRUNCATED", "EMPTY"] = "OK"
    raw_path: str
    raw_sha256: str
    data_origin: DataOrigin = DataOrigin.REAL

    @field_validator("started_at", "finished_at")
    @classmethod
    def check_utc(cls, v: datetime, info) -> datetime:
        return _require_tz_aware(v, info.field_name)  # type: ignore[return-value]


class SocialPost(BaseModel):
    """Canonical normalized social post schema (R-09, R-10)."""

    post_id: str
    source: str
    exchange: Literal["HKEX", "KRX"]
    run_id: str
    native_id: str
    url: str | None = None
    matched_ticker: str
    matched_via: Literal["ticker_code", "cashtag", "alias", "keyword", "board"]
    title: str | None = None
    text_raw: str
    text_clean: str
    lang: str = "und"

    created_at_utc: datetime
    created_at_local: datetime
    available_at_utc: datetime
    first_seen_at_utc: datetime
    session_date: date

    likes: int | None = None
    dislikes: int | None = None
    reposts: int | None = None
    views: int | None = None
    replies: int | None = None

    likes_missing: bool = False
    reposts_missing: bool = False
    views_missing: bool = False
    views_is_rounded: bool = False

    engagement_snapshot_utc: datetime
    author_hash: str
    author_followers: int | None = None
    followers_missing: bool = False
    holder_verified: bool | None = None

    is_reply: bool = False
    parent_id: str | None = None
    is_forward: bool = False

    spam_score: float = 0.0
    is_spam: bool = False
    dup_cluster_id: str | None = None
    cluster_size: int = 1
    is_cluster_rep: bool = True

    data_origin: DataOrigin = DataOrigin.REAL

    @field_validator("created_at_utc", "available_at_utc", "first_seen_at_utc", "engagement_snapshot_utc")
    @classmethod
    def check_utc_fields(cls, v: datetime, info) -> datetime:
        return _require_tz_aware(v, info.field_name)  # type: ignore[return-value]

    @model_validator(mode="after")
    def check_explicit_missing_flags(self) -> "SocialPost":
        if self.likes is None and not self.likes_missing:
            self.likes_missing = True
        if self.reposts is None and not self.reposts_missing:
            self.reposts_missing = True
        if self.views is None and not self.views_missing:
            self.views_missing = True
        if self.author_followers is None and not self.followers_missing:
            self.followers_missing = True
        return self


class NewsItem(BaseModel):
    """Canonical news article schema with explicit Exa date confidence (R-04, R-12)."""

    news_id: str
    provider: str
    run_id: str
    url: str
    url_canonical: str
    domain: str
    title: str
    highlights: str | None = None
    text_excerpt: str | None = None
    lang: str = "und"
    matched_ticker: str
    published_at_raw: str | None = None
    published_at_utc: datetime | None = None
    date_precision: Literal["datetime", "date_only", "unknown"] = "unknown"
    date_source: str = "exa"
    date_confidence: Literal["high", "medium", "low"] = "low"
    retrieved_at_utc: datetime
    available_at_utc: datetime
    event_type: str | None = None
    is_rumor: bool = False
    data_origin: DataOrigin = DataOrigin.REAL

    @field_validator("published_at_utc", "retrieved_at_utc", "available_at_utc")
    @classmethod
    def check_utc_fields(cls, v: datetime | None, info) -> datetime | None:
        return _require_tz_aware(v, info.field_name)


class PriceBar(BaseModel):
    """Canonical daily/intraday OHLCV market bar (R-13)."""

    exchange: Literal["HKEX", "KRX"]
    ticker: str
    asset_name: str
    bar_interval: Literal["1d", "60m"] = "1d"
    ts_utc: datetime
    session_date: date
    open: float
    high: float
    low: float
    close: float
    adj_close: float
    volume: int = Field(ge=0)
    currency: str
    source: str
    fetched_at_utc: datetime
    ohlc_clamped: bool = False
    validation_flags: str = ""
    data_origin: DataOrigin = DataOrigin.HISTORICAL

    @field_validator("ts_utc", "fetched_at_utc")
    @classmethod
    def check_utc_fields(cls, v: datetime, info) -> datetime:
        return _require_tz_aware(v, info.field_name)  # type: ignore[return-value]

    @model_validator(mode="after")
    def check_ohlc_invariants(self) -> "PriceBar":
        if self.high < max(self.open, self.close) - 1e-9:
            raise ValueError(f"Invalid OHLC bar {self.ticker} {self.session_date}: high < max(open, close)")
        if self.low > min(self.open, self.close) + 1e-9:
            raise ValueError(f"Invalid OHLC bar {self.ticker} {self.session_date}: low > min(open, close)")
        if self.close <= 0 or self.open <= 0:
            raise ValueError(f"Non-positive price for {self.ticker} {self.session_date}")
        return self
