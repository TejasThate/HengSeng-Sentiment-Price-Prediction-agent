"""Post weighting, age-normalised engagement rank, and Bayesian-shrunk bucket aggregation."""

from __future__ import annotations

import math
from datetime import UTC, date
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from hsp.core.time_utils import align_to_session_bucket
from hsp.ingest.vetting import classify_telegram_message, load_channel_roles
from hsp.sentiment.models import BucketSentiment
from hsp.storage.duckdb_store import DuckDBStore
from hsp.universe.registry import UniverseRegistry

_SOURCE_PRIORS: dict[str, float] = {
    "lihkg": 1.0,
    "naver": 1.0,
    "telegram_discussion": 0.90,
    "telegram_research_news": 0.85,
    "exa_news": 1.0,
}


def compute_age_normalised_engagement(df: pd.DataFrame) -> pd.Series:
    """Rank engagement within each (stream, session_date) cohort to avoid scrape-time lookahead."""
    if df.empty:
        return pd.Series(dtype=float)

    raw_eng = np.zeros(len(df), dtype=float)
    likes = pd.to_numeric(df["likes"], errors="coerce").fillna(0.0).clip(lower=0.0)
    views = pd.to_numeric(df["views"], errors="coerce").fillna(0.0).clip(lower=0.0)
    has_eng = (~df["likes_missing"].fillna(True)) | (~df["views_missing"].fillna(True))
    raw_eng = np.log1p(likes) + 0.35 * np.log1p(views)

    out = pd.Series(0.5, index=df.index, dtype=float)
    tmp = pd.DataFrame({"eng": raw_eng, "ok": has_eng, "stream": df["stream"], "sess": df["session_date"]})
    for (_, _), grp in tmp.groupby(["stream", "sess"]):
        valid_idx = grp.index[grp["ok"]]
        if len(valid_idx) >= 2 and grp.loc[valid_idx, "eng"].nunique() > 1:
            ranks = grp.loc[valid_idx, "eng"].rank(pct=True)
            out.loc[valid_idx] = 0.5 + 0.5 * ranks
    return out


def aggregate_sentiment_buckets(
    store: DuckDBStore,
    registry: UniverseRegistry,
    *,
    backend: str = "lexicon",
    channels_config_path: Path | None = None,
    shrinkage_tau: float = 5.0,
    min_relevance: float = 0.35,
    include_low_conf_news: bool = False,
    ablate_engagement: bool = False,
) -> list[BucketSentiment]:
    """Aggregate scored posts and Exa news into leakage-safe, Bayesian-shrunk session buckets.

    Strictly separates retail investor streams (`lihkg`, `naver`, `telegram_discussion`,
    and `ALL_RETAIL`) from institutional/news streams (`telegram_research_news`, `exa_news`).
    Never emits zero-filled neutral rows for missing ticker-days.
    """
    active_roles = load_channel_roles(channels_config_path, vetted_only=True) if channels_config_path else {}

    cur = store.conn.cursor()
    try:
        social_df = cur.execute(
            """
            SELECT p.post_id, p.source, p.exchange, p.native_id, p.matched_ticker,
                   p.text_clean, p.created_at_utc, p.available_at_utc,
                   p.likes, p.views, p.likes_missing, p.views_missing,
                   p.author_hash, p.holder_verified, p.is_forward, p.is_spam,
                   p.cluster_size, p.is_cluster_rep,
                   s.score, s.confidence, s.relevance, s.is_promo
            FROM social_posts p
            JOIN sentiment_posts s
              ON p.post_id = s.post_id AND p.matched_ticker = s.ticker
            WHERE s.backend = ?
              AND NOT p.is_spam
              AND p.is_cluster_rep
              AND NOT COALESCE(s.is_promo, FALSE)
            """,
            [backend],
        ).df()

        news_df = cur.execute(
            """
            SELECT n.news_id AS post_id, 'exa_news' AS source, n.matched_ticker,
                   n.date_confidence, n.available_at_utc,
                   s.score, s.confidence, s.relevance, s.is_promo
            FROM news_items n
            JOIN sentiment_posts s
              ON n.news_id = s.post_id AND n.matched_ticker = s.ticker
            WHERE s.backend = ?
              AND NOT COALESCE(s.is_promo, FALSE)
            """,
            [backend],
        ).df()
    finally:
        cur.close()

    records: list[dict] = []

    if not social_df.empty:
        # Resolve exact channel stream separation before engagement normalization
        streams: list[str] = []
        keep_mask: list[bool] = []
        sess_dates: list[date] = []
        asof_utcs: list = []
        for _, r in social_df.iterrows():
            src = str(r["source"])
            ticker = str(r["matched_ticker"])
            try:
                asset = registry.get_asset(ticker)
            except Exception:
                keep_mask.append(False)
                streams.append("")
                sess_dates.append(date.today())
                asof_utcs.append(pd.NaT)
                continue

            if float(r["relevance"]) < min_relevance:
                keep_mask.append(False)
                streams.append("")
                sess_dates.append(date.today())
                asof_utcs.append(pd.NaT)
                continue

            if src == "telegram":
                handle = str(r["native_id"] or "").split(":", 1)[0].strip().lower()
                if active_roles and handle not in active_roles:
                    keep_mask.append(False)
                    streams.append("")
                    sess_dates.append(date.today())
                    asof_utcs.append(pd.NaT)
                    continue
                role = active_roles.get(handle)
                cat = classify_telegram_message(str(r.get("text_clean") or ""), bool(r.get("is_forward")), channel_role=role)
                if cat == "promotional_spam":
                    keep_mask.append(False)
                    streams.append("")
                    sess_dates.append(date.today())
                    asof_utcs.append(pd.NaT)
                    continue
                stream_name = "telegram_discussion" if cat == "investor_discussion" else "telegram_research_news"
            else:
                stream_name = src

            avail = pd.Timestamp(r["available_at_utc"]).to_pydatetime()
            if avail.tzinfo is None:
                avail = avail.replace(tzinfo=UTC)
            s_date, close_utc = align_to_session_bucket(avail, asset.calendar_code)
            keep_mask.append(True)
            streams.append(stream_name)
            sess_dates.append(s_date)
            asof_utcs.append(close_utc)

        sdf = social_df[keep_mask].copy().reset_index(drop=True)
        if not sdf.empty:
            sdf["stream"] = [s for s, k in zip(streams, keep_mask) if k]
            sdf["session_date"] = [d for d, k in zip(sess_dates, keep_mask) if k]
            sdf["asof_utc"] = [u for u, k in zip(asof_utcs, keep_mask) if k]
            sdf["eng_factor"] = 1.0 if ablate_engagement else compute_age_normalised_engagement(sdf)

            for _, r in sdf.iterrows():
                avail = pd.Timestamp(r["available_at_utc"]).to_pydatetime()
                if avail.tzinfo is None:
                    avail = avail.replace(tzinfo=UTC)
                close_dt = pd.Timestamp(r["asof_utc"]).to_pydatetime()
                if close_dt.tzinfo is None:
                    close_dt = close_dt.replace(tzinfo=UTC)
                hrs_before = max(0.0, (close_dt - avail).total_seconds() / 3600.0)
                recency = max(0.5, math.exp(-0.25 * (hrs_before / 24.0)))
                uniqueness = 1.0 / math.sqrt(max(1.0, float(r.get("cluster_size") or 1)))
                prior = _SOURCE_PRIORS.get(str(r["stream"]), 0.85)
                holder_bonus = 1.25 if r.get("holder_verified") is True else 1.0
                weight = (
                    max(0.05, float(r["relevance"]))
                    * max(0.1, float(r["confidence"]))
                    * uniqueness
                    * prior
                    * holder_bonus
                    * float(r["eng_factor"])
                    * recency
                )
                records.append(
                    {
                        "exchange": str(r["exchange"]),
                        "ticker": str(r["matched_ticker"]),
                        "stream": str(r["stream"]),
                        "is_retail": str(r["stream"]) in ("lihkg", "naver", "telegram_discussion"),
                        "session_date": r["session_date"],
                        "asof_utc": close_dt,
                        "author_hash": str(r["author_hash"] or r["post_id"]),
                        "score": float(r["score"]),
                        "weight": float(weight),
                    }
                )

    if not news_df.empty:
        for _, r in news_df.iterrows():
            if not include_low_conf_news and str(r["date_confidence"]) == "low":
                continue
            if float(r["relevance"]) < min_relevance:
                continue
            ticker = str(r["matched_ticker"])
            try:
                asset = registry.get_asset(ticker)
            except Exception:
                continue
            avail = pd.Timestamp(r["available_at_utc"]).to_pydatetime()
            if avail.tzinfo is None:
                avail = avail.replace(tzinfo=UTC)
            s_date, close_utc = align_to_session_bucket(avail, asset.calendar_code)
            conf_mult = 1.0 if str(r["date_confidence"]) == "high" else 0.7
            weight = max(0.05, float(r["relevance"])) * max(0.1, float(r["confidence"])) * conf_mult
            records.append(
                {
                    "exchange": asset.exchange,
                    "ticker": ticker,
                    "stream": "exa_news",
                    "is_retail": False,
                    "session_date": s_date,
                    "asof_utc": close_utc,
                    "author_hash": str(r["post_id"]),
                    "score": float(r["score"]),
                    "weight": float(weight),
                }
            )

    if not records:
        return []

    rec_df = pd.DataFrame(records)
    # Build per-stream groups PLUS strict retail-only composite ALL_RETAIL
    retail_df = rec_df[rec_df["is_retail"]].copy()
    if not retail_df.empty:
        retail_df["stream"] = "ALL_RETAIL"
        combined = pd.concat([rec_df, retail_df], ignore_index=True)
    else:
        combined = rec_df

    buckets: list[BucketSentiment] = []
    for (ex, ticker, stream), grp_all in combined.groupby(["exchange", "ticker", "stream"]):
        # Sort by session_date so mention_z uses expanding CAUSAL history only (zero lookahead!)
        by_day = []
        hist_counts: list[float] = []
        for sess_date, dgrp in grp_all.sort_values("session_date").groupby("session_date"):
            scores = dgrp["score"].to_numpy(dtype=float)
            weights = dgrp["weight"].to_numpy(dtype=float)
            w_sum = float(np.sum(weights))
            w_sq = float(np.sum(weights**2))
            n_eff = (w_sum**2 / w_sq) if w_sq > 0 else float(len(dgrp))

            s_raw = float(np.mean(scores))
            s_weighted = float(np.sum(weights * scores) / w_sum) if w_sum > 0 else s_raw
            s_shrunk = float((n_eff * s_weighted) / (n_eff + shrinkage_tau))

            n_bull = int(np.sum(scores >= 0.15))
            n_bear = int(np.sum(scores <= -0.15))
            bullishness = float(math.log((1.0 + n_bull) / (1.0 + n_bear)))
            disagreement = float(math.sqrt(max(0.0, 1.0 - (((n_bull - n_bear) / max(1, len(dgrp))) ** 2))))

            curr_log_n = math.log1p(len(dgrp))
            hist_counts.append(curr_log_n)
            if len(hist_counts) >= 2 and float(np.std(hist_counts, ddof=1)) > 1e-8:
                mention_z = float((curr_log_n - np.mean(hist_counts)) / np.std(hist_counts, ddof=1))
            else:
                mention_z = 0.0

            close_utc = dgrp["asof_utc"].iloc[0]
            if isinstance(close_utc, pd.Timestamp):
                close_utc = close_utc.to_pydatetime()
            if close_utc.tzinfo is None:
                close_utc = close_utc.replace(tzinfo=UTC)

            by_day.append(
                BucketSentiment(
                    exchange=ex,  # type: ignore[arg-type]
                    ticker=str(ticker),
                    source=str(stream),
                    session_date=sess_date,
                    asof_utc=close_utc,
                    n_posts=int(len(dgrp)),
                    n_unique_authors=int(dgrp["author_hash"].nunique()),
                    n_eff=round(n_eff, 4),
                    s_raw=round(max(-1.0, min(1.0, s_raw)), 4),
                    s_weighted=round(max(-1.0, min(1.0, s_weighted)), 4),
                    s_shrunk=round(max(-1.0, min(1.0, s_shrunk)), 4),
                    bullishness=round(bullishness, 4),
                    disagreement=round(disagreement, 4),
                    mention_z=round(mention_z, 4),
                    coverage_ok=len(dgrp) >= 1,
                )
            )
        buckets.extend(by_day)

    return sorted(buckets, key=lambda b: (b.exchange, b.ticker, b.source, b.session_date))
