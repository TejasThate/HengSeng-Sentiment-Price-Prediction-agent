"""Comprehensive data quality, deduplication, spam detection, and coverage audit (N-01, R-08)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from hsp.core.time_utils import get_calendar, now_utc
from hsp.storage.duckdb_store import DuckDBStore
from hsp.universe.registry import UniverseRegistry

_SPAM_URL_RE = re.compile(r"(https?://|t\.me/|bit\.ly|tinyurl\.com)", flags=re.IGNORECASE)
_SPAM_KEYWORDS_RE = re.compile(
    r"(리딩방|무료상담|VIP방|수익률\s*보장|카톡\s*문의|텔레그램\s*문의|접속주소|선착순|무료체험|종목추천|"
    r"接盘|一手票|票方|摆现|招商|加群|私聊|进群|免费领|带单|稳赚|"
    r"guaranteed\s+profit|dm\s+me|join\s+vip|pump\s+group|free\s+signal)",
    flags=re.IGNORECASE,
)
_REPEAT_CHAR_RE = re.compile(r"(.)\1{7,}")


QUARANTINE_DDL = """
CREATE TABLE IF NOT EXISTS quarantine_posts (
    post_id TEXT,
    source TEXT,
    exchange TEXT,
    matched_ticker TEXT,
    reason_code TEXT,
    created_at_utc TIMESTAMPTZ,
    text_preview TEXT,
    quarantined_at_utc TIMESTAMPTZ,
    data_origin TEXT,
    PRIMARY KEY (post_id, reason_code)
);
"""


def init_quarantine_table(store: DuckDBStore) -> None:
    cur = store.conn.cursor()
    try:
        cur.execute(QUARANTINE_DDL)
    finally:
        cur.close()


def normalize_for_dedup(text: str) -> str:
    """Normalize text for exact + near-duplicate clustering."""
    no_urls = re.sub(r"https?://\S+", " ", text or "")
    stripped = re.sub(r"[\W_]+", " ", no_urls.lower()).strip()
    return re.sub(r"\s+", " ", stripped)


def compute_spam_score(text: str, is_forward: bool = False) -> float:
    """Heuristic spam score in [0.0, 1.0]."""
    if not text:
        return 1.0
    score = 0.0
    if _SPAM_KEYWORDS_RE.search(text):
        score += 0.65
    urls = _SPAM_URL_RE.findall(text)
    if len(urls) >= 2:
        score += 0.35
    elif len(urls) == 1:
        score += 0.15
    if _REPEAT_CHAR_RE.search(text):
        score += 0.25
    if is_forward:
        score += 0.15
    if len(text.strip()) < 6:
        score += 0.25
    return round(min(1.0, score), 3)


@dataclass
class DataQualitySummary:
    total_social_rows: int = 0
    valid_unique_rows: int = 0
    duplicate_rows: int = 0
    spam_rows: int = 0
    quarantined_rows: int = 0
    rejection_counts: dict[str, int] = field(default_factory=dict)
    missing_field_rates: dict[str, dict[str, float]] = field(default_factory=dict)
    truncated_runs: list[dict[str, Any]] = field(default_factory=list)
    naver_pagination_supported: bool = False
    naver_actor_notes: str = (
        "Confirmed via Apify actor inputSchema (hgservices/naver-stock-discussion-scraper): "
        "supports only stocks, dateFrom, maxResults newest-first; no page/cursor/dateTo pagination."
    )
    news_total_rows: int = 0
    news_low_confidence_rows: int = 0
    coverage_rows: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_social_rows": self.total_social_rows,
            "valid_unique_rows": self.valid_unique_rows,
            "duplicate_rows": self.duplicate_rows,
            "spam_rows": self.spam_rows,
            "quarantined_rows": self.quarantined_rows,
            "rejection_counts": self.rejection_counts,
            "missing_field_rates": self.missing_field_rates,
            "truncated_runs": self.truncated_runs,
            "naver_pagination_supported": self.naver_pagination_supported,
            "naver_actor_notes": self.naver_actor_notes,
            "news_total_rows": self.news_total_rows,
            "news_low_confidence_rows": self.news_low_confidence_rows,
            "coverage_rows": self.coverage_rows,
            "warnings": self.warnings,
        }


def audit_and_clean_social_posts(
    store: DuckDBStore,
    registry: UniverseRegistry,
    lookback_days: int = 10,
    ref_now: datetime | None = None,
) -> DataQualitySummary:
    """Validate, deduplicate, spam-score, and quarantine invalid social_posts without silent drops."""
    init_quarantine_table(store)
    now = ref_now or now_utc()
    future_cutoff = now + timedelta(minutes=5)
    valid_tickers = {a.ticker for a in registry.all_assets()}

    cur = store.conn.cursor()
    try:
        df = cur.execute("SELECT * FROM social_posts ORDER BY created_at_utc ASC").df()
    finally:
        cur.close()

    summary = DataQualitySummary(total_social_rows=len(df))
    if df.empty:
        return summary

    quarantine_records: list[dict[str, Any]] = []
    seen_clusters: dict[str, str] = {}
    cluster_sizes: dict[str, int] = {}

    updates: list[tuple[float, bool, str, int, bool, str]] = []
    quarantine_ids: set[str] = set()

    # First pass: compute cluster IDs and rejection checks
    norm_keys: list[str] = []
    for _, row in df.iterrows():
        norm_text = normalize_for_dedup(str(row.get("text_clean") or row.get("text_raw") or ""))
        key_src = f"{row['exchange']}|{row['matched_ticker']}|{norm_text}"
        cid = hashlib.sha1(key_src.encode("utf-8")).hexdigest()[:16] if norm_text else str(row["post_id"])[:16]
        norm_keys.append(cid)
        cluster_sizes[cid] = cluster_sizes.get(cid, 0) + 1

    for idx, (_, row) in enumerate(df.iterrows()):
        post_id = str(row["post_id"])
        ticker = str(row.get("matched_ticker") or "")
        text = str(row.get("text_clean") or row.get("text_raw") or "").strip()
        cid = norm_keys[idx]
        created_ts = pd.Timestamp(row["created_at_utc"]).to_pydatetime() if pd.notna(row["created_at_utc"]) else None
        if created_ts is not None and created_ts.tzinfo is None:
            created_ts = created_ts.replace(tzinfo=UTC)

        reasons: list[str] = []
        if ticker not in valid_tickers:
            reasons.append("MISSING_OR_UNKNOWN_TICKER")
        if not text or len(text) < 3:
            reasons.append("EMPTY_MESSAGE")
        if created_ts is None:
            reasons.append("INVALID_TIMESTAMP")
        elif created_ts > future_cutoff:
            reasons.append("FUTURE_TIMESTAMP")

        spam_score = compute_spam_score(text, bool(row.get("is_forward")))
        is_spam = spam_score >= 0.5
        if is_spam:
            summary.spam_rows += 1
            if spam_score >= 0.65:
                reasons.append("HIGH_SPAM_SCORE")

        is_rep = cid not in seen_clusters
        if is_rep:
            seen_clusters[cid] = post_id
        else:
            summary.duplicate_rows += 1
            reasons.append("DUPLICATE_POST")

        if reasons:
            for r_code in reasons:
                summary.rejection_counts[r_code] = summary.rejection_counts.get(r_code, 0) + 1
                quarantine_records.append(
                    {
                        "post_id": post_id,
                        "source": str(row["source"]),
                        "exchange": str(row["exchange"]),
                        "matched_ticker": ticker,
                        "reason_code": r_code,
                        "created_at_utc": created_ts,
                        "text_preview": text[:160],
                        "quarantined_at_utc": now,
                        "data_origin": str(row.get("data_origin") or "real"),
                    }
                )
            if any(r in ("MISSING_OR_UNKNOWN_TICKER", "EMPTY_MESSAGE", "INVALID_TIMESTAMP", "FUTURE_TIMESTAMP", "HIGH_SPAM_SCORE") for r in reasons):
                quarantine_ids.add(post_id)

        updates.append((spam_score, is_spam, cid, cluster_sizes[cid], is_rep, post_id))

    summary.quarantined_rows = len(quarantine_ids)

    # Persist spam scores & dedup cluster fields back into social_posts
    cur = store.conn.cursor()
    try:
        cur.executemany(
            """
            UPDATE social_posts
            SET spam_score = ?, is_spam = ?, dup_cluster_id = ?, cluster_size = ?, is_cluster_rep = ?
            WHERE post_id = ?
            """,
            updates,
        )
        cur.execute("DELETE FROM quarantine_posts")
        if quarantine_records:
            q_df = pd.DataFrame(quarantine_records)
            cur.register("_tmp_q", q_df)
            cur.execute("INSERT OR REPLACE INTO quarantine_posts SELECT * FROM _tmp_q")
            cur.unregister("_tmp_q")
    finally:
        cur.close()

    # Re-export Parquet partitions after cleaning metadata update
    cur = store.conn.cursor()
    try:
        clean_df = cur.execute("SELECT * FROM social_posts").df()
        summary.valid_unique_rows = int(
            ((~clean_df["is_spam"]) & (clean_df["is_cluster_rep"]) & (~clean_df["post_id"].isin(quarantine_ids))).sum()
        )
    finally:
        cur.close()
    store._export_parquet_by_exchange("social_posts", clean_df)

    # Missing engagement field rates per source
    for src, grp in clean_df.groupby("source"):
        summary.missing_field_rates[str(src)] = {
            "count": int(len(grp)),
            "likes_missing_pct": round(float(grp["likes_missing"].mean() * 100.0), 1),
            "views_missing_pct": round(float(grp["views_missing"].mean() * 100.0), 1),
            "reposts_missing_pct": round(float(grp["reposts_missing"].mean() * 100.0), 1),
            "followers_missing_pct": round(float(grp["followers_missing"].mean() * 100.0), 1),
        }

    # Check truncation flags in source_runs
    cur = store.conn.cursor()
    try:
        trunc = cur.execute(
            "SELECT run_id, provider, n_items, cost_usd, status FROM source_runs WHERE status = 'TRUNCATED'"
        ).fetchall()
        for r_id, prov, n_items, cost, status in trunc:
            summary.truncated_runs.append(
                {"run_id": r_id, "provider": prov, "n_items": int(n_items), "cost_usd": float(cost), "status": status}
            )
            summary.warnings.append(f"Run {r_id} ({prov}) flagged {status} at {n_items} items.")

        news_stats = cur.execute(
            "SELECT COUNT(*), SUM(CASE WHEN date_confidence='low' THEN 1 ELSE 0 END) FROM news_items"
        ).fetchone()
        summary.news_total_rows = int(news_stats[0] or 0)
        summary.news_low_confidence_rows = int(news_stats[1] or 0)
    finally:
        cur.close()

    # Compute true trading-day coverage score per ticker and per source
    summary.coverage_rows = compute_ticker_source_coverage(
        clean_df, registry, lookback_days=lookback_days, ref_now=now, exclude_ids=quarantine_ids
    )
    for row in summary.coverage_rows:
        if row["source"] == "ALL" and row["coverage_score"] < 0.4:
            summary.warnings.append(
                f"Low 10d trading-day coverage for {row['ticker']} ({row['days_with_valid_posts']}/{row['total_trading_days']} sessions, {row['valid_unique_posts']} posts)."
            )

    return summary


def compute_ticker_source_coverage(
    df: pd.DataFrame,
    registry: UniverseRegistry,
    lookback_days: int = 10,
    ref_now: datetime | None = None,
    exclude_ids: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Calculate Coverage = (Days with valid posts / Total trading days) per ticker & source."""
    now_dt = ref_now or now_utc()
    start_dt = now_dt.date() - timedelta(days=lookback_days)
    if df.empty:
        valid = df
    else:
        mask = (~df["is_spam"]) & (df["is_cluster_rep"])
        if exclude_ids:
            mask = mask & (~df["post_id"].isin(exclude_ids))
        valid = df[mask]

    rows: list[dict[str, Any]] = []
    for asset in registry.all_assets():
        cal = get_calendar(asset.calendar_code)
        asset_local_date = now_dt.astimezone(ZoneInfo(asset.timezone)).date()
        sub_t = valid[valid["matched_ticker"] == asset.ticker] if not valid.empty else valid

        max_sess = max(now_dt.date(), asset_local_date)
        if not sub_t.empty:
            valid_dates = [
                d for d in pd.to_datetime(sub_t["session_date"]).dt.date if d <= asset_local_date + timedelta(days=4)
            ]
            if valid_dates:
                max_sess = max(max_sess, max(valid_dates))

        sessions = [ts.date() for ts in cal.sessions_in_range(start_dt, max_sess)]
        total_days = max(1, len(sessions))
        session_set = set(sessions)

        sources = sorted(sub_t["source"].unique().tolist()) if not sub_t.empty else []

        # Per-source coverage
        for src in sources:
            sub_s = sub_t[sub_t["source"] == src]
            days_hit = len(set(pd.to_datetime(sub_s["session_date"]).dt.date) & session_set)
            rows.append(
                {
                    "exchange": asset.exchange,
                    "ticker": asset.ticker,
                    "source": str(src),
                    "total_posts": int(len(df[(df["matched_ticker"] == asset.ticker) & (df["source"] == src)])),
                    "valid_unique_posts": int(len(sub_s)),
                    "days_with_valid_posts": days_hit,
                    "total_trading_days": total_days,
                    "coverage_score": round(days_hit / total_days, 3),
                }
            )

        # Combined ticker coverage across all social sources
        all_days_hit = (
            len(set(pd.to_datetime(sub_t["session_date"]).dt.date) & session_set) if not sub_t.empty else 0
        )
        total_raw_t = int(len(df[df["matched_ticker"] == asset.ticker])) if not df.empty else 0
        rows.append(
            {
                "exchange": asset.exchange,
                "ticker": asset.ticker,
                "source": "ALL",
                "total_posts": total_raw_t,
                "valid_unique_posts": int(len(sub_t)),
                "days_with_valid_posts": all_days_hit,
                "total_trading_days": total_days,
                "coverage_score": round(all_days_hit / total_days, 3),
            }
        )
    return rows


def run_full_quality_audit(
    store: DuckDBStore,
    registry: UniverseRegistry,
    reports_dir: Path,
    lookback_days: int = 10,
) -> DataQualitySummary:
    """Run quality audit and write JSON + CSV deliverables to reports_dir."""
    summary = audit_and_clean_social_posts(store, registry, lookback_days=lookback_days)
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "data_quality_report.json").write_text(
        json.dumps(summary.to_dict(), indent=2, default=str), encoding="utf-8"
    )
    if summary.coverage_rows:
        pd.DataFrame(summary.coverage_rows).to_csv(reports_dir / "coverage_report.csv", index=False)
    return summary
