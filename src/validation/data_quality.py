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

import numpy as np
import pandas as pd

from hsp.core.time_utils import get_calendar, now_utc
from hsp.ingest.market import reconcile_price_streams
from hsp.storage.duckdb_store import DuckDBStore
from hsp.storage.models import PriceBar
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
    valid_by_source: dict[str, int] = field(default_factory=dict)
    duplicate_rows: int = 0
    spam_rows: int = 0
    quarantined_rows: int = 0
    quarantined_non_dup_rows: int = 0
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
    market_validation: dict[str, Any] = field(default_factory=dict)
    news_validation: dict[str, Any] = field(default_factory=dict)
    coverage_rows: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_social_rows": self.total_social_rows,
            "valid_unique_rows": self.valid_unique_rows,
            "valid_by_source": self.valid_by_source,
            "duplicate_rows": self.duplicate_rows,
            "spam_rows": self.spam_rows,
            "quarantined_rows": self.quarantined_rows,
            "quarantined_non_dup_rows": self.quarantined_non_dup_rows,
            "rejection_counts": self.rejection_counts,
            "missing_field_rates": self.missing_field_rates,
            "truncated_runs": self.truncated_runs,
            "naver_pagination_supported": self.naver_pagination_supported,
            "naver_actor_notes": self.naver_actor_notes,
            "news_total_rows": self.news_total_rows,
            "news_low_confidence_rows": self.news_low_confidence_rows,
            "market_validation": self.market_validation,
            "news_validation": self.news_validation,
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
        valid_mask = (~clean_df["is_spam"]) & (clean_df["is_cluster_rep"]) & (~clean_df["post_id"].isin(quarantine_ids))
        valid_df = clean_df[valid_mask]
        summary.valid_unique_rows = int(len(valid_df))
        summary.quarantined_non_dup_rows = int(len(quarantine_ids))
        summary.valid_by_source = {
            str(src): int(cnt) for src, cnt in valid_df["source"].value_counts().sort_index().items()
        }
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
        summary.market_validation, summary.news_validation = audit_market_and_news_invariants(store, registry)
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


def audit_market_and_news_invariants(
    store: DuckDBStore,
    registry: UniverseRegistry,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify full DuckDB OHLCV & Exa news invariants (duplicates, calendar, tz, OHLC ordering, splits, close diffs)."""
    cur = store.conn.cursor()
    try:
        bars_df = cur.execute("SELECT * FROM price_bars ORDER BY ticker, session_date, source").df()
        news_df = cur.execute("SELECT * FROM news_items").df()
    finally:
        cur.close()

    mkt_report: dict[str, Any] = {
        "total_price_bars": int(len(bars_df)),
        "unique_key_violations": 0,
        "calendar_invalid_rows": 0,
        "tz_aware_ok": True,
        "ohlc_ordering_violations": 0,
        "ohlc_clamped_vendor_flags": 0,
        "nonpositive_price_rows": 0,
        "negative_volume_rows": 0,
        "zero_volume_rows": 0,
        "corp_action_adj_ratio_jumps": 0,
        "missing_sessions_by_ticker": {},
        "cross_source_discrepancies": {},
    }
    if not bars_df.empty:
        bars_df["session_date_d"] = pd.to_datetime(bars_df["session_date"]).dt.date
        mkt_report["unique_key_violations"] = int(
            bars_df.duplicated(subset=["ticker", "session_date_d", "bar_interval", "source"]).sum()
        )
        ts_ser = bars_df["ts_utc"]
        mkt_report["tz_aware_ok"] = bool(isinstance(ts_ser.dtype, pd.DatetimeTZDtype) or ts_ser.dropna().apply(lambda x: getattr(x, "tzinfo", None) is not None).all())
        mkt_report["nonpositive_price_rows"] = int(((bars_df["open"] <= 0) | (bars_df["close"] <= 0) | (bars_df["high"] <= 0) | (bars_df["low"] <= 0)).sum())
        mkt_report["ohlc_ordering_violations"] = int(
            ((bars_df["high"] + 1e-9 < bars_df[["open", "close"]].max(axis=1)) | (bars_df["low"] - 1e-9 > bars_df[["open", "close"]].min(axis=1))).sum()
        )
        if "ohlc_clamped" in bars_df.columns:
            mkt_report["ohlc_clamped_vendor_flags"] = int(bars_df["ohlc_clamped"].fillna(False).astype(bool).sum())
        mkt_report["negative_volume_rows"] = int((bars_df["volume"] < 0).sum())
        mkt_report["zero_volume_rows"] = int((bars_df["volume"] == 0).sum())

        cal_bad = 0
        adj_jumps = 0
        miss_by_tk: dict[str, Any] = {}
        disc_by_tk: dict[str, Any] = {}

        primary = bars_df[bars_df["source"] == "apify_historical_prices"] if (bars_df["source"] == "apify_historical_prices").any() else bars_df
        for asset in registry.all_assets():
            cal = get_calendar(asset.calendar_code)
            sub_all = bars_df[bars_df["ticker"] == asset.ticker]
            if not sub_all.empty:
                for sd in sub_all["session_date_d"].unique():
                    if not cal.is_session(pd.Timestamp(sd)):
                        cal_bad += 1

            sub_p = primary[primary["ticker"] == asset.ticker].sort_values("session_date_d")
            if len(sub_p) >= 2:
                expected = [ts.date() for ts in cal.sessions_in_range(sub_p["session_date_d"].iloc[0], sub_p["session_date_d"].iloc[-1])]
                missing = sorted(set(expected) - set(sub_p["session_date_d"]))
                miss_by_tk[asset.ticker] = {
                    "bars": int(len(sub_p)),
                    "expected_sessions": int(len(expected)),
                    "missing_sessions": int(len(missing)),
                    "latest_session": str(sub_p["session_date_d"].iloc[-1]),
                }
                ratio = (sub_p["adj_close"] / np.maximum(sub_p["close"], 1e-9)).to_numpy(dtype=float)
                diff_r = np.abs(np.diff(np.log(np.maximum(ratio, 1e-9))))
                adj_jumps += int(np.sum(diff_r > 0.08))

            # Cross-source discrepancy check when secondary market actor is present (e.g. KRX)
            srcs = sub_all["source"].unique().tolist()
            if len(srcs) >= 2:
                p_sub = sub_all[sub_all["source"] == srcs[0]]
                s_sub = sub_all[sub_all["source"] == srcs[1]]
                p_bars_obj = [
                    PriceBar(
                        exchange=asset.exchange, ticker=asset.ticker, asset_name=asset.asset_name, bar_interval="1d",
                        ts_utc=pd.Timestamp(r["ts_utc"], tz="UTC").to_pydatetime() if pd.Timestamp(r["ts_utc"]).tzinfo is None else pd.Timestamp(r["ts_utc"]).to_pydatetime(),
                        session_date=r["session_date_d"], open=float(r["open"]), high=float(r["high"]), low=float(r["low"]),
                        close=float(r["close"]), adj_close=float(r["adj_close"]), volume=int(r["volume"]),
                        currency=asset.currency, source=str(r["source"]),
                        fetched_at_utc=now_utc(),
                    )
                    for _, r in p_sub.iterrows()
                ]
                s_bars_obj = [
                    PriceBar(
                        exchange=asset.exchange, ticker=asset.ticker, asset_name=asset.asset_name, bar_interval="1d",
                        ts_utc=pd.Timestamp(r["ts_utc"], tz="UTC").to_pydatetime() if pd.Timestamp(r["ts_utc"]).tzinfo is None else pd.Timestamp(r["ts_utc"]).to_pydatetime(),
                        session_date=r["session_date_d"], open=float(r["open"]), high=float(r["high"]), low=float(r["low"]),
                        close=float(r["close"]), adj_close=float(r["adj_close"]), volume=int(r["volume"]),
                        currency=asset.currency, source=str(r["source"]),
                        fetched_at_utc=now_utc(),
                    )
                    for _, r in s_sub.iterrows()
                ]
                disc_by_tk[asset.ticker] = reconcile_price_streams(p_bars_obj, s_bars_obj)

        mkt_report["calendar_invalid_rows"] = int(cal_bad)
        mkt_report["corp_action_adj_ratio_jumps"] = int(adj_jumps)
        mkt_report["missing_sessions_by_ticker"] = miss_by_tk
        mkt_report["cross_source_discrepancies"] = disc_by_tk

    news_report: dict[str, Any] = {
        "total_news_rows": int(len(news_df)),
        "high_conf_rows": 0,
        "medium_conf_rows": 0,
        "low_conf_excluded_from_primary": 0,
        "published_after_available_violations": 0,
    }
    if not news_df.empty:
        dc = news_df["date_confidence"].astype(str)
        news_report["high_conf_rows"] = int((dc == "high").sum())
        news_report["medium_conf_rows"] = int((dc == "medium").sum())
        news_report["low_conf_excluded_from_primary"] = int((dc == "low").sum())
        both_ts = news_df[news_df["published_at_utc"].notna() & news_df["available_at_utc"].notna()]
        if not both_ts.empty:
            pub_dt = pd.to_datetime(both_ts["published_at_utc"], utc=True)
            avail_dt = pd.to_datetime(both_ts["available_at_utc"], utc=True)
            news_report["published_after_available_violations"] = int((pub_dt > avail_dt).sum())

    return mkt_report, news_report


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
