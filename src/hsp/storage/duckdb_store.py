"""DuckDB schema initialization, Pandera write validation, and raw JSONL archiving."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import duckdb
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Column, DataFrameSchema

from hsp.core.errors import SchemaValidationError
from hsp.storage.models import NewsItem, PriceBar, SocialPost, SourceRun

VALID_SOCIAL_FILTER = (
    "NOT is_spam AND is_cluster_rep "
    "AND post_id NOT IN (SELECT post_id FROM quarantine_posts WHERE reason_code != 'DUPLICATE_POST')"
)

DDL_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS source_runs (
        run_id TEXT PRIMARY KEY,
        provider TEXT,
        actor_slug TEXT,
        actor_id TEXT,
        build TEXT,
        input_hash TEXT,
        dataset_id TEXT,
        started_at TIMESTAMPTZ,
        finished_at TIMESTAMPTZ,
        n_items INT,
        cost_usd DOUBLE,
        status TEXT,
        raw_path TEXT,
        raw_sha256 TEXT,
        data_origin TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS social_posts (
        post_id TEXT PRIMARY KEY,
        source TEXT,
        exchange TEXT,
        run_id TEXT,
        native_id TEXT,
        url TEXT,
        matched_ticker TEXT,
        matched_via TEXT,
        title TEXT,
        text_raw TEXT,
        text_clean TEXT,
        lang TEXT,
        created_at_utc TIMESTAMPTZ,
        created_at_local TIMESTAMP,
        available_at_utc TIMESTAMPTZ,
        first_seen_at_utc TIMESTAMPTZ,
        session_date DATE,
        likes INT,
        dislikes INT,
        reposts INT,
        views BIGINT,
        replies INT,
        likes_missing BOOL,
        reposts_missing BOOL,
        views_missing BOOL,
        views_is_rounded BOOL,
        engagement_snapshot_utc TIMESTAMPTZ,
        author_hash TEXT,
        author_followers BIGINT,
        followers_missing BOOL,
        holder_verified BOOL,
        is_reply BOOL,
        parent_id TEXT,
        is_forward BOOL,
        spam_score DOUBLE,
        is_spam BOOL,
        dup_cluster_id TEXT,
        cluster_size INT,
        is_cluster_rep BOOL,
        data_origin TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS news_items (
        news_id TEXT PRIMARY KEY,
        provider TEXT,
        run_id TEXT,
        url TEXT,
        url_canonical TEXT,
        domain TEXT,
        title TEXT,
        highlights TEXT,
        text_excerpt TEXT,
        lang TEXT,
        matched_ticker TEXT,
        published_at_raw TEXT,
        published_at_utc TIMESTAMPTZ,
        date_precision TEXT,
        date_source TEXT,
        date_confidence TEXT,
        retrieved_at_utc TIMESTAMPTZ,
        available_at_utc TIMESTAMPTZ,
        event_type TEXT,
        is_rumor BOOL,
        data_origin TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS price_bars (
        exchange TEXT,
        ticker TEXT,
        asset_name TEXT,
        bar_interval TEXT,
        ts_utc TIMESTAMPTZ,
        session_date DATE,
        open DOUBLE,
        high DOUBLE,
        low DOUBLE,
        close DOUBLE,
        adj_close DOUBLE,
        volume BIGINT,
        currency TEXT,
        source TEXT,
        fetched_at_utc TIMESTAMPTZ,
        ohlc_clamped BOOL,
        validation_flags TEXT,
        data_origin TEXT,
        PRIMARY KEY (exchange, ticker, bar_interval, ts_utc, source)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sentiment_posts (
        post_id TEXT,
        ticker TEXT,
        backend TEXT,
        model_version TEXT,
        prompt_version TEXT,
        stance TEXT,
        score DOUBLE,
        confidence DOUBLE,
        prob_bullish DOUBLE,
        prob_neutral DOUBLE,
        prob_bearish DOUBLE,
        entropy DOUBLE,
        calibrated_confidence DOUBLE,
        is_abstained BOOL,
        abstain_reason TEXT,
        text_hash TEXT,
        relevance DOUBLE,
        is_opinion BOOL,
        is_rumor BOOL,
        is_promo BOOL,
        sarcasm_suspected BOOL,
        text_en TEXT,
        created_at_utc TIMESTAMPTZ,
        PRIMARY KEY (post_id, ticker, backend)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS sentiment_buckets (
        exchange TEXT,
        ticker TEXT,
        source TEXT,
        session_date DATE,
        asof_utc TIMESTAMPTZ,
        n_posts INT,
        n_unique_authors INT,
        n_eff DOUBLE,
        s_raw DOUBLE,
        s_weighted DOUBLE,
        s_shrunk DOUBLE,
        bullishness DOUBLE,
        disagreement DOUBLE,
        mention_z DOUBLE,
        coverage_ok BOOL,
        n_abstained INT,
        days_with_posts INT,
        coverage_score DOUBLE,
        has_truncated_source BOOL,
        effective_weight_scale DOUBLE,
        PRIMARY KEY (exchange, ticker, source, session_date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS predictions (
        pred_id TEXT PRIMARY KEY,
        exchange TEXT,
        ticker TEXT,
        asof_utc TIMESTAMPTZ,
        target_session DATE,
        last_close DOUBLE,
        pred_logret DOUBLE,
        pred_price DOUBLE,
        lo_80 DOUBLE,
        hi_80 DOUBLE,
        lo_90 DOUBLE,
        hi_90 DOUBLE,
        p_up DOUBLE,
        model_id TEXT,
        feature_hash TEXT,
        status TEXT,
        realised_close DOUBLE,
        realised_logret DOUBLE,
        scored_at_utc TIMESTAMPTZ,
        data_origin TEXT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS levels (
        ticker TEXT,
        exchange TEXT,
        session_date DATE,
        asof_utc TIMESTAMPTZ,
        last_close DOUBLE,
        atr_14 DOUBLE,
        trend_regime TEXT,
        nearest_support DOUBLE,
        nearest_resistance DOUBLE,
        support_distance_pct DOUBLE,
        resistance_distance_pct DOUBLE,
        zones_json TEXT,
        PRIMARY KEY (ticker, session_date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS position_signals (
        ticker TEXT,
        exchange TEXT,
        session_date DATE,
        asof_utc TIMESTAMPTZ,
        stance TEXT,
        trend_regime TEXT,
        rationale TEXT,
        PRIMARY KEY (ticker, session_date)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS realized_checks (
        check_id TEXT PRIMARY KEY,
        pred_id TEXT,
        pred_entry_hash TEXT,
        exchange TEXT,
        ticker TEXT,
        target_session DATE,
        last_close DOUBLE,
        pred_price DOUBLE,
        pred_logret DOUBLE,
        lo_80 DOUBLE,
        hi_80 DOUBLE,
        lo_90 DOUBLE,
        hi_90 DOUBLE,
        realised_close DOUBLE,
        realised_logret DOUBLE,
        price_error DOUBLE,
        abs_pct_error DOUBLE,
        logret_error DOUBLE,
        direction_hit BOOL,
        in_80_band BOOL,
        in_90_band BOOL,
        check_status TEXT,
        pending_reason TEXT,
        bar_fetched_at_utc TIMESTAMPTZ,
        checked_at_utc TIMESTAMPTZ
    );
    """,
    """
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
    """,
]

SOCIAL_PA_SCHEMA = DataFrameSchema(
    {
        "post_id": Column(str, nullable=False),
        "source": Column(str, nullable=False),
        "exchange": Column(str, pa.Check.isin(["HKEX", "KRX"]), nullable=False),
        "matched_ticker": Column(str, nullable=False),
        "data_origin": Column(str, pa.Check.isin(["real", "historical", "synthetic", "mock"])),
    },
    strict=False,
)

PRICE_PA_SCHEMA = DataFrameSchema(
    {
        "exchange": Column(str, pa.Check.isin(["HKEX", "KRX"]), nullable=False),
        "ticker": Column(str, nullable=False),
        "open": Column(float, pa.Check.gt(0)),
        "high": Column(float, pa.Check.gt(0)),
        "low": Column(float, pa.Check.gt(0)),
        "close": Column(float, pa.Check.gt(0)),
        "volume": Column("int64", pa.Check.ge(0)),
        "data_origin": Column(str, pa.Check.isin(["real", "historical", "synthetic", "mock"])),
    },
    strict=False,
)

NEWS_PA_SCHEMA = DataFrameSchema(
    {
        "news_id": Column(str, nullable=False),
        "provider": Column(str, nullable=False),
        "url_canonical": Column(str, nullable=False),
        "matched_ticker": Column(str, nullable=False),
        "date_confidence": Column(str, pa.Check.isin(["high", "medium", "low"])),
        "data_origin": Column(str, pa.Check.isin(["real", "historical", "synthetic", "mock"])),
    },
    strict=False,
)


def write_raw_jsonl(raw_dir: Path, provider: str, run_id: str, rows: Sequence[dict]) -> tuple[Path, str]:
    """Write immutable raw API rows to JSONL once and return (path, sha256)."""
    target_dir = raw_dir / provider
    target_dir.mkdir(parents=True, exist_ok=True)
    raw_path = target_dir / f"{run_id}.jsonl"
    if raw_path.exists():
        raise FileExistsError(f"Immutable raw snapshot already exists: {raw_path}")

    hasher = hashlib.sha256()
    with raw_path.open("wb") as f:
        for row in rows:
            line = (json.dumps(row, ensure_ascii=False, default=str) + "\n").encode("utf-8")
            f.write(line)
            hasher.update(line)

    return raw_path, hasher.hexdigest()


class DuckDBStore:
    """Thread-local convenience wrapper over DuckDB + Parquet partitions."""

    def __init__(self, db_path: Path, processed_dir: Path) -> None:
        self.db_path = db_path
        self.processed_dir = processed_dir
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.conn = duckdb.connect(str(self.db_path))
        self.init_schema()

    def init_schema(self) -> None:
        migrations = [
            ("price_bars", "ohlc_clamped", "BOOL"),
            ("price_bars", "validation_flags", "TEXT"),
            ("sentiment_posts", "prob_bullish", "DOUBLE"),
            ("sentiment_posts", "prob_neutral", "DOUBLE"),
            ("sentiment_posts", "prob_bearish", "DOUBLE"),
            ("sentiment_posts", "entropy", "DOUBLE"),
            ("sentiment_posts", "calibrated_confidence", "DOUBLE"),
            ("sentiment_posts", "is_abstained", "BOOL"),
            ("sentiment_posts", "abstain_reason", "TEXT"),
            ("sentiment_posts", "text_hash", "TEXT"),
            ("sentiment_buckets", "n_abstained", "INT"),
            ("sentiment_buckets", "days_with_posts", "INT"),
            ("sentiment_buckets", "coverage_score", "DOUBLE"),
            ("sentiment_buckets", "has_truncated_source", "BOOL"),
            ("sentiment_buckets", "effective_weight_scale", "DOUBLE"),
        ]
        cur = self.conn.cursor()
        try:
            for ddl in DDL_STATEMENTS:
                cur.execute(ddl)
            for tbl, col, dtype in migrations:
                cur.execute(f"ALTER TABLE {tbl} ADD COLUMN IF NOT EXISTS {col} {dtype}")
        finally:
            cur.close()

    def close(self) -> None:
        self.conn.close()

    def _upsert_df(self, table: str, df: pd.DataFrame) -> None:
        tmp_name = f"_tmp_{table}"
        cols = ", ".join(str(c) for c in df.columns)
        cur = self.conn.cursor()
        try:
            cur.register(tmp_name, df)
            cur.execute(f"INSERT OR REPLACE INTO {table} ({cols}) SELECT {cols} FROM {tmp_name}")
            cur.unregister(tmp_name)
        finally:
            cur.close()

    def record_source_run(self, run: SourceRun) -> None:
        df = pd.DataFrame([run.model_dump(mode="python")])
        df["data_origin"] = run.data_origin.value
        self._upsert_df("source_runs", df)

    def upsert_social_posts(self, posts: Sequence[SocialPost]) -> int:
        if not posts:
            return 0
        df = pd.DataFrame([p.model_dump(mode="python") for p in posts])
        df["data_origin"] = [p.data_origin.value for p in posts]
        try:
            SOCIAL_PA_SCHEMA.validate(df)
        except pa.errors.SchemaError as exc:
            raise SchemaValidationError(f"SocialPost Pandera validation failed: {exc}") from exc

        self._upsert_df("social_posts", df)
        self._export_parquet_by_exchange("social_posts", df)
        return len(df)

    def upsert_news_items(self, items: Sequence[NewsItem]) -> int:
        if not items:
            return 0
        df = pd.DataFrame([n.model_dump(mode="python") for n in items])
        df["data_origin"] = [n.data_origin.value for n in items]
        try:
            NEWS_PA_SCHEMA.validate(df)
        except pa.errors.SchemaError as exc:
            raise SchemaValidationError(f"NewsItem Pandera validation failed: {exc}") from exc

        self._upsert_df("news_items", df)
        return len(df)

    def upsert_price_bars(self, bars: Sequence[PriceBar]) -> int:
        if not bars:
            return 0
        df = pd.DataFrame([b.model_dump(mode="python") for b in bars])
        df["data_origin"] = [b.data_origin.value for b in bars]
        df["volume"] = df["volume"].astype("int64")
        try:
            PRICE_PA_SCHEMA.validate(df)
        except pa.errors.SchemaError as exc:
            raise SchemaValidationError(f"PriceBar Pandera validation failed: {exc}") from exc

        self._upsert_df("price_bars", df)
        self._export_parquet_by_exchange("price_bars", df)
        return len(df)

    def upsert_sentiment_posts(self, results: Sequence) -> int:
        if not results:
            return 0
        df = pd.DataFrame([r.model_dump(mode="python") for r in results])
        self._upsert_df("sentiment_posts", df)
        return len(df)

    def upsert_sentiment_buckets(self, buckets: Sequence) -> int:
        if not buckets:
            return 0
        df = pd.DataFrame([b.model_dump(mode="python") for b in buckets])
        self._upsert_df("sentiment_buckets", df)
        self._export_parquet_by_exchange("sentiment_buckets", df)
        return len(df)

    def upsert_levels(self, level_sets: Sequence) -> int:
        if not level_sets:
            return 0
        rows = []
        for lv in level_sets:
            d = lv.model_dump(mode="python")
            zones = d.pop("zones", [])
            d["zones_json"] = json.dumps(zones, default=str)
            rows.append(d)
        df = pd.DataFrame(rows)
        self._upsert_df("levels", df)
        self._export_parquet_by_exchange("levels", df)
        return len(df)

    def upsert_position_signals(self, signals: Sequence) -> int:
        if not signals:
            return 0
        df = pd.DataFrame([s.model_dump(mode="python") for s in signals])
        self._upsert_df("position_signals", df)
        return len(df)

    def _export_parquet_by_exchange(self, table: str, df: pd.DataFrame) -> None:
        if "exchange" not in df.columns:
            return
        cur = self.conn.cursor()
        try:
            for ex, _ in df.groupby("exchange"):
                out_dir = self.processed_dir / table / f"exchange={ex}"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_file = str(out_dir / "data.parquet").replace("\\", "/").replace("'", "''")
                ex_val = str(ex).replace("'", "''")
                cur.execute(
                    f"COPY (SELECT * FROM {table} WHERE exchange = '{ex_val}') TO '{out_file}' (FORMAT PARQUET)"
                )
        finally:
            cur.close()

    def coverage_report(self) -> pd.DataFrame:
        """Return ticker-day social post counts and source breakdown (R-08)."""
        cur = self.conn.cursor()
        try:
            return cur.execute(
                """
                SELECT
                    exchange,
                    matched_ticker AS ticker,
                    source,
                    session_date,
                    COUNT(*) AS n_posts,
                    MIN(created_at_utc) AS earliest_utc,
                    MAX(created_at_utc) AS latest_utc,
                    SUM(CASE WHEN likes_missing THEN 1 ELSE 0 END) AS likes_missing_cnt,
                    SUM(CASE WHEN views_missing THEN 1 ELSE 0 END) AS views_missing_cnt
                FROM social_posts
                GROUP BY exchange, matched_ticker, source, session_date
                ORDER BY exchange, matched_ticker, session_date, source
                """
            ).df()
        finally:
            cur.close()

    def total_apify_cost_usd(self) -> float:
        cur = self.conn.cursor()
        try:
            rows = cur.execute(
                "SELECT COALESCE(SUM(cost_usd), 0.0) FROM source_runs WHERE provider LIKE 'apify%'"
            ).fetchall()
            return float(rows[0][0]) if rows else 0.0
        finally:
            cur.close()
