"""Offline Day-1 validation suite covering config, leakage guards, Apify/Exa normalization, and storage."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from hsp.core.config import CostGuardsConfig, load_settings
from hsp.core.errors import CostGuardError, LeakageError
from hsp.core.logging import redact
from hsp.core.time_utils import align_to_session_bucket, to_utc
from hsp.features.session_align import build_asof_session_buckets
from hsp.ingest.base import CostLedger
from hsp.ingest.market import (
    normalize_historical_actor_rows,
    normalize_krx_actor_rows,
    reconcile_price_streams,
)
from hsp.ingest.news import canonicalize_url, normalize_exa_results, parse_exa_published_date
from hsp.ingest.social import normalize_lihkg_rows, normalize_naver_rows, normalize_telegram_rows
from hsp.ingest.vetting import classify_telegram_message, score_channel_sample
from hsp.storage.duckdb_store import DuckDBStore, write_raw_jsonl
from hsp.storage.models import DataOrigin, NewsItem, PriceBar, SocialPost
from hsp.universe.registry import UniverseRegistry
from validation.data_quality import audit_and_clean_social_posts

ROOT = Path(__file__).resolve().parents[1]


def test_config_and_universe_invariants():
    settings, sources, _, _ = load_settings(ROOT)
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    assert len(registry.all_assets("HKEX")) == 5
    assert len(registry.all_assets("KRX")) == 5
    assert len({s.id for s in sources.social_sources["HKEX"]}) >= 2
    assert len({s.id for s in sources.social_sources["KRX"]}) >= 2
    assert settings.collection.lookback_days == 10
    assert sources.market_sources["HKEX"]["primary"].startswith("apify_")
    assert sources.market_sources["KRX"]["primary"].startswith("apify_")


def test_alias_resolution_and_boundary_safety():
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    assert registry.resolve_alias("Bullish on $0700.HK today!", "HKEX") == ("0700.HK", "cashtag")
    assert registry.resolve_alias("騰訊控股 looks strong", "HKEX") == ("0700.HK", "alias")
    assert registry.resolve_alias("삼성전자 실적 기대", "KRX") == ("005930.KS", "alias")
    assert registry.resolve_alias("Market volume was 17000 units", "HKEX") is None
    # Contextual disambiguation guards
    assert registry.resolve_alias("삼성바이오로직스 주가 급등", "KRX") is None
    assert registry.resolve_alias("카카오뱅크 목표가 상향", "KRX") is None
    assert registry.resolve_alias("현대모비스 실적 호조", "KRX") is None
    assert registry.resolve_alias("小米手環 銷量", "HKEX") is None
    assert registry.resolve_alias("QQQ ETF 創新高", "HKEX") is None
    # Multi-ticker extraction in LIHKG megathread replies + Cantonese slang
    multi = registry.resolve_aliases("騰訊 0700 同 小米 1810 今日都升", "HKEX")
    assert {t for t, _ in multi} == {"0700.HK", "1810.HK"}
    canto = registry.resolve_aliases("外賣仔7% 巴巴6% 700升3% 阿里雲平頭哥晶片", "HKEX")
    assert {t for t, _ in canto} == {"3690.HK", "9988.HK", "0700.HK"}


def test_utc_rejects_naive_and_aligns_sessions():
    with pytest.raises(LeakageError):
        to_utc("2026-12-01 10:00:00")

    d1, _ = align_to_session_bucket(datetime(2026, 12, 1, 7, 30, tzinfo=UTC), "XHKG")
    d2, _ = align_to_session_bucket(datetime(2026, 12, 1, 9, 0, tzinfo=UTC), "XHKG")
    assert d1 == date(2026, 12, 1)
    assert d2 == date(2026, 12, 2)


def test_secret_redaction():
    secret = "apify_api_SuperSecretToken123456"
    assert secret not in redact(f"Failed calling with {secret}", [secret])


def test_cost_guard_blocks_overspend():
    ledger = CostLedger(guards=CostGuardsConfig(apify_total_max_usd=10.0, lihkg_total_max_usd=3.0))
    ledger.record_apify_spend("lihkg", 2.5)
    with pytest.raises(CostGuardError):
        ledger.check_apify_budget("lihkg", projected_usd=1.0)


def test_lihkg_and_naver_normalization_and_alert_filter():
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    hk_asset = registry.get_asset("0700.HK")
    kr_asset = registry.get_asset("005930.KS")

    lihkg_rows = [
        {
            "thread_id": "999111",
            "title": "0700 discussion",
            "own_text": "Tencent cloud growth looks solid",
            "quoted_text": "Old quoted rumor",
            "author": "hk_trader_1",
            "like_count": 14,
            "dislike_count": 2,
            "reply_count": 5,
            "created_at": "2026-12-02T05:00:00+08:00",
            "thread_url": "https://lihkg.com/thread/999111",
        }
    ]
    hk_posts = normalize_lihkg_rows(lihkg_rows, hk_asset, "run1", "keyword", "salt", DataOrigin.MOCK)
    assert len(hk_posts) == 1
    assert hk_posts[0].reposts_missing is True
    assert hk_posts[0].views_missing is True
    assert hk_posts[0].followers_missing is True
    assert hk_posts[0].text_clean == "Tencent cloud growth looks solid"
    assert hk_posts[0].author_hash != "hk_trader_1"

    naver_rows = [
        {
            "postId": "101",
            "title": "Price Alert",
            "text": "Auto alert",
            "postType": "itemNewsPrice",
            "writtenAt": "2026-12-02T14:00:00+09:00",
        },
        {
            "postId": "102",
            "title": "삼전 반등",
            "text": "HBM 수요 증가",
            "postType": "normal",
            "writtenAt": "2026-12-02T14:15:00+09:00",
            "views": 420,
            "likes": 12,
            "dislikes": 1,
            "isHolderVerified": True,
            "authorProfileId": "kr_user_88",
        },
    ]
    kr_posts = normalize_naver_rows(naver_rows, kr_asset, "run2", "salt", True, DataOrigin.MOCK)
    assert len(kr_posts) == 1
    assert kr_posts[0].matched_via == "board"
    assert kr_posts[0].holder_verified is True
    assert kr_posts[0].views == 420


def test_telegram_normalization_rounded_views():
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    rows = [
        {"type": "channel", "channel": "clsvip", "subscribers": 41213},
        {
            "type": "post",
            "postId": "55",
            "channel": "clsvip",
            "text": "小米 $1810.HK EV deliveries up sharply",
            "date": "2026-12-02T03:00:00Z",
            "views": 15200,
            "viewsText": "15.2K",
            "reactionsTotal": 80,
            "commentCount": 5,
            "isForwarded": False,
        },
    ]
    posts = normalize_telegram_rows(rows, "HKEX", registry, "run3", "salt", DataOrigin.MOCK)
    assert len(posts) == 1
    assert posts[0].matched_ticker == "1810.HK"
    assert posts[0].views == 15200
    assert posts[0].views_is_rounded is True
    assert posts[0].likes == 80
    assert posts[0].replies == 5
    assert posts[0].author_followers == 41213
    assert posts[0].reposts_missing is True

    # Multi-ticker Telegram message must credit both tickers
    multi_rows = [
        {
            "type": "post",
            "postId": "56",
            "channel": "clsvip",
            "text": "消息称腾讯与阿里云芯片采购转向国产方案",
            "date": "2026-12-03T01:07:46Z",
            "views": 5000,
        }
    ]
    multi_posts = normalize_telegram_rows(multi_rows, "HKEX", registry, "run4", "salt", DataOrigin.MOCK)
    assert {p.matched_ticker for p in multi_posts} == {"0700.HK", "9988.HK"}


def test_exa_date_confidence_and_url_dedup():
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    asset = registry.get_asset("0700.HK")
    retrieved = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)

    _, prec1, conf1, avail1 = parse_exa_published_date("2026-12-02T00:00:00.000Z", retrieved)
    assert prec1 == "date_only"
    assert conf1 == "low"
    assert avail1 == retrieved

    canon, dom = canonicalize_url("https://www.reuters.com/markets/test-news/?utm_source=x")
    assert canon == "https://reuters.com/markets/test-news"
    assert dom == "reuters.com"

    raw = [
        {"url": "https://www.reuters.com/a/?utm_source=1", "title": "T1", "published_date": "2026-12-02T04:10:00Z"},
        {"url": "https://reuters.com/a", "title": "T1 Dup", "published_date": "2026-12-02T04:10:00Z"},
    ]
    items = normalize_exa_results(raw, asset, "exa1", retrieved, DataOrigin.MOCK)
    assert len(items) == 1
    assert items[0].date_confidence == "high"


def test_apify_market_normalization_reconciliation_and_duckdb(tmp_path: Path):
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    hk_asset = registry.get_asset("0700.HK")
    kr_asset = registry.get_asset("005930.KS")

    hist_rows = [
        {
            "symbol": "0700.HK",
            "bars": [
                {"date": "2026-12-01", "open": 400.0, "high": 410.0, "low": 398.0, "close": 405.0, "adj_close": 405.0, "volume": 15000000}
            ],
        }
    ]
    hk_bars = normalize_historical_actor_rows(hist_rows, hk_asset, data_origin=DataOrigin.MOCK)
    assert len(hk_bars) == 1
    assert hk_bars[0].source == "apify_historical_prices"
    assert hk_bars[0].ts_utc == datetime(2026, 12, 1, 8, 0, tzinfo=UTC)

    krx_rows = [
        {"ticker": "005930", "date": "2026-12-01", "open": 55000, "high": 56000, "low": 54500, "close": 55500, "volume": 1000000},
        {"ticker": "000660", "date": "2026-12-01", "open": 100000, "high": 102000, "low": 99000, "close": 101000, "volume": 500000},
    ]
    kr_bars_primary = normalize_krx_actor_rows(krx_rows, kr_asset, data_origin=DataOrigin.MOCK)
    assert len(kr_bars_primary) == 1  # Filters strictly to asset.code 005930
    kr_bars_secondary = [kr_bars_primary[0].model_copy(update={"source": "apify_historical_prices", "close": 55550.0})]
    rec = reconcile_price_streams(kr_bars_primary, kr_bars_secondary)
    assert rec["passed"] is True

    raw_path, sha = write_raw_jsonl(tmp_path / "raw", "mock", "r1", [{"a": 1}])
    assert raw_path.exists() and len(sha) == 64

    store = DuckDBStore(tmp_path / "test.duckdb", tmp_path / "processed")
    try:
        assert store.total_apify_cost_usd() == 0.0
        assert store.upsert_price_bars(kr_bars_primary) == 1
        assert (tmp_path / "processed" / "price_bars" / "exchange=KRX" / "data.parquet").exists()
    finally:
        store.close()


def test_telegram_channel_vetting_rubric():
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    recent_iso = datetime.now(tz=UTC).isoformat()
    good_rows = [
        {"text": "삼성전자 HBM3E 실적 전망 상승 기대 매수 의견", "date": recent_iso, "views": 1200},
        {"text": "SK하이닉스 목표가 상향 반도체 업황 반등", "date": recent_iso, "views": 950},
        {"text": "네이버 AI 검색 실적 성장 전망 긍정적", "date": recent_iso, "views": 800},
    ]
    res_good = score_channel_sample(
        handle="yeouido_lab",
        name="Yeouido Lab",
        exchange="KRX",
        category="market_analysis",
        rows=good_rows,
        registry=registry,
    )
    assert res_good.accessible is True
    assert res_good.total_score_100 >= 70.0
    assert res_good.verdict == "VETTED"
    assert set(res_good.matched_tickers) == {"005930.KS", "000660.KS", "035420.KS"}

    res_incompat = score_channel_sample(
        handle="RkMO7Fg9LPZeBAeFdB2wfA",
        name="Invite Group",
        exchange="HKEX",
        category="investor_discussion",
        rows=[],
        registry=registry,
    )
    assert res_incompat.accessible is False
    assert res_incompat.verdict == "INCOMPATIBLE"
    assert res_incompat.total_score_100 == 0.0
    assert classify_telegram_message("리딩방 무료상담 가입 http://a.com http://b.com") == "promotional_spam"
    assert classify_telegram_message("삼성전자 목표가 상향 매수 의견") == "investor_discussion"
    # HKEX research/news channels must never be labeled as retail investor discussion
    assert classify_telegram_message("腾讯混元模型发布 机构看好", channel_role="research_news") == "research_news"
    assert classify_telegram_message("比亚迪竞争加剧 目标价上调", channel_role="news") == "financial_news"


def test_lihkg_megathread_body_extraction():
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    rows = [
        {
            "reply_id": "88001",
            "thread_id": "4189000",
            "title": "港股認真討論區",
            "own_text": "騰訊 0700 同 美團 3690 成交好勁",
            "like_count": 5,
            "dislike_count": 0,
            "created_at": "2026-12-07T11:00:00+08:00",
            "thread_url": "https://lihkg.com/thread/4189000",
        }
    ]
    posts = normalize_lihkg_rows(rows, asset=None, run_id="r_mega", matched_via="alias", salt="s", data_origin=DataOrigin.MOCK, registry=registry)
    assert {p.matched_ticker for p in posts} == {"0700.HK", "3690.HK"}
    assert len({p.post_id for p in posts}) == 2


def test_data_quality_quarantine_and_truncation_invariance(tmp_path: Path):
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    store = DuckDBStore(tmp_path / "dq.duckdb", tmp_path / "processed")
    try:
        base_ts = datetime(2026, 12, 7, 5, 0, tzinfo=UTC)
        future_ts = datetime(2099, 1, 1, 0, 0, tzinfo=UTC)
        posts = [
            SocialPost(
                post_id="p1",
                source="lihkg",
                exchange="HKEX",
                run_id="r1",
                native_id="1",
                matched_ticker="0700.HK",
                matched_via="alias",
                text_raw="Tencent cloud earnings look strong",
                text_clean="Tencent cloud earnings look strong",
                created_at_utc=base_ts,
                created_at_local=base_ts.replace(tzinfo=None),
                available_at_utc=base_ts,
                first_seen_at_utc=base_ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=base_ts,
                author_hash="a1",
                data_origin=DataOrigin.MOCK,
            ),
            # Exact duplicate of p1
            SocialPost(
                post_id="p2",
                source="lihkg",
                exchange="HKEX",
                run_id="r1",
                native_id="2",
                matched_ticker="0700.HK",
                matched_via="alias",
                text_raw="Tencent cloud earnings look strong!",
                text_clean="Tencent cloud earnings look strong!",
                created_at_utc=base_ts.replace(hour=6),
                created_at_local=base_ts.replace(tzinfo=None),
                available_at_utc=base_ts.replace(hour=6),
                first_seen_at_utc=base_ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=base_ts,
                author_hash="a2",
                data_origin=DataOrigin.MOCK,
            ),
            # Future timestamp + spam post
            SocialPost(
                post_id="p3",
                source="telegram",
                exchange="KRX",
                run_id="r2",
                native_id="3",
                matched_ticker="005930.KS",
                matched_via="alias",
                text_raw="리딩방 무료상담 http://a.com http://b.com",
                text_clean="리딩방 무료상담 http://a.com http://b.com",
                created_at_utc=future_ts,
                created_at_local=future_ts.replace(tzinfo=None),
                available_at_utc=future_ts,
                first_seen_at_utc=base_ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=base_ts,
                author_hash="a3",
                data_origin=DataOrigin.MOCK,
            ),
        ]
        store.upsert_social_posts(posts)
        summary = audit_and_clean_social_posts(store, registry, ref_now=datetime(2026, 12, 8, 0, 0, tzinfo=UTC))
        assert summary.duplicate_rows == 1
        assert summary.spam_rows >= 1
        assert summary.rejection_counts["FUTURE_TIMESTAMP"] == 1
        assert summary.valid_unique_rows == 1

        # Truncation invariance + no neutral sentiment imputation on missing days
        buckets = build_asof_session_buckets(
            store, registry, cutoff_utc=datetime(2026, 12, 7, 8, 0, tzinfo=UTC),
            channels_config_path=ROOT / "config" / "telegram_channels.yaml",
        )
        assert len(buckets) == 1
        assert buckets[0].ticker == "0700.HK"
        assert buckets[0].n_social_valid == 1
        assert buckets[0].has_retail_social is True
        assert buckets[0].retail_sentiment_missing is False

        # Institutional HKEX Telegram research channel must NOT flip has_retail_social=True or impute 0.0
        store.upsert_social_posts([
            SocialPost(
                post_id="p_clsvip",
                source="telegram",
                exchange="HKEX",
                run_id="r3",
                native_id="clsvip:999",
                matched_ticker="9988.HK",
                matched_via="alias",
                text_raw="阿里云超节点发布 机构看好",
                text_clean="阿里云超节点发布 机构看好",
                created_at_utc=base_ts,
                created_at_local=base_ts.replace(tzinfo=None),
                available_at_utc=base_ts,
                first_seen_at_utc=base_ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=base_ts,
                author_hash="a4",
                data_origin=DataOrigin.MOCK,
            )
        ])
        b2 = [
            b for b in build_asof_session_buckets(
                store, registry, cutoff_utc=datetime(2026, 12, 7, 8, 0, tzinfo=UTC),
                channels_config_path=ROOT / "config" / "telegram_channels.yaml",
            ) if b.ticker == "9988.HK"
        ][0]
        assert b2.n_telegram_discussion == 0
        assert b2.n_telegram_research_news == 1
        assert b2.has_retail_social is False
        assert b2.retail_sentiment_missing is True
        assert b2.retail_sentiment_score is None
    finally:
        store.close()
