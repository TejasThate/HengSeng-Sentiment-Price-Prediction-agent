"""Offline Day-1 validation suite covering config, leakage guards, Apify/Exa normalization, and storage."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import pytest

from hsp.core.config import CostGuardsConfig, load_settings
from hsp.core.errors import CostGuardError, LeakageError
from hsp.core.logging import redact
from hsp.core.time_utils import align_to_session_bucket, to_utc
from hsp.ingest.base import CostLedger
from hsp.ingest.market import (
    normalize_historical_actor_rows,
    normalize_krx_actor_rows,
    reconcile_price_streams,
)
from hsp.ingest.news import canonicalize_url, normalize_exa_results, parse_exa_published_date
from hsp.ingest.social import normalize_lihkg_rows, normalize_naver_rows, normalize_telegram_rows
from hsp.ingest.vetting import score_channel_sample
from hsp.storage.duckdb_store import DuckDBStore, write_raw_jsonl
from hsp.storage.models import DataOrigin, PriceBar
from hsp.universe.registry import UniverseRegistry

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
