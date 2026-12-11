"""Offline Stage 3/4 tests: HF router, purged walk-forward, DM-HLN, conformal ledger, and HTML reports."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from hsp.core.errors import ConfigError
from hsp.eval import (
    block_bootstrap_ci,
    conformal_coverage_check,
    diebold_mariano_hln,
    directional_accuracy_and_binom,
    r2_oos,
)
from hsp.features.indicators import build_asof_feature_matrix
from hsp.levels import compute_level_set, compute_position_signal
from hsp.models import (
    predict_next_session,
    purged_walk_forward_splits,
    run_purged_walk_forward,
    score_realized_predictions,
    verify_ledger_chain,
)
from hsp.reports import build_exchange_rows, generate_visual_reports
from hsp.sentiment import HybridLocalTransformerClassifier, detect_script_route
from hsp.storage.duckdb_store import DuckDBStore
from hsp.storage.models import DataOrigin, PriceBar, SocialPost
from hsp.universe.registry import UniverseRegistry

ROOT = Path(__file__).resolve().parents[1]


def _synthetic_panel(registry: UniverseRegistry, n_days: int = 330) -> list[PriceBar]:
    rng = np.random.default_rng(42)
    bars: list[PriceBar] = []
    start = date(2025, 1, 1)
    d = start
    sess_dates = []
    while len(sess_dates) < n_days:
        if d.weekday() < 5:
            sess_dates.append(d)
        d += timedelta(days=1)

    for asset in registry.all_assets():
        px = 100.0 if asset.exchange == "HKEX" else 50000.0
        for d_s in sess_dates:
            ret = float(rng.normal(0.0003, 0.015))
            px = max(10.0, px * np.exp(ret))
            ts = datetime(d_s.year, d_s.month, d_s.day, 8, 0, tzinfo=UTC)
            bars.append(
                PriceBar(
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    asset_name=asset.asset_name,
                    bar_interval="1d",
                    ts_utc=ts,
                    session_date=d_s,
                    open=round(px * 0.995, 4),
                    high=round(px * 1.012, 4),
                    low=round(px * 0.988, 4),
                    close=round(px, 4),
                    adj_close=round(px, 4),
                    volume=int(rng.integers(500_000, 2_000_000)),
                    currency=asset.currency,
                    source="apify_historical_prices",
                    fetched_at_utc=ts,
                    data_origin=DataOrigin.SYNTHETIC,
                )
            )
    return bars


def test_hf_hybrid_routing_and_disk_cache(tmp_path: Path):
    assert detect_script_route("삼성전자 실적 상승 기대") == "kr"
    assert detect_script_route("騰訊業績超預期") == "zh"
    assert detect_script_route("Tencent cloud revenue beats") == "en"

    clf = HybridLocalTransformerClassifier(cache_path=tmp_path / "hf_cache.jsonl")
    mock_en = MagicMock()
    mock_en.model_id = "ProsusAI/finbert"
    mock_en.classify_batch.side_effect = lambda items, backend_label=None: [
        __import__("hsp.sentiment.models", fromlist=["SentimentResult"]).SentimentResult(
            post_id=it[0],
            ticker=it[1],
            backend=backend_label or "hf_hybrid",
            model_version="ProsusAI/finbert",
            prompt_version="hf-v1",
            stance="bullish",
            score=0.82,
            confidence=0.91,
            relevance=it[4],
            created_at_utc=it[3],
        )
        for it in items
    ]
    clf._models["en"] = mock_en

    ts = datetime(2026, 12, 5, 4, 0, tzinfo=UTC)
    res1 = clf.classify_batch([("p1", "0700.HK", "Tencent beats expectations", ts, 0.9)])
    assert len(res1) == 1 and res1[0].stance == "bullish"
    assert mock_en.classify_batch.call_count == 1

    # Reload from disk cache -> 0 new inference calls
    clf2 = HybridLocalTransformerClassifier(cache_path=tmp_path / "hf_cache.jsonl")
    clf2._models["en"] = mock_en
    res2 = clf2.classify_batch([("p2", "0700.HK", "Tencent beats expectations", ts, 0.9)])
    assert len(res2) == 1 and res2[0].score == 0.82
    assert mock_en.classify_batch.call_count == 1


def test_eval_metrics_and_dm_hln():
    yt = np.array([0.01, -0.02, 0.015, -0.01, 0.02, 0.012, -0.008, 0.011])
    perfect_sign = yt * 0.9
    bad_bench = -yt * 0.5
    assert r2_oos(yt, perfect_sign, bad_bench) > 0.9
    acc, pval, n = directional_accuracy_and_binom(yt, perfect_sign)
    assert acc == 1.0 and n == 8 and pval < 0.01
    dm = diebold_mariano_hln(yt, perfect_sign, bad_bench)
    assert dm["dm_stat"] > 0 and dm["p_value"] < 0.05
    lo, hi = block_bootstrap_ci((yt - perfect_sign) ** 2, n_boot=100, block_len=3, seed=42)
    assert 0.0 <= lo <= hi
    assert conformal_coverage_check(yt, yt - 0.005, yt + 0.005) == 1.0


def test_purged_walk_forward_conformal_ledger_and_reports(tmp_path: Path):
    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    store = DuckDBStore(tmp_path / "m.duckdb", tmp_path / "processed")
    try:
        bars = _synthetic_panel(registry, n_days=320)
        # Keep the last session out first so we can score realized outcomes afterward
        max_d = max(b.session_date for b in bars)
        store.upsert_price_bars([b for b in bars if b.session_date < max_d])

        feat = build_asof_feature_matrix(store, registry, sr_tail_rows=10, export_parquet=False)
        splits = purged_walk_forward_splits(feat["session_date"], min_train_dates=252, test_window_dates=21, embargo_dates=1)
        assert len(splits) >= 2
        # Verify strict embargo between train max date and test min date
        for tr_i, te_i in splits:
            assert feat.iloc[tr_i]["session_date"].max() < feat.iloc[te_i]["session_date"].min()

        wf = run_purged_walk_forward(feat, min_train_dates=252, test_window_dates=21, embargo_dates=1)
        assert wf["status"] == "OK" and wf["oos_obs"] > 100
        models = {r["model"] for r in wf["scorecard"]}
        assert {"ZeroReturn", "HistoricalMean", "AR1", "PriceCore_Ridge", "PriceCore_RandomForest"}.issubset(models)

        # Populate levels & position_signals + social mention sort test
        ts_s = datetime(2026, 3, 1, 5, 0, tzinfo=UTC)
        store.upsert_social_posts(
            [
                SocialPost(
                    post_id=f"sp_{i}",
                    source="lihkg",
                    exchange="HKEX",
                    run_id="r",
                    native_id=str(i),
                    matched_ticker="9988.HK" if i < 3 else "0700.HK",
                    matched_via="alias",
                    text_raw="阿里巴巴看好" if i < 3 else "騰訊觀望",
                    text_clean="阿里巴巴看好" if i < 3 else "騰訊觀望",
                    created_at_utc=ts_s,
                    created_at_local=ts_s.replace(tzinfo=None),
                    available_at_utc=ts_s,
                    first_seen_at_utc=ts_s,
                    session_date=max_d - timedelta(days=2),
                    engagement_snapshot_utc=ts_s,
                    author_hash=f"a{i}",
                    data_origin=DataOrigin.MOCK,
                )
                for i in range(4)
            ]
        )

        # Provenance gate must refuse synthetic/mock predictions unless allow_mock=True
        ledger_path = tmp_path / "prediction_ledger.jsonl"
        with pytest.raises(ConfigError):
            predict_next_session(store, registry, feat, wf, ledger_path=ledger_path, allow_mock=False)

        recs = predict_next_session(store, registry, feat, wf, ledger_path=ledger_path, allow_mock=True)
        assert len(recs) == 10
        assert all(r.status == "OK" and r.lo_80 <= r.pred_price <= r.hi_80 for r in recs)
        ok_chain, cnt = verify_ledger_chain(ledger_path)
        assert ok_chain is True and cnt == 10

        # Tampering detection on SHA-256 ledger
        tampered_path = tmp_path / "tampered.jsonl"
        lines = ledger_path.read_text(encoding="utf-8").splitlines()
        obj = json.loads(lines[0])
        obj["pred_price"] = 999999.0
        lines[0] = json.dumps(obj)
        tampered_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert verify_ledger_chain(tampered_path)[0] is False

        # Save levels for report rendering
        bars_df = pd.DataFrame([b.model_dump(mode="python") for b in bars if b.session_date < max_d])
        lvs = []
        sigs = []
        for a in registry.all_assets():
            lv = compute_level_set(bars_df[bars_df["ticker"] == a.ticker], a.ticker, a.exchange)
            lvs.append(lv)
            sigs.append(compute_position_signal(lv))
        store.upsert_levels(lvs)
        store.upsert_position_signals(sigs)

        # Realized outcome scoring when final bar arrives
        store.upsert_price_bars([b for b in bars if b.session_date == max_d])
        scored = score_realized_predictions(store)
        assert scored["realised_close"].notna().sum() == 10

        # Exchange sort order & non-real banner assertion (R-18, N-02)
        hk_rows = build_exchange_rows(store, registry, exchange="HKEX")
        assert hk_rows[0]["ticker"] == "9988.HK" and hk_rows[0]["n_social_mentions"] == 3
        assert hk_rows[1]["ticker"] == "0700.HK" and hk_rows[1]["n_social_mentions"] == 1

        out_paths = generate_visual_reports(store, registry, tmp_path / "rep", wf_result=wf)
        assert (tmp_path / "rep" / "report_HKEX.html").exists()
        assert (tmp_path / "rep" / "report_KRX.html").exists()
        assert "NON-REAL" in out_paths["HKEX"].read_text(encoding="utf-8").upper()
    finally:
        store.close()


def test_post_position_extraction_and_negation():
    from hsp.sentiment import extract_post_position, stance_to_position, summarize_ticker_positions

    assert extract_post_position("I'm long 0700.HK and added shares today") == "long"
    assert extract_post_position("Not buying yet, staying cautious") == "none"
    assert extract_post_position("삼성전자 추가 매수 홀딩 중입니다") == "long"
    assert extract_post_position("沽空比亞迪，已清倉離場") == "short"
    assert extract_post_position("唔會買入，觀望") == "none"
    assert stance_to_position("LONG_BIAS") == "long"
    assert stance_to_position("SHORT_BIAS") == "short"
    assert stance_to_position("FLAT") == "none"

    agg = summarize_ticker_positions(["I'm long Tencent", "買入騰訊", "Watchlist only"])
    assert agg["position"] == "long" and agg["n_long"] == 2 and agg["n_short"] == 0


def test_finalized_bar_gate_blocks_intraday_and_writes_realized_checks(tmp_path: Path):
    from hsp.models import PredictionRecord, is_bar_finalized
    from hsp.models.forecasting import _append_hash_chained_ledger

    ok_early, rsn_early = is_bar_finalized(
        "HKEX",
        date(2026, 12, 8),
        datetime(2026, 12, 8, 7, 0, tzinfo=UTC),  # before 08:00 close
        data_origin="real",
        now_dt=datetime(2026, 12, 8, 12, 0, tzinfo=UTC),
    )
    assert ok_early is False and "INTRADAY_PARTIAL_BAR" in rsn_early

    ok_open, rsn_open = is_bar_finalized(
        "KRX",
        date(2026, 12, 8),
        datetime(2026, 12, 8, 7, 0, tzinfo=UTC),
        data_origin="real",
        now_dt=datetime(2026, 12, 8, 5, 0, tzinfo=UTC),  # before 06:30 close
    )
    assert ok_open is False and "SESSION_NOT_FINALIZED_YET" in rsn_open

    ok_final, rsn_final = is_bar_finalized(
        "KRX",
        date(2026, 12, 8),
        datetime(2026, 12, 8, 7, 5, tzinfo=UTC),  # after 06:50 cutoff
        data_origin="real",
        now_dt=datetime(2026, 12, 8, 7, 10, tzinfo=UTC),
    )
    assert ok_final is True and rsn_final == "FINAL"

    registry = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    asset = registry.get_asset("0700.HK")
    store = DuckDBStore(tmp_path / "chk.duckdb", tmp_path / "p")
    try:
        ledger_p = tmp_path / "prediction_ledger.jsonl"
        checks_p = tmp_path / "realized_checks.jsonl"
        rec = PredictionRecord(
            pred_id="p_hk_1",
            exchange="HKEX",
            ticker="0700.HK",
            asof_utc=datetime(2026, 12, 7, 8, 0, tzinfo=UTC),
            target_session=date(2026, 12, 8),
            last_close=340.0,
            pred_logret=0.005,
            pred_price=341.7043,
            lo_80=330.0,
            hi_80=350.0,
            lo_90=325.0,
            hi_90=355.0,
            p_up=0.55,
            model_id="Hybrid_v1",
            feature_hash="abc",
            status="OK",
            data_origin=DataOrigin.REAL,
        )
        cur = store.conn.cursor()
        df_p = pd.DataFrame([rec.model_dump(mode="python")])
        df_p["data_origin"] = ["real"]
        cur.register("_tp", df_p)
        cur.execute("INSERT INTO predictions SELECT * FROM _tp")
        cur.unregister("_tp")
        cur.close()
        _append_hash_chained_ledger(ledger_p, [rec])
        orig_ledger_bytes = ledger_p.read_bytes()

        # Insert a finalized real bar at 08:30 UTC (> 08:20 UTC cutoff)
        store.upsert_price_bars(
            [
                PriceBar(
                    exchange="HKEX",
                    ticker="0700.HK",
                    asset_name=asset.asset_name,
                    bar_interval="1d",
                    ts_utc=datetime(2026, 12, 8, 8, 0, tzinfo=UTC),
                    session_date=date(2026, 12, 8),
                    open=340.0,
                    high=345.0,
                    low=339.0,
                    close=344.0,
                    adj_close=344.0,
                    volume=1_000_000,
                    currency="HKD",
                    source="apify_historical_prices",
                    fetched_at_utc=datetime(2026, 12, 8, 8, 30, tzinfo=UTC),
                    data_origin=DataOrigin.REAL,
                )
            ]
        )
        res = score_realized_predictions(
            store,
            ledger_path=ledger_p,
            checks_path=checks_p,
            now_dt=datetime(2026, 12, 8, 9, 0, tzinfo=UTC),
        )
        assert len(res) == 1 and res.iloc[0]["check_status"] == "FINAL_SCORED"
        assert bool(res.iloc[0]["direction_hit"]) is True
        assert bool(res.iloc[0]["in_80_band"]) is True
        # Original ledger must be byte-for-byte untouched & checks ledger hash-verified
        assert ledger_p.read_bytes() == orig_ledger_bytes
        ok_chk, n_chk = verify_ledger_chain(checks_p)
        assert ok_chk is True and n_chk == 1
    finally:
        store.close()


def test_blind_gold_sample_and_per_lang_eval(tmp_path: Path):
    from hsp.sentiment import SentimentResult, evaluate_sentiment_predictions, sample_blind_gold_set

    store = DuckDBStore(tmp_path / "g.duckdb", tmp_path / "p")
    try:
        ts = datetime(2026, 12, 5, 4, 0, tzinfo=UTC)
        posts = [
            SocialPost(
                post_id=f"g_kr_{i}",
                source="naver",
                exchange="KRX",
                run_id="r",
                native_id=str(i),
                matched_ticker="005930.KS",
                matched_via="alias",
                text_raw="삼성전자 실적 상승",
                text_clean="삼성전자 실적 상승",
                created_at_utc=ts,
                created_at_local=ts.replace(tzinfo=None),
                available_at_utc=ts,
                first_seen_at_utc=ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=ts,
                author_hash=f"ak{i}",
                data_origin=DataOrigin.MOCK,
            )
            for i in range(4)
        ] + [
            SocialPost(
                post_id=f"g_zh_{i}",
                source="lihkg",
                exchange="HKEX",
                run_id="r",
                native_id=f"z{i}",
                matched_ticker="0700.HK",
                matched_via="alias",
                text_raw="騰訊盈利大升",
                text_clean="騰訊盈利大升",
                created_at_utc=ts,
                created_at_local=ts.replace(tzinfo=None),
                available_at_utc=ts,
                first_seen_at_utc=ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=ts,
                author_hash=f"az{i}",
                data_origin=DataOrigin.MOCK,
            )
            for i in range(4)
        ]
        store.upsert_social_posts(posts)
        out_csv = tmp_path / "blind.csv"
        bdf = sample_blind_gold_set(store, out_csv, n_per_lang=3, seed=42)
        assert not bdf.empty
        assert "stance" not in bdf.columns and "score" not in bdf.columns

        bdf["gold_stance"] = ["bullish" if i % 2 == 0 else "bearish" for i in range(len(bdf))]
        preds = pd.DataFrame(
            [
                {
                    "post_id": r["post_id"],
                    "ticker": r["matched_ticker"],
                    "backend": "hf_hybrid",
                    "stance": r["gold_stance"],
                }
                for _, r in bdf.iterrows()
            ]
        )
        metrics = evaluate_sentiment_predictions(bdf, preds)
        assert metrics["accuracy"] == 1.0
        assert "kr" in metrics["by_language"] and "zh" in metrics["by_language"]
        assert metrics["accuracy_ci95_hi"] <= 1.0
    finally:
        store.close()


def test_zh_slang_rescue_and_v2_ensemble_features(tmp_path: Path):
    from hsp.models.forecasting import CORE_FEATURE_COLS
    from hsp.sentiment.models import SentimentResult

    # ZH transformer returning `neutral` on strong Cantonese slang gets rescued by lexicon
    clf = HybridLocalTransformerClassifier(cache_path=tmp_path / "hf_v2_cache.jsonl")
    mock_zh = MagicMock()
    mock_zh.model_id = "hw2942/test"
    ts = datetime(2026, 12, 5, 4, 0, tzinfo=UTC)
    mock_zh.classify_batch.side_effect = lambda items, backend_label=None: [
        SentimentResult(
            post_id=it[0],
            ticker=it[1],
            backend="hf_hybrid",
            model_version="hw2942/test",
            prompt_version="hf-v1",
            stance="neutral",
            score=0.0,
            confidence=0.55,
            relevance=it[4],
            created_at_utc=it[3],
        )
        for it in items
    ]
    clf._models["zh"] = mock_zh
    res = clf.classify_batch([("p_zh", "9988.HK", "我都加倉加倉買入看好騰訊大升", ts, 0.9)])
    assert res[0].stance == "bullish" and res[0].prompt_version == "hf-v2+zh-lex"

    # v2 feature space builds cleanly on synthetic panel
    reg = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    store = DuckDBStore(tmp_path / "v2.duckdb", tmp_path / "p2")
    try:
        store.upsert_price_bars(_synthetic_panel(reg, n_days=120))
        feat = build_asof_feature_matrix(store, reg, sr_tail_rows=5, export_parquet=False)
        for col in CORE_FEATURE_COLS:
            assert col in feat.columns
        assert feat["retail_sentiment_missing"].all()
        assert feat["retail_pos_net"].isna().all()
        assert feat["retail_s_mom_1d"].isna().all()
    finally:
        store.close()


def test_p0_p2_gold_uniqueness_url_safety_abstention_panel_eval_and_manifest(tmp_path: Path):
    from hsp.eval import (
        benjamini_hochberg_fdr,
        date_clustered_directional_test,
        date_clustered_dm_hln,
    )
    from hsp.ingest.market import normalize_historical_actor_rows
    from hsp.models.forecasting import evaluate_sentiment_ablation
    from hsp.reports import generate_run_manifest
    from hsp.sentiment import (
        SentimentResult,
        aggregate_sentiment_buckets,
        classify_lexicon,
        evaluate_sentiment_predictions,
        export_versioned_public_gold,
    )
    from validation.data_quality import run_full_quality_audit

    reg = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    # 1. URL-domain matching bug fix: premium.naver.com link without NAVER stock mention must NOT match 035420.KS
    hits = reg.resolve_aliases("하이젠알앤엠 데이터센터 로봇 수주 https://contents.premium.naver.com/test/123", "KRX")
    assert all(tk != "035420.KS" for tk, _ in hits)

    # 2. Gold evaluator must fail fast on duplicate keys and return confusion matrix / per-class / calibration
    gold_df = pd.DataFrame(
        [
            {"post_id": "p1", "matched_ticker": "005930.KS", "gold_stance": "bullish", "lang_bucket": "kr", "source": "naver"},
            {"post_id": "p2", "matched_ticker": "005930.KS", "gold_stance": "bearish", "lang_bucket": "kr", "source": "naver"},
            {"post_id": "p3", "matched_ticker": "0700.HK", "gold_stance": "neutral", "lang_bucket": "zh", "source": "lihkg"},
        ]
    )
    pred_df = pd.DataFrame(
        [
            {"post_id": "p1", "ticker": "005930.KS", "backend": "hf_hybrid", "stance": "bullish", "prob_bullish": 0.75, "prob_neutral": 0.15, "prob_bearish": 0.10, "is_abstained": False},
            {"post_id": "p2", "ticker": "005930.KS", "backend": "hf_hybrid", "stance": "bearish", "prob_bullish": 0.10, "prob_neutral": 0.20, "prob_bearish": 0.70, "is_abstained": False},
            {"post_id": "p3", "ticker": "0700.HK", "backend": "hf_hybrid", "stance": "neutral", "prob_bullish": 0.20, "prob_neutral": 0.60, "prob_bearish": 0.20, "is_abstained": True},
        ]
    )
    ev = evaluate_sentiment_predictions(gold_df, pred_df, strict_complete=True)
    assert ev["accuracy"] == 1.0 and ev["coverage_rate"] == round(2 / 3, 4)
    assert ev["calibration"]["ece_10bin"] >= 0.0
    assert ev["confusion_matrix"]["bullish"]["bullish"] == 1

    dup_gold = pd.concat([gold_df, gold_df.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_sentiment_predictions(dup_gold, pred_df)
    dup_pred = pd.concat([pred_df, pred_df.iloc[:1]], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_sentiment_predictions(gold_df, dup_pred)

    # 3. Public versioned gold export includes rubric metadata + SHA-256 provenance
    raw_g = tmp_path / "gold_in.csv"
    gold_df.assign(
        blind_id=["G001", "G002", "G003"],
        source_stream=["retail_social", "retail_social", "retail_social"],
        exchange=["KRX", "KRX", "HKEX"],
        created_at_utc=["2026-12-07T00:00:00Z"] * 3,
        text_clean=["삼성전자 매수 user@example.com", "SK하이닉스 데드크로스 하락장", "騰訊觀察"],
        gold_notes=["", "technical bear", ""],
    ).to_csv(raw_g, index=False)
    man = export_versioned_public_gold(raw_g, tmp_path / "pub.csv", tmp_path / "pub_man.json")
    assert man["n_rows"] == 3 and len(man["provenance_sha256"]) == 64
    assert "user@example.com" not in (tmp_path / "pub.csv").read_text(encoding="utf-8")

    # 4. KR rescue + sarcasm abstention gate
    ts = datetime(2026, 12, 7, 4, 0, tzinfo=UTC)
    clf = HybridLocalTransformerClassifier(cache_path=tmp_path / "hf_kr.jsonl")
    mock_kr = MagicMock()
    mock_kr.model_id = "snunlp/test"
    mock_kr.classify_batch.side_effect = lambda items, backend_label=None: [
        SentimentResult(
            post_id=it[0],
            ticker=it[1],
            backend="hf_hybrid",
            model_version="snunlp/test",
            prompt_version="hf-v2",
            stance="neutral",
            score=0.0,
            confidence=0.80,
            prob_bullish=0.10,
            prob_neutral=0.80,
            prob_bearish=0.10,
            entropy=0.639,
            calibrated_confidence=0.80,
            relevance=it[4],
            created_at_utc=it[3],
        )
        for it in items
    ]
    clf._models["kr"] = mock_kr
    kr_res = clf.classify_batch(
        [
            ("k1", "000660.KS", "데드크로스 월봉 하락장 작살나겟네", ts, 0.85),
            ("k2", "035720.KS", "제일 웃긴말이 뭔지 아냐 ㅋㅋㅋ /s", ts, 0.85),
        ]
    )
    assert kr_res[0].stance == "bearish" and kr_res[0].prompt_version == "hf-v2+kr-lex" and kr_res[0].is_abstained is False
    assert kr_res[1].is_abstained is True and kr_res[1].abstain_reason == "SARCASM_SUSPECTED"

    # 5. OHLC clamping flag + panel evaluation / BH-FDR / run_manifest count reconciliation
    hk_asset = reg.get_asset("0700.HK")
    clamped_bars = normalize_historical_actor_rows(
        [{"symbol": "0700.HK", "date": "2026-12-08", "open": 340.0, "high": 335.0, "low": 345.0, "close": 349.0, "volume": 1000}],
        hk_asset,
    )
    assert clamped_bars and clamped_bars[0].ohlc_clamped is True and "HIGH_LT_BODY" in clamped_bars[0].validation_flags

    dates = [date(2026, 1, d) for d in range(1, 21) if date(2026, 1, d).weekday() < 5]
    y_p = np.array([0.01 if i % 2 == 0 else -0.01 for i in range(len(dates))])
    assert date_clustered_directional_test(y_p, y_p, dates)["dir_ci95_hi"] == 1.0
    assert date_clustered_dm_hln(y_p, y_p, -y_p, dates)["n_dates"] == float(len(dates))
    assert benjamini_hochberg_fdr([0.01, 0.04, 0.5])[0] == 0.03

    store = DuckDBStore(tmp_path / "man.duckdb", tmp_path / "p_man")
    try:
        store.upsert_price_bars(_synthetic_panel(reg, n_days=300))
        ok_post = SocialPost(
            post_id="sp_ok",
            source="naver",
            exchange="KRX",
            run_id="r1",
            native_id="1",
            matched_ticker="005930.KS",
            matched_via="board",
            text_raw="삼성전자 실적 반등",
            text_clean="삼성전자 실적 반등",
            created_at_utc=ts,
            created_at_local=ts.replace(tzinfo=None),
            available_at_utc=ts,
            first_seen_at_utc=ts,
            session_date=date(2026, 12, 7),
            engagement_snapshot_utc=ts,
            author_hash="h1",
            data_origin=DataOrigin.MOCK,
        )
        short_post = ok_post.model_copy(
            update={"post_id": "sp_empty", "native_id": "2", "text_raw": "ok", "text_clean": "ok"}
        )
        store.upsert_social_posts([ok_post, short_post])
        store.upsert_sentiment_posts([classify_lexicon("sp_ok", "005930.KS", "삼성전자 실적 반등", ts)])
        aggregate_sentiment_buckets(store, reg, backend="lexicon")

        dq = run_full_quality_audit(store, reg, tmp_path / "rep")
        assert dq.valid_unique_rows == 1 and dq.quarantined_non_dup_rows == 1
        assert dq.market_validation["total_price_bars"] == 3000
        man_out = generate_run_manifest(store, reg, tmp_path / "rep", quality_summary=dq.to_dict(), base_dir=ROOT)
        assert man_out["stage_counts"]["social_valid_unique_count"] == 1

        # A2: verify predict_next_session gates News + sparse Social off by default
        feat = build_asof_feature_matrix(store, reg, sr_tail_rows=5, export_parquet=False)
        wf = run_purged_walk_forward(feat, min_train_dates=252, test_window_dates=21, embargo_dates=1)
        assert "validation_vs_untouched_test" in wf and "diagnostics" in wf and "by_ticker" in wf["conformal"]
        ab = evaluate_sentiment_ablation(feat, wf)
        preds = predict_next_session(
            store, reg, feat, wf, ledger_path=tmp_path / "led.jsonl", allow_mock=True, ablation_result=ab
        )
        assert all(r.model_id == "PriceCore_Ensemble_v2_Conformal" for r in preds)
    finally:
        store.close()


def test_gold_pre_sampling_hygiene_filters_bare_urls_wrong_entity_and_disjoint(tmp_path: Path):
    from hsp.sentiment import sample_blind_gold_set

    reg = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    store = DuckDBStore(tmp_path / "hyg.duckdb", tmp_path / "p_hyg")
    try:
        ts = datetime(2026, 12, 7, 4, 0, tzinfo=UTC)
        rows = [
            SocialPost(
                post_id="p_bare_url",
                source="telegram",
                exchange="KRX",
                run_id="r",
                native_id="c1:1",
                matched_ticker="035420.KS",
                matched_via="keyword",
                text_raw="https://naver.me/5wrJJTfP",
                text_clean="https://naver.me/5wrJJTfP",
                created_at_utc=ts,
                created_at_local=ts.replace(tzinfo=None),
                available_at_utc=ts,
                first_seen_at_utc=ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=ts,
                author_hash="h0",
                data_origin=DataOrigin.MOCK,
            ),
            SocialPost(
                post_id="p_wrong_ent",
                source="telegram",
                exchange="KRX",
                run_id="r",
                native_id="c1:2",
                matched_ticker="035420.KS",
                matched_via="keyword",
                text_raw="삼성전자 실적 반등 https://contents.premium.naver.com/art/1",
                text_clean="삼성전자 실적 반등 https://contents.premium.naver.com/art/1",
                created_at_utc=ts,
                created_at_local=ts.replace(tzinfo=None),
                available_at_utc=ts,
                first_seen_at_utc=ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=ts,
                author_hash="h1",
                data_origin=DataOrigin.MOCK,
            ),
            SocialPost(
                post_id="p_already_seen",
                source="naver",
                exchange="KRX",
                run_id="r",
                native_id="n1",
                matched_ticker="005930.KS",
                matched_via="board",
                text_raw="삼성전자 실적 기대감",
                text_clean="삼성전자 실적 기대감",
                created_at_utc=ts,
                created_at_local=ts.replace(tzinfo=None),
                available_at_utc=ts,
                first_seen_at_utc=ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=ts,
                author_hash="h2",
                data_origin=DataOrigin.MOCK,
            ),
            SocialPost(
                post_id="p_valid_new",
                source="naver",
                exchange="KRX",
                run_id="r",
                native_id="n2",
                matched_ticker="000660.KS",
                matched_via="board",
                text_raw="하이닉스 실적 성장 기대",
                text_clean="하이닉스 실적 성장 기대",
                created_at_utc=ts,
                created_at_local=ts.replace(tzinfo=None),
                available_at_utc=ts,
                first_seen_at_utc=ts,
                session_date=date(2026, 12, 7),
                engagement_snapshot_utc=ts,
                author_hash="h3",
                data_origin=DataOrigin.MOCK,
            ),
        ]
        store.upsert_social_posts(rows)
        bdf = sample_blind_gold_set(
            store,
            tmp_path / "clean_blind.csv",
            n_per_lang=10,
            seed=42,
            registry=reg,
            exclude_bare_urls=True,
            exclude_wrong_entity=True,
            exclude_post_ids={"p_already_seen"},
        )
        assert list(bdf["post_id"]) == ["p_valid_new"]
        for col in ("is_wrong_entity", "is_uncertain", "evidence_rationale", "rubric_version"):
            assert col in bdf.columns
    finally:
        store.close()


def test_hf_gemini_hybrid_selective_escalation_and_manifest(tmp_path: Path):
    import json
    import httpx
    import respx
    from hsp.reports import generate_run_manifest
    from hsp.sentiment import CachedLLMClassifier, SentimentResult

    ts = datetime(2026, 12, 7, 4, 0, tzinfo=UTC)
    llm = CachedLLMClassifier(
        gemini_api_key="AIzaFakeTestHybridKey123",
        cache_path=tmp_path / "llm_cache.jsonl",
        request_delay_sec=0.0,
    )
    clf = HybridLocalTransformerClassifier(
        cache_path=tmp_path / "hf_cache.jsonl",
        llm_classifier=llm,
        hybrid_mode="selective",
        max_llm_escalations=10,
    )

    mock_en = MagicMock()
    mock_en.classify_batch.side_effect = lambda items, backend_label=None: [
        SentimentResult(
            post_id=it[0],
            ticker=it[1],
            backend="hf_hybrid",
            model_version="ProsusAI/finbert",
            prompt_version="hf-v2",
            stance="bullish",
            score=0.84,
            confidence=0.92,
            prob_bullish=0.92,
            prob_neutral=0.05,
            prob_bearish=0.03,
            entropy=0.33,
            calibrated_confidence=0.92,
            relevance=it[4],
            created_at_utc=it[3],
        )
        for it in items
    ]
    mock_zh = MagicMock()
    mock_zh.classify_batch.side_effect = lambda items, backend_label=None: [
        SentimentResult(
            post_id=it[0],
            ticker=it[1],
            backend="hf_hybrid",
            model_version="hw2942/zh-finbert",
            prompt_version="hf-v2",
            stance="neutral",
            score=0.02,
            confidence=0.40,
            prob_bullish=0.33,
            prob_neutral=0.40,
            prob_bearish=0.27,
            entropy=1.08,
            calibrated_confidence=0.40,
            relevance=it[4],
            sarcasm_suspected="火棒" in it[2],
            created_at_utc=it[3],
        )
        for it in items
    ]
    clf._models["en"] = mock_en
    clf._models["zh"] = mock_zh

    items = [
        ("p_clean_en", "0700.HK", "Tencent cloud margins expanded strongly", ts, 0.90),
        ("p_bare_url", "0700.HK", "https://t.me/s/test/123", ts, 0.40),
        ("p_zh_sarc", "0700.HK", "恭喜接火棒 騰訊升得好假準備大跌", ts, 0.90),
        ("p_zh_promo", "9988.HK", "阿里巴巴歡迎加入VIP收費投資群", ts, 0.70),
    ]

    def _gemini_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        user_txt = body["contents"][0]["parts"][0]["text"]
        if "火棒" in user_txt:
            payload = {
                "stance": "bearish",
                "score": -0.82,
                "confidence": 0.91,
                "relevance": 0.92,
                "is_opinion": True,
                "is_rumor": False,
                "is_promo": False,
                "sarcasm_suspected": True,
                "text_en": "Sarcastic congrats on bagholding Tencent before drop.",
            }
        else:
            payload = {
                "stance": "bullish",
                "score": 0.50,
                "confidence": 0.80,
                "relevance": 0.15,
                "is_opinion": False,
                "is_rumor": False,
                "is_promo": True,
                "sarcasm_suspected": False,
                "text_en": "Paid investment group promo spam.",
            }
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": json.dumps(payload)}]}}] })

    with respx.mock(assert_all_called=True) as mock_http:
        route = mock_http.post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
        ).mock(side_effect=_gemini_handler)
        out = clf.classify_batch(items)

    # Clean EN & bare URL skip Gemini -> only the 2 ZH tricky rows call Gemini
    assert route.call_count == 2
    assert out[0].model_version == "ProsusAI/finbert" and not out[0].is_abstained
    assert out[1].is_abstained and out[1].abstain_reason == "LOW_ENTITY_RELEVANCE"
    assert out[2].stance == "bearish" and out[2].score == -0.82
    assert not out[2].is_abstained and "gemini-3.5-flash-lite" in out[2].model_version
    assert out[2].text_en.startswith("Sarcastic congrats")
    assert out[3].is_abstained and out[3].abstain_reason == "LLM_PROMO_OR_OFFTOPIC"
    assert clf.last_run_stats["llm_escalated"] == 2
    assert clf.last_run_stats["llm_rescued_from_abstain"] == 1
    assert clf.last_run_stats["llm_rejected_offtopic"] == 1

    # Verify manifest reports active Gemini Layer-2 provenance accurately
    reg = UniverseRegistry.from_yaml(ROOT / "config" / "universe.yaml")
    store = DuckDBStore(tmp_path / "m2.duckdb", tmp_path / "p_m2")
    try:
        store.upsert_sentiment_posts(out)
        man = generate_run_manifest(store, reg, tmp_path / "rep", base_dir=ROOT)
        assert man["model_artifacts"]["sentiment_llm_hybrid"].startswith("active (2/4 Layer-2 LLM fused rows)")
    finally:
        store.close()
