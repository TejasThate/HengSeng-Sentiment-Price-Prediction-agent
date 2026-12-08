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
