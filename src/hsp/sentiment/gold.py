"""Stratified 150-post Gold Set sampler and Macro-F1 / Cohen's kappa evaluator (Section 4.4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from hsp.storage.duckdb_store import DuckDBStore


def sample_gold_evaluation_set(
    store: DuckDBStore,
    out_csv: Path,
    *,
    seed: int = 42,
) -> pd.DataFrame:
    """Export stratified sample targeting 50 LIHKG, 50 Naver, 25 Telegram-HK, 25 Telegram-KR.

    When an exchange/source stratum has fewer than its target quota (e.g., HKEX Telegram),
    includes all available valid non-spam posts cleanly without synthetic duplication and
    fills any remaining slots up to 150 from Naver/Telegram-KR so manual QA stays rigorous.
    """
    cur = store.conn.cursor()
    try:
        df = cur.execute(
            """
            SELECT post_id, source, exchange, matched_ticker, text_clean, created_at_utc, session_date
            FROM social_posts
            WHERE NOT is_spam AND is_cluster_rep
            ORDER BY post_id
            """
        ).df()
    finally:
        cur.close()

    if df.empty:
        return pd.DataFrame()

    df["stratum"] = df["source"] + "_" + df["exchange"]
    quotas = [
        ("lihkg_HKEX", 50),
        ("telegram_HKEX", 25),
        ("naver_KRX", 50),
        ("telegram_KRX", 25),
    ]

    picked_parts: list[pd.DataFrame] = []
    picked_ids: set[str] = set()
    for st_name, q in quotas:
        sub = df[df["stratum"] == st_name]
        take = min(q, len(sub))
        if take > 0:
            samp = sub.sample(n=take, random_state=seed)
            picked_parts.append(samp)
            picked_ids.update(samp["post_id"].tolist())

    # Top up up to 150 from unpicked Naver / Telegram-KR if HK strata were smaller than quota
    picked = pd.concat(picked_parts, ignore_index=True) if picked_parts else pd.DataFrame()
    remaining_needed = max(0, 150 - len(picked))
    if remaining_needed > 0:
        pool = df[~df["post_id"].isin(picked_ids)]
        if not pool.empty:
            extra = pool.sample(n=min(remaining_needed, len(pool)), random_state=seed)
            picked = pd.concat([picked, extra], ignore_index=True)

    picked = picked.drop(columns=["stratum"]).copy()
    picked["gold_stance"] = ""
    picked["gold_notes"] = ""

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    picked.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return picked


def evaluate_sentiment_predictions(
    gold_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute Accuracy, Macro-F1, Cohen's kappa, and per-source accuracy on labelled gold rows."""
    clean_gold = gold_df[gold_df["gold_stance"].isin(["bullish", "neutral", "bearish"])].copy()
    if clean_gold.empty:
        raise ValueError("Gold CSV has 0 rows with valid `gold_stance` in {bullish, neutral, bearish}.")

    merged = clean_gold.merge(
        pred_df[["post_id", "ticker", "backend", "stance"]],
        left_on=["post_id", "matched_ticker"],
        right_on=["post_id", "ticker"],
        how="inner",
    )
    if merged.empty:
        raise ValueError("No overlapping (post_id, ticker) predictions matched the labelled gold set.")

    y_true = merged["gold_stance"].tolist()
    y_pred = merged["stance"].tolist()
    labels = ["bullish", "neutral", "bearish"]

    by_source: dict[str, dict[str, Any]] = {}
    for src, grp in merged.groupby("source"):
        by_source[str(src)] = {
            "n": int(len(grp)),
            "accuracy": round(float(accuracy_score(grp["gold_stance"], grp["stance"])), 4),
            "macro_f1": round(
                float(f1_score(grp["gold_stance"], grp["stance"], labels=labels, average="macro", zero_division=0)), 4
            ),
        }

    return {
        "n_evaluated": int(len(merged)),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "cohens_kappa": round(float(cohen_kappa_score(y_true, y_pred, labels=labels)), 4),
        "by_source": by_source,
    }
