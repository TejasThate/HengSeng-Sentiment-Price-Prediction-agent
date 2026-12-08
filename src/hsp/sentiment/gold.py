"""Stratified Gold Set samplers (blinded + full) and per-language/source evaluators w/ CIs."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from hsp.sentiment.hf_models import detect_script_route
from hsp.storage.duckdb_store import DuckDBStore


def _wilson_ci95(k: int, n: int, z: float = 1.95996398454) -> tuple[float, float]:
    """Compute exact Wilson score 95% confidence interval for binomial proportion."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def _macro_f1_bootstrap_ci95(
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    *,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """Compute deterministic nonparametric bootstrap 95% CI for Macro-F1."""
    n = len(y_true)
    if n < 3:
        val = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)) if n > 0 else 0.0
        return round(val, 4), round(val, 4)
    rng = np.random.default_rng(seed)
    yt = np.asarray(y_true, dtype=object)
    yp = np.asarray(y_pred, dtype=object)
    scores: list[float] = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores.append(float(f1_score(yt[idx], yp[idx], labels=labels, average="macro", zero_division=0)))
    return round(float(np.percentile(scores, 2.5)), 4), round(float(np.percentile(scores, 97.5)), 4)


def _subset_metrics(df_sub: pd.DataFrame, labels: list[str]) -> dict[str, Any]:
    y_t = df_sub["gold_stance"].tolist()
    y_p = df_sub["stance"].tolist()
    n = len(y_t)
    k_hit = sum(1 for a, b in zip(y_t, y_p) if a == b)
    acc = float(accuracy_score(y_t, y_p)) if n > 0 else 0.0
    mf1 = float(f1_score(y_t, y_p, labels=labels, average="macro", zero_division=0)) if n > 0 else 0.0
    acc_lo, acc_hi = _wilson_ci95(k_hit, n)
    f1_lo, f1_hi = _macro_f1_bootstrap_ci95(y_t, y_p, labels)
    if n <= 1:
        kappa = 0.0
    elif len(set(y_t)) < 2 and len(set(y_p)) < 2:
        kappa = 1.0 if y_t == y_p else 0.0
    else:
        raw_k = float(cohen_kappa_score(y_t, y_p, labels=labels))
        kappa = 0.0 if math.isnan(raw_k) else raw_k
    return {
        "n": int(n),
        "accuracy": round(acc, 4),
        "accuracy_ci95_lo": acc_lo,
        "accuracy_ci95_hi": acc_hi,
        "macro_f1": round(mf1, 4),
        "macro_f1_ci95_lo": f1_lo,
        "macro_f1_ci95_hi": f1_hi,
        "cohens_kappa": round(kappa, 4),
    }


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


def sample_blind_gold_set(
    store: DuckDBStore,
    out_csv: Path,
    *,
    n_per_lang: int = 25,
    seed: int = 42,
) -> pd.DataFrame:
    """Export a blinded 60-90 item EN/KR/ZH dataset across retail social & news/TG without model labels."""
    cur = store.conn.cursor()
    try:
        soc = cur.execute(
            """
            SELECT post_id, source, exchange, matched_ticker,
                   trim(coalesce(title, '') || ' ' || coalesce(text_clean, '')) AS text_clean,
                   created_at_utc, session_date
            FROM social_posts
            WHERE NOT is_spam AND is_cluster_rep
            """
        ).df()
        news = cur.execute(
            """
            SELECT news_id AS post_id, 'exa_news' AS source,
                   CASE WHEN matched_ticker LIKE '%.HK' THEN 'HKEX' ELSE 'KRX' END AS exchange,
                   matched_ticker,
                   trim(coalesce(title, '') || ' ' || coalesce(highlights, coalesce(text_excerpt, ''))) AS text_clean,
                   available_at_utc AS created_at_utc,
                   CAST(available_at_utc AS DATE) AS session_date
            FROM news_items
            """
        ).df()
    finally:
        cur.close()

    combined = pd.concat([soc, news], ignore_index=True)
    if combined.empty:
        return pd.DataFrame()

    combined["text_clean"] = combined["text_clean"].astype(str).str.slice(0, 600)
    combined["lang_bucket"] = combined["text_clean"].apply(detect_script_route)
    combined["source_stream"] = combined["source"].apply(
        lambda s: "retail_social" if s in ("lihkg", "naver") else "tg_or_news"
    )

    parts: list[pd.DataFrame] = []
    for lang in ("en", "kr", "zh"):
        sub = combined[combined["lang_bucket"] == lang]
        if sub.empty:
            continue
        take_n = min(n_per_lang, len(sub))
        # Balance across retail_social vs tg_or_news where both exist
        ret = sub[sub["source_stream"] == "retail_social"]
        non_ret = sub[sub["source_stream"] == "tg_or_news"]
        if not ret.empty and not non_ret.empty:
            q_ret = min(len(ret), take_n // 2)
            q_non = min(len(non_ret), take_n - q_ret)
            if q_ret + q_non < take_n:
                extra_ret = min(len(ret) - q_ret, take_n - (q_ret + q_non))
                q_ret += max(0, extra_ret)
            s1 = ret.sample(n=q_ret, random_state=seed) if q_ret > 0 else pd.DataFrame()
            s2 = non_ret.sample(n=q_non, random_state=seed) if q_non > 0 else pd.DataFrame()
            parts.append(pd.concat([s1, s2], ignore_index=True))
        else:
            parts.append(sub.sample(n=take_n, random_state=seed))

    blind = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if blind.empty:
        return blind

    blind = blind.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    blind.insert(0, "blind_id", [f"G{i+1:03d}" for i in range(len(blind))])
    blind["gold_stance"] = ""
    blind["gold_notes"] = ""

    cols = [
        "blind_id",
        "post_id",
        "lang_bucket",
        "source_stream",
        "source",
        "exchange",
        "matched_ticker",
        "created_at_utc",
        "text_clean",
        "gold_stance",
        "gold_notes",
    ]
    blind = blind[cols]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    blind.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return blind


def evaluate_sentiment_predictions(
    gold_df: pd.DataFrame,
    pred_df: pd.DataFrame,
) -> dict[str, Any]:
    """Compute overall, per-language (EN/KR/ZH w/ 95% CIs), and per-source gold metrics."""
    work = gold_df.copy()
    work["gold_stance"] = work["gold_stance"].astype(str).str.strip().str.lower()
    clean_gold = work[work["gold_stance"].isin(["bullish", "neutral", "bearish"])].copy()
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

    if "lang_bucket" not in merged.columns:
        merged["lang_bucket"] = merged["text_clean"].astype(str).apply(detect_script_route)

    labels = ["bullish", "neutral", "bearish"]
    overall = _subset_metrics(merged, labels)

    by_source: dict[str, dict[str, Any]] = {}
    for src, grp in merged.groupby("source"):
        by_source[str(src)] = _subset_metrics(grp, labels)

    by_language: dict[str, dict[str, Any]] = {}
    for lang, grp in merged.groupby("lang_bucket"):
        by_language[str(lang)] = _subset_metrics(grp, labels)

    return {
        "n_evaluated": overall["n"],
        "accuracy": overall["accuracy"],
        "accuracy_ci95_lo": overall["accuracy_ci95_lo"],
        "accuracy_ci95_hi": overall["accuracy_ci95_hi"],
        "macro_f1": overall["macro_f1"],
        "macro_f1_ci95_lo": overall["macro_f1_ci95_lo"],
        "macro_f1_ci95_hi": overall["macro_f1_ci95_hi"],
        "cohens_kappa": overall["cohens_kappa"],
        "by_language": by_language,
        "by_source": by_source,
    }
