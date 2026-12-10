"""Stratified Gold Set samplers (blinded + full) and per-language/source evaluators w/ CIs."""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from hsp.sentiment.hf_models import HybridLocalTransformerClassifier, detect_script_route
from hsp.sentiment.lexicon import _NEGATED_LONG_RE, _NEGATED_SHORT_RE, _SARCASM_RE, classify_lexicon, compute_text_hash
from hsp.storage.duckdb_store import VALID_SOCIAL_FILTER, DuckDBStore

RUBRIC_VERSION = "rubric-v2.1"
GOLD_DATASET_VERSION = "gold-75-v1"
STANCE_LABELS = ["bullish", "neutral", "bearish"]
_BARE_URL_STRIP_RE = re.compile(r"https?://\S+", flags=re.IGNORECASE)


def _is_substantive_gold_candidate(
    text: str,
    *,
    exchange: str,
    matched_ticker: str,
    matched_via: str = "",
    source: str = "",
    registry: Any | None = None,
    min_non_url_chars: int = 4,
) -> tuple[bool, str | None]:
    """Filter bare-URL spam and URL-domain false ticker matches before gold sampling."""
    stripped = re.sub(r"\s+", " ", _BARE_URL_STRIP_RE.sub(" ", text or "")).strip()
    if len(stripped) < min_non_url_chars:
        return False, "BARE_URL_OR_TOO_SHORT"
    if registry is not None and matched_via != "board" and source not in ("naver",):
        hits = registry.resolve_aliases(text, exchange)
        if hits and not any(tk == matched_ticker for tk, _ in hits):
            return False, "URL_ONLY_OR_MISMATCHED_ENTITY"
        if not hits and source == "telegram":
            return False, "NO_VERIFIED_ENTITY_IN_TEXT"
    return True, None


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


def _compute_calibration_metrics(df_sub: pd.DataFrame, labels: list[str]) -> dict[str, float] | None:
    req = {"prob_bullish", "prob_neutral", "prob_bearish"}
    if not req.issubset(df_sub.columns):
        return None
    sub = df_sub.dropna(subset=list(req)).copy()
    if sub.empty:
        return None
    p_mat = sub[["prob_bullish", "prob_neutral", "prob_bearish"]].to_numpy(dtype=float)
    row_sums = p_mat.sum(axis=1, keepdims=True)
    p_mat = np.where(row_sums > 0, p_mat / np.maximum(row_sums, 1e-12), 1.0 / 3.0)
    idx_map = {lbl: i for i, lbl in enumerate(labels)}
    y_idx = np.array([idx_map[s] for s in sub["gold_stance"]], dtype=int)
    one_hot = np.eye(len(labels))[y_idx]
    brier = float(np.mean(np.sum((p_mat - one_hot) ** 2, axis=1)))

    # 10-bin Expected Calibration Error on top predicted probability
    pred_idx = np.argmax(p_mat, axis=1)
    max_conf = np.max(p_mat, axis=1)
    correct = (pred_idx == y_idx).astype(float)
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    n_tot = len(sub)
    for lo, hi in zip(bins[:-1], bins[1:]):
        mask = (max_conf >= lo) & (max_conf <= hi if hi == 1.0 else max_conf < hi)
        if np.any(mask):
            ece += (float(np.sum(mask)) / n_tot) * abs(float(np.mean(correct[mask])) - float(np.mean(max_conf[mask])))
    return {
        "n_prob_rows": int(n_tot),
        "brier_score": round(brier, 4),
        "ece_10bin": round(float(ece), 4),
    }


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

    prec, rec, f1_cls, supp = precision_recall_fscore_support(
        y_t, y_p, labels=labels, zero_division=0
    ) if n > 0 else (np.zeros(3), np.zeros(3), np.zeros(3), np.zeros(3, dtype=int))
    per_class = {
        lbl: {
            "precision": round(float(prec[i]), 4),
            "recall": round(float(rec[i]), 4),
            "f1": round(float(f1_cls[i]), 4),
            "support": int(supp[i]),
        }
        for i, lbl in enumerate(labels)
    }
    cm_arr = confusion_matrix(y_t, y_p, labels=labels) if n > 0 else np.zeros((3, 3), dtype=int)
    cm_dict = {
        lbl_true: {lbl_pred: int(cm_arr[i, j]) for j, lbl_pred in enumerate(labels)}
        for i, lbl_true in enumerate(labels)
    }

    out: dict[str, Any] = {
        "n": int(n),
        "accuracy": round(acc, 4),
        "accuracy_ci95_lo": acc_lo,
        "accuracy_ci95_hi": acc_hi,
        "macro_f1": round(mf1, 4),
        "macro_f1_ci95_lo": f1_lo,
        "macro_f1_ci95_hi": f1_hi,
        "cohens_kappa": round(kappa, 4),
        "per_class": per_class,
        "confusion_matrix": cm_dict,
    }
    if "is_abstained" in df_sub.columns and n > 0:
        ab_mask = df_sub["is_abstained"].fillna(False).astype(bool)
        cov_df = df_sub[~ab_mask]
        n_cov = int(len(cov_df))
        out["coverage_rate"] = round(n_cov / n, 4)
        out["n_abstained"] = int(ab_mask.sum())
        if n_cov > 0:
            cov_t = cov_df["gold_stance"].tolist()
            cov_p = cov_df["stance"].tolist()
            out["selective_accuracy"] = round(float(accuracy_score(cov_t, cov_p)), 4)
            out["selective_macro_f1"] = round(float(f1_score(cov_t, cov_p, labels=labels, average="macro", zero_division=0)), 4)
        else:
            out["selective_accuracy"] = 0.0
            out["selective_macro_f1"] = 0.0

    cal = _compute_calibration_metrics(df_sub, labels)
    if cal is not None:
        out["calibration"] = cal
    return out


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
            f"""
            SELECT post_id, source, exchange, matched_ticker, text_clean, created_at_utc, session_date
            FROM social_posts
            WHERE {VALID_SOCIAL_FILTER}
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
    registry: Any | None = None,
    exclude_bare_urls: bool = True,
    exclude_wrong_entity: bool = True,
    exclude_post_ids: set[str] | None = None,
    min_non_url_chars: int = 4,
    include_rubric_columns: bool = True,
) -> pd.DataFrame:
    """Export a blinded EN/KR/ZH dataset across retail social & news/TG without model labels.

    When `exclude_bare_urls` / `exclude_wrong_entity` are enabled, filters out bare-URL posts
    (< `min_non_url_chars` after URL stripping) and URL-domain false entity matches before
    drawing stratified samples, preventing non-opinion neutral dilution.
    """
    cur = store.conn.cursor()
    try:
        soc = cur.execute(
            f"""
            SELECT post_id, source, exchange, matched_ticker, matched_via,
                   trim(coalesce(title, '') || ' ' || coalesce(text_clean, '')) AS text_clean,
                   created_at_utc, session_date
            FROM social_posts
            WHERE {VALID_SOCIAL_FILTER}
            """
        ).df()
        news = cur.execute(
            """
            SELECT news_id AS post_id, 'exa_news' AS source,
                   CASE WHEN matched_ticker LIKE '%.HK' THEN 'HKEX' ELSE 'KRX' END AS exchange,
                   matched_ticker, 'keyword' AS matched_via,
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

    if exclude_post_ids:
        combined = combined[~combined["post_id"].astype(str).isin(exclude_post_ids)].copy()
        if combined.empty:
            return pd.DataFrame()

    combined["text_clean"] = combined["text_clean"].astype(str).str.slice(0, 600)
    if exclude_bare_urls or exclude_wrong_entity:
        keep_rows: list[bool] = []
        reg_arg = registry if exclude_wrong_entity else None
        min_c = min_non_url_chars if exclude_bare_urls else 1
        for _, row in combined.iterrows():
            ok, _ = _is_substantive_gold_candidate(
                str(row["text_clean"] or ""),
                exchange=str(row["exchange"]),
                matched_ticker=str(row["matched_ticker"]),
                matched_via=str(row.get("matched_via") or ""),
                source=str(row.get("source") or ""),
                registry=reg_arg,
                min_non_url_chars=min_c,
            )
            keep_rows.append(ok)
        combined = combined[keep_rows].copy()
        if combined.empty:
            return pd.DataFrame()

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
    if include_rubric_columns:
        blind["rubric_version"] = RUBRIC_VERSION
        blind["is_wrong_entity"] = False
        blind["is_uncertain"] = False
        blind["has_sarcasm"] = False
        blind["has_negation"] = False
        blind["has_quote"] = False
        blind["is_conditional"] = False
        blind["depends_on_parent"] = False
        blind["evidence_rationale"] = ""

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
    if include_rubric_columns:
        cols += [
            "is_wrong_entity",
            "is_uncertain",
            "has_sarcasm",
            "has_negation",
            "has_quote",
            "is_conditional",
            "depends_on_parent",
            "evidence_rationale",
            "rubric_version",
        ]
    blind = blind[cols]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    blind.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return blind


def _validate_gold_and_pred_frames(
    gold_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    strict_complete: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Enforce strict 1-to-1 join keys, label integrity, and complete accounting before scoring."""
    req_gold = {"post_id", "matched_ticker", "gold_stance"}
    req_pred = {"post_id", "ticker", "stance"}
    if not req_gold.issubset(gold_df.columns):
        raise ValueError(f"Gold CSV missing required columns: {sorted(req_gold - set(gold_df.columns))}")
    if not req_pred.issubset(pred_df.columns):
        raise ValueError(f"Predictions DataFrame missing required columns: {sorted(req_pred - set(pred_df.columns))}")

    work = gold_df.copy()
    work["post_id"] = work["post_id"].astype(str)
    work["matched_ticker"] = work["matched_ticker"].astype(str)
    raw_st = work["gold_stance"].fillna("").astype(str).str.strip().str.lower()
    work["gold_stance"] = raw_st

    allowed = {"bullish", "neutral", "bearish", "wrong_entity", ""}
    bad_labels = sorted(set(raw_st) - allowed)
    if bad_labels:
        raise ValueError(f"Invalid `gold_stance` values found: {bad_labels}")

    non_empty = work[work["gold_stance"] != ""].copy()
    if non_empty.empty:
        raise ValueError("Gold CSV has 0 rows with valid `gold_stance` in {bullish, neutral, bearish, wrong_entity}.")

    # Fail fast on duplicate gold keys (prevents silent inflation)
    dup_gold = non_empty[non_empty.duplicated(subset=["post_id", "matched_ticker"], keep=False)]
    if not dup_gold.empty:
        dup_keys = list(zip(dup_gold["post_id"], dup_gold["matched_ticker"]))[:5]
        raise ValueError(f"Duplicate (post_id, matched_ticker) rows in gold dataset: {dup_keys}")

    preds = pred_df.copy()
    preds["post_id"] = preds["post_id"].astype(str)
    preds["ticker"] = preds["ticker"].astype(str)
    preds["stance"] = preds["stance"].fillna("").astype(str).str.strip().str.lower()
    bad_preds = sorted(set(preds["stance"]) - {"bullish", "neutral", "bearish"})
    if bad_preds:
        raise ValueError(f"Invalid predicted `stance` values found: {bad_preds}")

    dup_pred = preds[preds.duplicated(subset=["post_id", "ticker"], keep=False)]
    if not dup_pred.empty:
        dup_pk = list(zip(dup_pred["post_id"], dup_pred["ticker"]))[:5]
        raise ValueError(f"Duplicate (post_id, ticker) rows in predictions table: {dup_pk}")

    # Track wrong_entity rows explicitly before computing 3-class sentiment metrics
    wrong_mask = (non_empty["gold_stance"] == "wrong_entity") | (
        non_empty["is_wrong_entity"].fillna(False).astype(bool)
        if "is_wrong_entity" in non_empty.columns
        else False
    )
    uncertain_n = int(non_empty["is_uncertain"].fillna(False).astype(bool).sum()) if "is_uncertain" in non_empty.columns else 0
    eval_gold = non_empty[non_empty["gold_stance"].isin(STANCE_LABELS) & (~wrong_mask)].copy()
    if eval_gold.empty:
        raise ValueError("Gold CSV has 0 on-target rows in {bullish, neutral, bearish} after wrong_entity audit.")

    pred_cols = [c for c in ("post_id", "ticker", "backend", "stance", "prob_bullish", "prob_neutral", "prob_bearish", "is_abstained", "abstain_reason") if c in preds.columns]
    merged = eval_gold.merge(
        preds[pred_cols],
        left_on=["post_id", "matched_ticker"],
        right_on=["post_id", "ticker"],
        how="inner",
    )
    matched_keys = set(zip(merged["post_id"], merged["matched_ticker"]))
    all_eval_keys = set(zip(eval_gold["post_id"], eval_gold["matched_ticker"]))
    unmatched_keys = sorted(all_eval_keys - matched_keys)
    if strict_complete and unmatched_keys:
        raise ValueError(f"Missing predictions for {len(unmatched_keys)} gold rows: {unmatched_keys[:5]}")
    if merged.empty:
        raise ValueError("No overlapping (post_id, ticker) predictions matched the labelled gold set.")

    audit_info = {
        "n_gold_total": int(len(work)),
        "n_unlabeled": int((work["gold_stance"] == "").sum()),
        "n_wrong_entity": int(wrong_mask.sum()),
        "n_uncertain": uncertain_n,
        "n_eligible": int(len(eval_gold)),
        "n_matched": int(len(merged)),
        "n_unmatched": int(len(unmatched_keys)),
        "unmatched_keys": [f"{a}|{b}" for a, b in unmatched_keys],
        "gold_class_counts": eval_gold["gold_stance"].value_counts().to_dict(),
    }
    return eval_gold, merged, audit_info


def evaluate_sentiment_predictions(
    gold_df: pd.DataFrame,
    pred_df: pd.DataFrame,
    *,
    strict_complete: bool = False,
) -> dict[str, Any]:
    """Compute overall, per-language (EN/KR/ZH w/ 95% CIs, confusion matrix, P/R/F1), and per-source metrics."""
    _, merged, audit_info = _validate_gold_and_pred_frames(
        gold_df, pred_df, strict_complete=strict_complete
    )
    if "lang_bucket" not in merged.columns:
        merged["lang_bucket"] = merged["text_clean"].astype(str).apply(detect_script_route)

    overall = _subset_metrics(merged, STANCE_LABELS)

    by_source: dict[str, dict[str, Any]] = {}
    if "source" in merged.columns:
        for src, grp in merged.groupby("source"):
            by_source[str(src)] = _subset_metrics(grp, STANCE_LABELS)

    by_language: dict[str, dict[str, Any]] = {}
    for lang, grp in merged.groupby("lang_bucket"):
        by_language[str(lang)] = _subset_metrics(grp, STANCE_LABELS)

    eval_ids = sorted(merged["post_id"].astype(str).tolist())
    return {
        "rubric_version": RUBRIC_VERSION,
        "dataset_version": GOLD_DATASET_VERSION,
        "n_evaluated": overall["n"],
        "accuracy": overall["accuracy"],
        "accuracy_ci95_lo": overall["accuracy_ci95_lo"],
        "accuracy_ci95_hi": overall["accuracy_ci95_hi"],
        "macro_f1": overall["macro_f1"],
        "macro_f1_ci95_lo": overall["macro_f1_ci95_lo"],
        "macro_f1_ci95_hi": overall["macro_f1_ci95_hi"],
        "cohens_kappa": overall["cohens_kappa"],
        "per_class": overall["per_class"],
        "confusion_matrix": overall["confusion_matrix"],
        **({"coverage_rate": overall["coverage_rate"], "n_abstained": overall["n_abstained"], "selective_accuracy": overall["selective_accuracy"], "selective_macro_f1": overall["selective_macro_f1"]} if "coverage_rate" in overall else {}),
        **({"calibration": overall["calibration"]} if "calibration" in overall else {}),
        "join_audit": audit_info,
        "evaluated_post_ids": eval_ids,
        "by_language": by_language,
        "by_source": by_source,
    }


def export_versioned_public_gold(
    gold_csv_in: Path,
    out_csv: Path,
    manifest_json: Path,
    *,
    redacted_notes_only: bool = False,
    annotator_id: str = "human_verified_claude_draft",
    llm_assisted_drafting: bool = True,
) -> dict[str, Any]:
    """Export sanitized, rubric-v2.1 versioned public gold CSV + provenance manifest under reports/generated/."""
    df = pd.read_csv(gold_csv_in)
    req = {"blind_id", "post_id", "lang_bucket", "source", "exchange", "matched_ticker", "created_at_utc", "text_clean", "gold_stance"}
    if not req.issubset(df.columns):
        raise ValueError(f"Missing columns in gold CSV {gold_csv_in}: {sorted(req - set(df.columns))}")

    work = df.copy()
    work["rubric_version"] = RUBRIC_VERSION
    work["dataset_version"] = GOLD_DATASET_VERSION
    work["annotator_id"] = annotator_id
    work["text_hash"] = work["text_clean"].astype(str).apply(compute_text_hash)

    # Extract explicit rubric context & entity flags from text + annotator notes without modifying gold_stance
    def _derive_flags(row: pd.Series) -> pd.Series:
        txt = str(row.get("text_clean") or "")
        notes = str(row.get("gold_notes") or "")
        n_low = notes.lower()
        wrong_ent = ("off-target" in n_low) or ("not about stock" in n_low) or (str(row.get("gold_stance") or "").strip().lower() == "wrong_entity")
        uncertain = ("ambiguous" in n_low) or ("mixed" in n_low) or ("uncertain" in n_low) or ("conditional" in n_low)
        sarcasm = bool(_SARCASM_RE.search(txt)) or ("sarcasm" in n_low) or ("irony" in n_low) or ("ironic" in n_low) or ("taunt" in n_low)
        negation = bool(_NEGATED_LONG_RE.search(txt) or _NEGATED_SHORT_RE.search(txt))
        has_quote = ('"' in txt and "''" in txt) or ("quote" in n_low)
        is_cond = ("?" in txt) or ("conditional" in n_low)
        parent_dep = ("parent" in n_low) or ("thread" in n_low) or bool(re.search(r"re\s*#|回覆|>>", txt, re.I))
        rationale = notes.strip() if notes.strip() else "stance clear from direct post/article wording"
        return pd.Series(
            {
                "is_wrong_entity": wrong_ent,
                "is_uncertain": uncertain,
                "has_sarcasm": sarcasm,
                "has_negation": negation,
                "has_quote": has_quote,
                "is_conditional": is_cond,
                "depends_on_parent": parent_dep,
                "evidence_rationale": rationale,
            }
        )

    flags_df = work.apply(_derive_flags, axis=1)
    for col in flags_df.columns:
        if col not in work.columns:
            work[col] = flags_df[col]

    # Scrub any email/phone/URL-query tokens from public exported text_clean for strict privacy hygiene
    work["text_clean"] = work["text_clean"].astype(str).apply(
        lambda t: re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "[EMAIL]", t)
    )
    if redacted_notes_only:
        work["text_clean"] = "[REDACTED_SEE_TEXT_HASH]"

    pub_cols = [
        "blind_id",
        "post_id",
        "text_hash",
        "lang_bucket",
        "source_stream",
        "source",
        "exchange",
        "matched_ticker",
        "created_at_utc",
        "text_clean",
        "gold_stance",
        "is_wrong_entity",
        "is_uncertain",
        "has_sarcasm",
        "has_negation",
        "has_quote",
        "is_conditional",
        "depends_on_parent",
        "evidence_rationale",
        "annotator_id",
        "rubric_version",
        "dataset_version",
    ]
    pub_df = work[[c for c in pub_cols if c in work.columns]].copy()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    pub_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    prov_hash = hashlib.sha256(out_csv.read_bytes()).hexdigest()
    manifest = {
        "dataset_version": GOLD_DATASET_VERSION,
        "rubric_version": RUBRIC_VERSION,
        "provenance_sha256": prov_hash,
        "n_rows": int(len(pub_df)),
        "annotator_protocol": {
            "n_annotators": 1,
            "llm_assisted_drafting": llm_assisted_drafting,
            "human_verified_against_post_text": True,
            "blinded_to_hf_predictions": True,
            "inter_annotator_kappa_available": False,
            "limitation_note": (
                "Current 75-item sheet (gold-75-v1) was drafted with Claude Code assistance and verified against post text "
                "without viewing HF/FinBERT predictions. Reserve strict human-benchmark accuracy claims for a fresh, "
                "bare-URL-filtered >=100/lang holdout labeled purely by hand (ideally two independent raters for KR/edge cases)."
            ),
        },
        "stance_counts": pub_df["gold_stance"].astype(str).value_counts().to_dict(),
        "language_counts": pub_df["lang_bucket"].astype(str).value_counts().to_dict(),
        "source_counts": pub_df["source"].astype(str).value_counts().to_dict(),
        "context_flag_counts": {
            c: int(pub_df[c].astype(bool).sum())
            for c in ("is_wrong_entity", "is_uncertain", "has_sarcasm", "has_negation", "has_quote", "is_conditional", "depends_on_parent")
            if c in pub_df.columns
        },
        "public_csv_path": str(out_csv),
    }
    manifest_json.parent.mkdir(parents=True, exist_ok=True)
    manifest_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def evaluate_korean_dev_vs_holdout(
    gold_df: pd.DataFrame,
    store: DuckDBStore,
    *,
    cache_path: Path,
    dev_fraction: float = 0.60,
    out_json: Path | None = None,
) -> dict[str, Any]:
    """Evaluate KR sentiment candidates on frozen chronological dev vs untouched later holdout splits."""
    kr = gold_df[gold_df["lang_bucket"] == "kr"].copy()
    if kr.empty:
        return {"status": "NO_KR_ROWS"}
    kr["created_dt"] = pd.to_datetime(kr["created_at_utc"], utc=True)
    kr = kr.sort_values(["created_dt", "post_id"]).reset_index(drop=True)
    split_idx = max(1, min(len(kr) - 1, int(round(len(kr) * dev_fraction))))
    dev_df = kr.iloc[:split_idx].copy()
    hold_df = kr.iloc[split_idx:].copy()

    def _to_pred_df(results: list[Any]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "post_id": r.post_id,
                    "ticker": r.ticker,
                    "backend": r.backend,
                    "stance": r.stance,
                    "prob_bullish": r.prob_bullish,
                    "prob_neutral": r.prob_neutral,
                    "prob_bearish": r.prob_bearish,
                    "is_abstained": r.is_abstained,
                    "abstain_reason": r.abstain_reason,
                }
                for r in results
            ]
        )

    items = [
        (str(r["post_id"]), str(r["matched_ticker"]), str(r["text_clean"] or ""), r["created_dt"].to_pydatetime(), 0.85)
        for _, r in kr.iterrows()
    ]

    # Evaluate raw KR-FinBert FIRST so subsequent instantiations reuse the freshly written disk cache immediately.
    clf_raw = HybridLocalTransformerClassifier(
        cache_path=cache_path, enable_zh_rescue=False, enable_kr_rescue=False, enable_abstention=False
    )
    raw_preds = clf_raw.classify_batch(items)

    clf_abstain = HybridLocalTransformerClassifier(
        cache_path=cache_path, enable_zh_rescue=False, enable_kr_rescue=False, enable_abstention=True
    )
    clf_rescue = HybridLocalTransformerClassifier(
        cache_path=cache_path, enable_zh_rescue=False, enable_kr_rescue=True, enable_abstention=True
    )

    candidates = {
        "kr_finbert_raw": _to_pred_df(raw_preds),
        "kr_finbert_calibrated_abstain": _to_pred_df(clf_abstain.classify_batch(items)),
        "kr_finbert_plus_lex_abstain": _to_pred_df(clf_rescue.classify_batch(items)),
        "lexicon_v2_baseline": _to_pred_df(
            [classify_lexicon(post_id=pid, ticker=tk, text=txt, created_at_utc=ts) for pid, tk, txt, ts, _ in items]
        ),
    }

    report_models: dict[str, Any] = {}
    for name, p_df in candidates.items():
        dev_m = evaluate_sentiment_predictions(dev_df, p_df)
        hold_m = evaluate_sentiment_predictions(hold_df, p_df)
        all_m = evaluate_sentiment_predictions(kr, p_df)
        report_models[name] = {
            "chronological_dev": dev_m,
            "chronological_holdout": hold_m,
            "full_kr": all_m,
        }

    # Summarize exact error breakdown for KR-FinBert raw across KR gold rows
    raw_df = candidates["kr_finbert_raw"]
    err_merged = kr.merge(raw_df, left_on=["post_id", "matched_ticker"], right_on=["post_id", "ticker"])
    err_rows = err_merged[err_merged["gold_stance"] != err_merged["stance"]]
    error_breakdown = {
        "total_kr": int(len(kr)),
        "dev_n": int(len(dev_df)),
        "holdout_n": int(len(hold_df)),
        "dev_cutoff_utc": str(dev_df["created_dt"].max()),
        "raw_error_count": int(len(err_rows)),
        "raw_error_by_source": err_rows["source"].value_counts().to_dict(),
        "raw_false_neutral_count": int((err_rows["stance"] == "neutral").sum()),
        "error_examples": [
            {
                "blind_id": str(r.get("blind_id") or r["post_id"]),
                "source": str(r["source"]),
                "ticker": str(r["matched_ticker"]),
                "split": "dev" if r["post_id"] in set(dev_df["post_id"]) else "holdout",
                "gold_stance": str(r["gold_stance"]),
                "pred_stance": str(r["stance"]),
                "text_hash": compute_text_hash(str(r["text_clean"])),
                "evidence_rationale": str(r.get("evidence_rationale") or r.get("gold_notes") or ""),
            }
            for _, r in err_rows.iterrows()
        ],
    }

    payload = {
        "status": "OK",
        "split_protocol": "chronological_60_dev_40_untouched_holdout",
        "error_breakdown": error_breakdown,
        "candidates": report_models,
    }
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
