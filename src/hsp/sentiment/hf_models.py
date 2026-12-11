"""Option 2 default local HuggingFace transformer sentiment router + disk cache (CUDA/CPU)."""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from hsp.core.logging import get_logger, redact
from hsp.sentiment.lexicon import (
    _SARCASM_RE,
    classify_lexicon,
    compute_prob_entropy,
    compute_text_hash,
)
from hsp.sentiment.llm import QuotaExhaustedLLMError, llm_stance_to_probs
from hsp.sentiment.models import SentimentResult

log = get_logger("hsp.sentiment.hf_models")
_URL_STRIP_RE = re.compile(r"https?://\S+", flags=re.IGNORECASE)

_FINBERT_ID = "ProsusAI/finbert"
_KR_FINBERT_ID = "snunlp/KR-FinBert-SC"
_ZH_FINBERT_ID = "hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2"

_DEFAULT_TEMPERATURES: dict[str, float] = {
    "en": 1.15,
    "kr": 1.35,
    "zh": 1.25,
}


def temperature_scale_probs(
    probs: dict[str, float],
    temperature: float = 1.25,
) -> dict[str, float]:
    """Apply post-hoc temperature scaling to softmax probabilities for better calibration."""
    t = max(0.25, float(temperature))
    logits = {k: math.log(max(1e-12, float(v))) / t for k, v in probs.items()}
    max_l = max(logits.values())
    exps = {k: math.exp(v - max_l) for k, v in logits.items()}
    z = sum(exps.values())
    return {k: v / z for k, v in exps.items()}

_HANGUL_RE = re.compile(r"[\uac00-\ud7af\u1100-\u11ff\u3130-\u318f]")
_CJK_RE = re.compile(r"[\u4e00-\u9fff]")


def detect_script_route(text: str) -> Literal["kr", "zh", "en"]:
    """Route text to specialized Korean, Chinese/Multilingual, or English financial model."""
    if _HANGUL_RE.search(text or ""):
        return "kr"
    if _CJK_RE.search(text or ""):
        return "zh"
    return "en"


class LocalFinBertClassifier:
    """Lazy-loaded single HuggingFace financial/multilingual classifier (CUDA if available)."""

    def __init__(self, backend_kind: Literal["finbert", "kr_finbert", "zh_finbert"] = "finbert") -> None:
        self.backend_kind = backend_kind
        self.model_id = {
            "finbert": _FINBERT_ID,
            "kr_finbert": _KR_FINBERT_ID,
            "zh_finbert": _ZH_FINBERT_ID,
        }[backend_kind]
        self._tokenizer: Any = None
        self._model: Any = None
        self._device: str = "cpu"

    def _ensure_loaded(self) -> tuple[Any, Any]:
        if self._tokenizer is not None and self._model is not None:
            return self._tokenizer, self._model
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise ImportError(
                f"Transformer dependency missing for '{self.backend_kind}' ({self.model_id}). "
                f"Install via `.venv\\Scripts\\pip.exe install torch transformers sentencepiece`."
            ) from exc

        self._device = "cuda" if torch.cuda.is_available() else "cpu"
        try:
            tok = AutoTokenizer.from_pretrained(self.model_id, local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(self.model_id, local_files_only=True)
        except OSError:
            tok = AutoTokenizer.from_pretrained(self.model_id)
            mdl = AutoModelForSequenceClassification.from_pretrained(self.model_id)
        mdl.to(self._device)
        mdl.eval()
        self._tokenizer = tok
        self._model = mdl
        return tok, mdl

    @staticmethod
    def _scores_to_result(
        scores: list[dict[str, Any]],
        *,
        post_id: str,
        ticker: str,
        backend: str,
        model_id: str,
        created_at_utc: datetime,
        relevance: float = 0.85,
        text: str = "",
        temperature: float = 1.25,
    ) -> SentimentResult:
        raw_probs: dict[str, float] = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        for item in scores:
            lbl = str(item.get("label") or "").strip().lower()
            p = float(item.get("score") or 0.0)
            if lbl in ("positive", "pos", "label_2"):
                raw_probs["positive"] = p
            elif lbl in ("negative", "neg", "label_0"):
                raw_probs["negative"] = p
            elif lbl in ("neutral", "neu", "label_1"):
                raw_probs["neutral"] = p

        cal_probs = temperature_scale_probs(raw_probs, temperature=temperature)
        signed = cal_probs["positive"] - cal_probs["negative"]
        max_lbl = max(cal_probs.items(), key=lambda kv: kv[1])[0]
        stance: Literal["bullish", "neutral", "bearish"] = {
            "positive": "bullish",
            "neutral": "neutral",
            "negative": "bearish",
        }[max_lbl]
        cal_conf = max(cal_probs.values()) if cal_probs else 0.5
        ent = compute_prob_entropy(cal_probs["positive"], cal_probs["neutral"], cal_probs["negative"])
        return SentimentResult(
            post_id=post_id,
            ticker=ticker,
            backend=backend,
            model_version=model_id,
            prompt_version="hf-v2",
            stance=stance,
            score=round(max(-1.0, min(1.0, signed)), 4),
            confidence=round(max(0.0, min(1.0, cal_conf)), 4),
            prob_bullish=round(cal_probs["positive"], 4),
            prob_neutral=round(cal_probs["neutral"], 4),
            prob_bearish=round(cal_probs["negative"], 4),
            entropy=ent,
            calibrated_confidence=round(cal_conf, 4),
            text_hash=compute_text_hash(text),
            relevance=round(relevance, 3),
            is_opinion=True,
            is_rumor=False,
            is_promo=False,
            sarcasm_suspected=bool(_SARCASM_RE.search(text or "")),
            text_en="",
            created_at_utc=created_at_utc,
        )

    def classify_batch(
        self,
        items: list[tuple[str, str, str, datetime, float]],
        *,
        backend_label: str | None = None,
        max_length: int = 256,
        batch_size: int = 32,
    ) -> list[SentimentResult]:
        """Classify a batch of `(post_id, ticker, text, created_at_utc, relevance)` items."""
        if not items:
            return []
        import torch

        tok, mdl = self._ensure_loaded()
        id2label = getattr(mdl.config, "id2label", None) or {}
        # Length-sort minimizes CPU padding inside each micro-batch, then restores original order.
        ordered_idx = sorted(range(len(items)), key=lambda i: len(items[i][2]))
        out: list[SentimentResult | None] = [None] * len(items)

        with torch.inference_mode():
            for start in range(0, len(ordered_idx), batch_size):
                chunk_indices = ordered_idx[start : start + batch_size]
                texts = [items[i][2][:1500] for i in chunk_indices]
                enc = tok(
                    texts,
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc = {k: v.to(self._device) for k, v in enc.items()}
                logits = mdl(**enc).logits
                probs = torch.softmax(logits, dim=-1).detach().cpu().tolist()
                for orig_idx, prob_vec in zip(chunk_indices, probs):
                    pid, ticker, raw_txt, ts, rel = items[orig_idx]
                    sc_list = [
                        {"label": str(id2label.get(cls_idx, f"LABEL_{cls_idx}")), "score": float(p)}
                        for cls_idx, p in enumerate(prob_vec)
                    ]
                    route_t = _DEFAULT_TEMPERATURES.get(
                        {"finbert": "en", "kr_finbert": "kr", "zh_finbert": "zh"}.get(self.backend_kind, "zh"),
                        1.25,
                    )
                    out[orig_idx] = self._scores_to_result(
                        sc_list,
                        post_id=pid,
                        ticker=ticker,
                        backend=backend_label or self.backend_kind,
                        model_id=self.model_id,
                        created_at_utc=ts,
                        relevance=rel,
                        text=raw_txt,
                        temperature=route_t,
                    )

        return [r for r in out if r is not None]


class HybridLocalTransformerClassifier:
    """Two-layer multilingual sentiment router with optional selective Gemini/LLM escalation.

    Layer 1: Local HuggingFace router (`ProsusAI/finbert` -> EN, `snunlp/KR-FinBert-SC` -> KR,
    `hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2` -> ZH) + lexicon rescue + abstention gate.
    Layer 2 (when `llm_classifier` with `GEMINI_API_KEY` / `OPENAI_API_KEY` is provided):
    selectively escalates sarcastic, ambiguous, abstained, or colloquial low-confidence ZH/KR items
    to `CachedLLMClassifier` (`gemini-2.5-flash`) with deterministic SHA-256 disk caching.
    """

    def __init__(
        self,
        cache_path: Path = Path("data/cache/sentiment_hf_cache.jsonl"),
        *,
        enable_zh_rescue: bool = True,
        enable_kr_rescue: bool = True,
        enable_abstention: bool = True,
        min_relevance_for_stance: float = 0.45,
        min_calibrated_conf: float = 0.42,
        max_entropy: float = 1.04,
        llm_classifier: Any | None = None,
        hybrid_mode: Literal["local", "selective", "all"] = "selective",
        max_llm_escalations: int | None = 300,
    ) -> None:
        self.cache_path = cache_path
        self.enable_zh_rescue = enable_zh_rescue
        self.enable_kr_rescue = enable_kr_rescue
        self.enable_abstention = enable_abstention
        self.min_relevance_for_stance = min_relevance_for_stance
        self.min_calibrated_conf = min_calibrated_conf
        self.max_entropy = max_entropy
        self.llm_classifier = llm_classifier
        self.hybrid_mode = hybrid_mode
        self.max_llm_escalations = max_llm_escalations
        self._models: dict[str, LocalFinBertClassifier] = {}
        self._cache: dict[str, dict[str, Any]] = {}
        self.last_run_stats: dict[str, Any] = {}
        self._load_cache()

    def _should_escalate_to_llm(
        self,
        res: SentimentResult,
        text: str,
        route: Literal["kr", "zh", "en"],
        rel: float,
    ) -> tuple[bool, int]:
        """Return `(should_escalate, priority_rank)` (lower rank = escalated first)."""
        non_url = re.sub(r"\s+", " ", _URL_STRIP_RE.sub(" ", text or "")).strip()
        if len(non_url) < 8:
            return False, 99
        if self.hybrid_mode == "all":
            return True, 1
        if res.sarcasm_suspected or (
            res.is_abstained
            and res.abstain_reason in ("SARCASM_SUSPECTED", "HIGH_ENTROPY_AMBIGUOUS", "LOW_CALIBRATED_CONFIDENCE")
        ):
            return True, 0
        if route in ("zh", "kr") and res.stance == "neutral" and (res.calibrated_confidence or res.confidence) < 0.72 and rel >= 0.35:
            return True, 1
        if res.is_abstained and res.abstain_reason == "LOW_ENTITY_RELEVANCE" and rel >= 0.20:
            return True, 2
        return False, 99

    @staticmethod
    def _fuse_with_llm(res: SentimentResult, llm_res: SentimentResult, *, sarcasm: bool) -> SentimentResult:
        """Fuse Layer-1 HF output with Layer-2 Gemini/LLM classification preserving calibrated simplex."""
        if (
            llm_res.prob_bullish is not None
            and llm_res.prob_neutral is not None
            and llm_res.prob_bearish is not None
        ):
            lp = (llm_res.prob_bullish, llm_res.prob_neutral, llm_res.prob_bearish)
        else:
            lp = llm_stance_to_probs(llm_res.stance, llm_res.confidence)[:3]

        eff_sarcasm = bool(sarcasm or llm_res.sarcasm_suspected)
        has_hf_probs = (
            res.prob_bullish is not None
            and res.prob_neutral is not None
            and res.prob_bearish is not None
        )
        if eff_sarcasm or not has_hf_probs:
            pb, pn, pbr = lp
            blended_score = float(llm_res.score)
        else:
            pb = 0.80 * lp[0] + 0.20 * float(res.prob_bullish or 0.0)
            pn = 0.80 * lp[1] + 0.20 * float(res.prob_neutral or 0.0)
            pbr = 0.80 * lp[2] + 0.20 * float(res.prob_bearish or 0.0)
            tot = max(1e-9, pb + pn + pbr)
            pb, pn, pbr = pb / tot, pn / tot, pbr / tot
            blended_score = 0.80 * float(llm_res.score) + 0.20 * float(res.score)

        ent = compute_prob_entropy(pb, pn, pbr)
        eff_conf = max(float(llm_res.confidence), max(pb, pn, pbr))
        eff_rel = round(max(0.0, min(1.0, float(llm_res.relevance))), 3)

        is_abstained = False
        abstain_reason: str | None = None
        if llm_res.is_promo or eff_rel < 0.35:
            is_abstained = True
            abstain_reason = "LLM_PROMO_OR_OFFTOPIC"
        elif float(llm_res.confidence) < 0.42:
            is_abstained = True
            abstain_reason = "LLM_LOW_CONFIDENCE"

        return res.model_copy(
            update={
                "backend": "hf_hybrid",
                "model_version": f"{res.model_version}+{llm_res.model_version}",
                "prompt_version": f"hybrid-{res.prompt_version}+{llm_res.prompt_version}",
                "stance": llm_res.stance,
                "score": round(max(-1.0, min(1.0, blended_score)), 4),
                "confidence": round(min(1.0, eff_conf), 4),
                "prob_bullish": round(pb, 4),
                "prob_neutral": round(pn, 4),
                "prob_bearish": round(pbr, 4),
                "entropy": ent,
                "calibrated_confidence": round(min(1.0, eff_conf), 4),
                "is_abstained": is_abstained,
                "abstain_reason": abstain_reason,
                "relevance": eff_rel,
                "is_opinion": bool(llm_res.is_opinion),
                "is_rumor": bool(llm_res.is_rumor),
                "is_promo": bool(llm_res.is_promo),
                "sarcasm_suspected": eff_sarcasm,
                "text_en": str(llm_res.text_en or "")[:200],
            }
        )

    @staticmethod
    def cache_key(ticker: str, route: str, text: str) -> str:
        raw = f"{ticker}|{route}|hf_hybrid-v2|{text}".encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def _load_cache(self) -> None:
        if not self.cache_path.exists():
            return
        for line in self.cache_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if "cache_key" in rec and "payload" in rec:
                    self._cache[str(rec["cache_key"])] = rec["payload"]
            except Exception:
                continue

    def _append_cache(self, entries: list[tuple[str, dict[str, Any]]]) -> None:
        if not entries:
            return
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cache_path.open("a", encoding="utf-8") as f:
            for c_key, payload in entries:
                f.write(json.dumps({"cache_key": c_key, "payload": payload}, ensure_ascii=False) + "\n")
                self._cache[c_key] = payload

    def _get_model(self, route: Literal["kr", "zh", "en"]) -> LocalFinBertClassifier:
        if route not in self._models:
            kind: Literal["finbert", "kr_finbert", "zh_finbert"] = {
                "en": "finbert",
                "kr": "kr_finbert",
                "zh": "zh_finbert",
            }[route]
            self._models[route] = LocalFinBertClassifier(kind)
        return self._models[route]

    def classify_batch(
        self,
        items: list[tuple[str, str, str, datetime, float]],
    ) -> list[SentimentResult]:
        """Classify mixed-language batches cleanly using cache first, then GPU/CPU route batches."""
        results_by_idx: dict[int, SentimentResult] = {}
        uncached_by_route: dict[Literal["kr", "zh", "en"], list[tuple[int, str, str, str, str, datetime, float]]] = {
            "kr": [],
            "zh": [],
            "en": [],
        }

        for idx, (pid, ticker, text, ts, rel) in enumerate(items):
            route = detect_script_route(text)
            c_key = self.cache_key(ticker, route, text)
            if c_key in self._cache:
                p = self._cache[c_key]
                p_bull = p.get("prob_bullish")
                p_neut = p.get("prob_neutral")
                p_bear = p.get("prob_bearish")
                ent = p.get("entropy")
                cal_c = p.get("calibrated_confidence")
                results_by_idx[idx] = SentimentResult(
                    post_id=pid,
                    ticker=ticker,
                    backend="hf_hybrid",
                    model_version=str(p["model_version"]),
                    prompt_version=str(p.get("prompt_version") or "hf-v2"),
                    stance=p["stance"],
                    score=float(p["score"]),
                    confidence=float(p["confidence"]),
                    prob_bullish=float(p_bull) if p_bull is not None else None,
                    prob_neutral=float(p_neut) if p_neut is not None else None,
                    prob_bearish=float(p_bear) if p_bear is not None else None,
                    entropy=float(ent) if ent is not None else None,
                    calibrated_confidence=float(cal_c) if cal_c is not None else float(p["confidence"]),
                    text_hash=str(p.get("text_hash") or compute_text_hash(text)),
                    relevance=round(rel, 3),
                    is_opinion=True,
                    is_rumor=False,
                    is_promo=False,
                    sarcasm_suspected=bool(_SARCASM_RE.search(text or "")),
                    text_en="",
                    created_at_utc=ts,
                )
            else:
                uncached_by_route[route].append((idx, c_key, pid, ticker, text, ts, rel))

        chunk_size = 64
        for route, batch in uncached_by_route.items():
            if not batch:
                continue
            clf = self._get_model(route)
            # Sort by text length before slicing so CPU chunks pad evenly and flush incrementally.
            sorted_batch = sorted(batch, key=lambda rec: len(rec[4]))
            total_route = len(sorted_batch)
            for start in range(0, total_route, chunk_size):
                chunk = sorted_batch[start : start + chunk_size]
                clf_inputs = [(pid, tk, txt, ts, rel) for (_, _, pid, tk, txt, ts, rel) in chunk]
                preds = clf.classify_batch(clf_inputs, backend_label="hf_hybrid")
                chunk_cache: list[tuple[str, dict[str, Any]]] = []
                for (idx, c_key, _, _, raw_txt, _, _), res in zip(chunk, preds):
                    if not res.text_hash:
                        res = res.model_copy(update={"text_hash": compute_text_hash(raw_txt)})
                    results_by_idx[idx] = res
                    chunk_cache.append(
                        (
                            c_key,
                            {
                                "model_version": res.model_version,
                                "prompt_version": res.prompt_version,
                                "stance": res.stance,
                                "score": res.score,
                                "confidence": res.confidence,
                                "prob_bullish": res.prob_bullish,
                                "prob_neutral": res.prob_neutral,
                                "prob_bearish": res.prob_bearish,
                                "entropy": res.entropy,
                                "calibrated_confidence": res.calibrated_confidence,
                                "text_hash": res.text_hash,
                            },
                        )
                    )
                self._append_cache(chunk_cache)
                if total_route > chunk_size:
                    print(f"[hf_hybrid:{route}] {min(start + len(chunk), total_route)}/{total_route} scored & cached", flush=True)

        final_results: list[SentimentResult] = []
        for idx, (pid, ticker, text, ts, rel) in enumerate(items):
            res = results_by_idx[idx]
            route = detect_script_route(text)
            sarcasm = bool(res.sarcasm_suspected or _SARCASM_RE.search(text or ""))
            updates: dict[str, Any] = {}
            if sarcasm and not res.sarcasm_suspected:
                updates["sarcasm_suspected"] = True
            if not res.text_hash:
                updates["text_hash"] = compute_text_hash(text)

            # News-trained ZH / KR FinBERT collapses to `neutral` on forum slang; rescue only when clean & on-target.
            allow_rescue = (
                not sarcasm
                and rel >= self.min_relevance_for_stance
                and res.stance == "neutral"
                and ((route == "zh" and self.enable_zh_rescue) or (route == "kr" and self.enable_kr_rescue))
            )
            if allow_rescue:
                lx = classify_lexicon(post_id=pid, ticker=ticker, text=text, created_at_utc=ts)
                if lx.stance != "neutral" and lx.confidence >= 0.50 and not lx.sarcasm_suspected:
                    blended = max(-1.0, min(1.0, 0.75 * lx.score + 0.25 * res.score))
                    cal_c = max(res.calibrated_confidence or res.confidence, lx.calibrated_confidence or lx.confidence)
                    updates.update(
                        {
                            "stance": lx.stance,
                            "score": round(blended, 4),
                            "confidence": round(cal_c, 4),
                            "calibrated_confidence": round(cal_c, 4),
                            "prob_bullish": lx.prob_bullish if res.prob_bullish is None else round(0.75 * (lx.prob_bullish or 0.0) + 0.25 * res.prob_bullish, 4),
                            "prob_neutral": lx.prob_neutral if res.prob_neutral is None else round(0.75 * (lx.prob_neutral or 0.0) + 0.25 * res.prob_neutral, 4),
                            "prob_bearish": lx.prob_bearish if res.prob_bearish is None else round(0.75 * (lx.prob_bearish or 0.0) + 0.25 * res.prob_bearish, 4),
                            "prompt_version": f"hf-v2+{route}-lex",
                        }
                    )

            if updates:
                res = res.model_copy(update=updates)

            # Rule-based & uncertainty abstention gate
            if self.enable_abstention:
                abstain_reason: str | None = None
                if rel < self.min_relevance_for_stance:
                    abstain_reason = "LOW_ENTITY_RELEVANCE"
                elif sarcasm:
                    abstain_reason = "SARCASM_SUSPECTED"
                elif res.entropy is not None and res.entropy > self.max_entropy:
                    abstain_reason = "HIGH_ENTROPY_AMBIGUOUS"
                elif (res.calibrated_confidence or res.confidence) < self.min_calibrated_conf:
                    abstain_reason = "LOW_CALIBRATED_CONFIDENCE"

                if abstain_reason is not None:
                    res = res.model_copy(
                        update={
                            "is_abstained": True,
                            "abstain_reason": abstain_reason,
                        }
                    )

            final_results.append(res)

        llm_active = (
            self.llm_classifier is not None
            and getattr(self.llm_classifier, "provider", "none") != "none"
            and self.hybrid_mode != "local"
        )
        stats: dict[str, Any] = {
            "total": len(final_results),
            "hybrid_mode": self.hybrid_mode if llm_active else "local",
            "llm_provider": getattr(self.llm_classifier, "provider", "none") if llm_active else "none",
            "llm_model": getattr(self.llm_classifier, "model_version", "none") if llm_active else "none",
            "llm_escalated": 0,
            "llm_rescued_from_abstain": 0,
            "llm_rejected_offtopic": 0,
            "llm_errors": 0,
        }

        if llm_active and final_results:
            candidates: list[tuple[int, int]] = []
            for idx, ((pid, ticker, text, ts, rel), res) in enumerate(zip(items, final_results)):
                route = detect_script_route(text)
                esc, prio = self._should_escalate_to_llm(res, text, route, rel)
                if esc:
                    candidates.append((prio, idx))

            candidates.sort(key=lambda pair: (pair[0], pair[1]))
            if self.max_llm_escalations is not None and self.hybrid_mode != "all":
                candidates = candidates[: max(0, int(self.max_llm_escalations))]

            known_secrets = list(getattr(self.llm_classifier, "known_secrets", []) or [])
            consecutive_errors = 0
            for _, idx in candidates:
                pid, ticker, text, ts, _ = items[idx]
                layer1_res = final_results[idx]
                sarcasm = bool(layer1_res.sarcasm_suspected or _SARCASM_RE.search(text or ""))
                try:
                    llm_res = self.llm_classifier.classify(
                        post_id=pid,
                        ticker=ticker,
                        text=text,
                        created_at_utc=ts,
                    )
                    consecutive_errors = 0
                    fused = self._fuse_with_llm(layer1_res, llm_res, sarcasm=sarcasm)
                    final_results[idx] = fused
                    stats["llm_escalated"] += 1
                    if layer1_res.is_abstained and not fused.is_abstained:
                        stats["llm_rescued_from_abstain"] += 1
                    elif fused.abstain_reason == "LLM_PROMO_OR_OFFTOPIC":
                        stats["llm_rejected_offtopic"] += 1
                except QuotaExhaustedLLMError as exc:
                    stats["llm_errors"] += 1
                    stats["llm_quota_exhausted"] = True
                    log.warning("Stopping Layer-2 LLM escalation due to quota exhaustion: %s", redact(str(exc), known_secrets))
                    break
                except Exception as exc:
                    stats["llm_errors"] += 1
                    consecutive_errors += 1
                    log.warning("Layer-2 LLM escalation fallback to Layer-1 HF (%s): %s", ticker, redact(str(exc), known_secrets))
                    if consecutive_errors >= 5:
                        stats["llm_quota_exhausted"] = True
                        log.warning("Stopping Layer-2 LLM escalation after %d consecutive errors.", consecutive_errors)
                        break

        self.last_run_stats = stats
        return final_results
