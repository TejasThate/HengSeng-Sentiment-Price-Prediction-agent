"""Optional local HuggingFace domain cross-check adapters (ProsusAI/finbert, snunlp/KR-FinBert-SC)."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from hsp.sentiment.models import SentimentResult

_FINBERT_ID = "ProsusAI/finbert"
_KR_FINBERT_ID = "snunlp/KR-FinBert-SC"
_XLM_ID = "cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual"


class LocalFinBertClassifier:
    """Lazy-loaded HuggingFace sentiment classifier selecting CUDA when available."""

    def __init__(self, backend_kind: Literal["finbert", "kr_finbert", "xlm_roberta"] = "finbert") -> None:
        self.backend_kind = backend_kind
        self.model_id = {
            "finbert": _FINBERT_ID,
            "kr_finbert": _KR_FINBERT_ID,
            "xlm_roberta": _XLM_ID,
        }[backend_kind]
        self._pipe: Any = None

    def _ensure_loaded(self) -> Any:
        if self._pipe is not None:
            return self._pipe
        try:
            import torch
            from transformers import pipeline
        except ImportError as exc:
            raise ImportError(
                f"Optional dependency missing for '{self.backend_kind}' ({self.model_id}). "
                f"Install via `.venv\\Scripts\\pip.exe install -e \".[ml]\"`."
            ) from exc

        device = 0 if torch.cuda.is_available() else -1
        self._pipe = pipeline(
            "text-classification",
            model=self.model_id,
            tokenizer=self.model_id,
            device=device,
            top_k=None,
            truncation=True,
            max_length=512,
        )
        return self._pipe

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
    ) -> SentimentResult:
        probs: dict[str, float] = {"positive": 0.0, "neutral": 0.0, "negative": 0.0}
        for item in scores:
            lbl = str(item.get("label") or "").lower()
            p = float(item.get("score") or 0.0)
            if lbl in ("positive", "pos", "label_2"):
                probs["positive"] = p
            elif lbl in ("negative", "neg", "label_0"):
                probs["negative"] = p
            elif lbl in ("neutral", "neu", "label_1"):
                probs["neutral"] = p

        signed = probs["positive"] - probs["negative"]
        max_lbl = max(probs.items(), key=lambda kv: kv[1])[0]
        stance: Literal["bullish", "neutral", "bearish"] = {
            "positive": "bullish",
            "neutral": "neutral",
            "negative": "bearish",
        }[max_lbl]
        conf = max(probs.values()) if probs else 0.5
        return SentimentResult(
            post_id=post_id,
            ticker=ticker,
            backend=backend,
            model_version=model_id,
            prompt_version="hf-v1",
            stance=stance,
            score=round(max(-1.0, min(1.0, signed)), 4),
            confidence=round(max(0.0, min(1.0, conf)), 4),
            relevance=round(relevance, 3),
            is_opinion=True,
            is_rumor=False,
            is_promo=False,
            sarcasm_suspected=False,
            text_en="",
            created_at_utc=created_at_utc,
        )

    def classify_batch(
        self,
        items: list[tuple[str, str, str, datetime, float]],
    ) -> list[SentimentResult]:
        """Classify a batch of `(post_id, ticker, text, created_at_utc, relevance)` items."""
        if not items:
            return []
        pipe = self._ensure_loaded()
        texts = [it[2][:1500] for it in items]
        raw_outputs = pipe(texts, batch_size=16)
        results: list[SentimentResult] = []
        for (pid, ticker, _, ts, rel), sc_list in zip(items, raw_outputs):
            if isinstance(sc_list, dict):
                sc_list = [sc_list]
            results.append(
                self._scores_to_result(
                    sc_list,
                    post_id=pid,
                    ticker=ticker,
                    backend=self.backend_kind,
                    model_id=self.model_id,
                    created_at_utc=ts,
                    relevance=rel,
                )
            )
        return results
