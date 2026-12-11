"""Hybrid multilingual sentiment classification, weighting, aggregation, and gold evaluation."""

from hsp.sentiment.gold import (
    GOLD_DATASET_VERSION,
    RUBRIC_VERSION,
    evaluate_korean_dev_vs_holdout,
    evaluate_sentiment_predictions,
    export_versioned_public_gold,
    sample_blind_gold_set,
    sample_gold_evaluation_set,
)
from hsp.sentiment.hf_models import (
    HybridLocalTransformerClassifier,
    LocalFinBertClassifier,
    detect_script_route,
    temperature_scale_probs,
)
from hsp.sentiment.lexicon import (
    classify_lexicon,
    compute_prob_entropy,
    compute_text_hash,
    extract_post_position,
    score_news_relevance,
    stance_to_position,
    summarize_ticker_positions,
)
from hsp.sentiment.llm import CachedLLMClassifier, llm_stance_to_probs
from hsp.sentiment.models import BucketSentiment, SentimentResult
from hsp.sentiment.weighting import aggregate_sentiment_buckets, compute_age_normalised_engagement

__all__ = [
    "BucketSentiment",
    "CachedLLMClassifier",
    "GOLD_DATASET_VERSION",
    "HybridLocalTransformerClassifier",
    "LocalFinBertClassifier",
    "RUBRIC_VERSION",
    "SentimentResult",
    "aggregate_sentiment_buckets",
    "classify_lexicon",
    "compute_age_normalised_engagement",
    "compute_prob_entropy",
    "compute_text_hash",
    "detect_script_route",
    "evaluate_korean_dev_vs_holdout",
    "evaluate_sentiment_predictions",
    "export_versioned_public_gold",
    "extract_post_position",
    "llm_stance_to_probs",
    "sample_blind_gold_set",
    "sample_gold_evaluation_set",
    "score_news_relevance",
    "stance_to_position",
    "summarize_ticker_positions",
    "temperature_scale_probs",
]
