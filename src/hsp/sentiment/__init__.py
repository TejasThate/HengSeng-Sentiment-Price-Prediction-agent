"""Hybrid multilingual sentiment classification, weighting, aggregation, and gold evaluation."""

from hsp.sentiment.gold import (
    evaluate_sentiment_predictions,
    sample_blind_gold_set,
    sample_gold_evaluation_set,
)
from hsp.sentiment.hf_models import (
    HybridLocalTransformerClassifier,
    LocalFinBertClassifier,
    detect_script_route,
)
from hsp.sentiment.lexicon import (
    classify_lexicon,
    extract_post_position,
    score_news_relevance,
    stance_to_position,
    summarize_ticker_positions,
)
from hsp.sentiment.llm import CachedLLMClassifier
from hsp.sentiment.models import BucketSentiment, SentimentResult
from hsp.sentiment.weighting import aggregate_sentiment_buckets, compute_age_normalised_engagement

__all__ = [
    "BucketSentiment",
    "CachedLLMClassifier",
    "HybridLocalTransformerClassifier",
    "LocalFinBertClassifier",
    "SentimentResult",
    "aggregate_sentiment_buckets",
    "classify_lexicon",
    "compute_age_normalised_engagement",
    "detect_script_route",
    "evaluate_sentiment_predictions",
    "extract_post_position",
    "sample_blind_gold_set",
    "sample_gold_evaluation_set",
    "score_news_relevance",
    "stance_to_position",
    "summarize_ticker_positions",
]
