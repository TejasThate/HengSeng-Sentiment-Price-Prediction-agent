# Gold Sentiment Annotation Rubric (`rubric-v2.1`)

This document defines the standardized labeling protocol and pre-sampling hygiene applied to the 75-item stratified gold evaluation set ([`reports/generated/gold_eval_75_v1.csv`](../reports/generated/gold_eval_75_v1.csv)) and future held-out evaluation batches.

## 0. Pre-Sampling Hygiene (For Clean Un-Diluted Holdout Batches)

Before drawing a blinded sample via `hsp gold-blind`:
1. **Bare-URL & Short-Stub Removal (`exclude_bare_urls = True`):** Strip hyperlinks (`https?://...`) and exclude rows containing `< 4` non-URL characters so unopinionated raw links (`https://naver.me/...`) or `1–2`-character emoji/slang stubs do not inflate `neutral`.
2. **Pre-Sample Entity Hygiene (`exclude_wrong_entity = True`):** Verify that keyword- or link-matched Telegram/Exa items contain a genuine URL-free ticker/company alias match for `matched_ticker` rather than matching solely via domain names (e.g., `premium.naver.com`).
3. **Disjoint Holdout Enforcement (`--exclude-csv`):** Exclude `post_id`s from prior labeled batches when generating a fresh unseen test batch.

## 1. 5-Rule Annotation Protocol

1. **Target Verification (`target_check`):**
   - Confirm the post/article actually discusses `matched_ticker`.
   - If the text is off-target (sibling company, unrelated macro news matching a domain string, or multi-company spam with no focus on `matched_ticker`), set `is_wrong_entity = true` and `gold_stance = wrong_entity` instead of labeling it `neutral`.
2. **Stance (`gold_stance` — Expected Price Direction, Not Mood):**
   - Label expected directional impact on `matched_ticker` over the next `1–5` sessions: `bullish`, `neutral`, or `bearish`.
   - Do **not** score emotional venting, political complaints, or product banter unless an explicit price/earnings/demand implication for `matched_ticker` is stated.
3. **Neutral, Ambiguity & Pre-Registered Tie-Breakers (`is_uncertain`):**
   - Use `neutral` when there is no actionable directional claim, the item is purely factual press indexing without directional surprise, or bullish/bearish evidence is genuinely balanced.
   - **Pre-Registered Rule 3.1 — Analyst Target Price Revision vs. Reiterated Rating:** When a broker headline simultaneously *cuts or raises* a price target/EPS estimate while *reiterating* the opposing directional rating (e.g., *"cuts target price, keeps Buy/Overweight"* without a fresh earnings/guidance surprise), label consistently as **`neutral`** (balanced institutional catalyst) and set `is_uncertain = true`. Apply this rule identically across every broker note before checking any model outputs.
   - Set `is_uncertain = true` whenever ambiguity remains high rather than silently guessing.
4. **Linguistic Context Flags:**
   - Record boolean indicators (`has_sarcasm`, `has_negation`, `has_quote`, `is_conditional`, `depends_on_parent`) when polarity flips or depends on thread context. Never invent missing thread context.
5. **Text-Anchored Rationale & Blinding:**
   - Record a concise `evidence_rationale` tied directly to the post text (preserving key foreign-language terms + brief English gloss where needed).
   - Human raters **must never view HF/FinBERT or lexicon predictions** while labeling.

## 2. Human Verification & AI-Assistance Disclosure

- **Provenance of `gold-75-v1`:** The initial 75-item evaluation set ([`reports/generated/gold_eval_75_v1.csv`](../reports/generated/gold_eval_75_v1.csv); `31 neutral`, `25 bullish`, `19 bearish`) was drafted using Claude Code assistance (`annotator_id = human_verified_claude_draft`, `llm_assisted_drafting = true`) and reviewed/verified by the author against source texts without viewing HF/FinBERT model outputs. Because `gold-75-v1` includes pre-filter bare links (`4` URL-only items), `3` flagged off-target rows (`G021`, `G022`, `G041`), and single-reviewer/AI-assisted provenance (`inter_annotator_kappa_available = false`), its accuracy (`67.1%`, `n = 73`) should be treated strictly as a baseline diagnostic rather than an independent human benchmark.
- **Standard for Future Releases:** Reserve formal sentiment accuracy claims for a **fresh, bare-URL-filtered holdout of $\ge 100$ items per language** (`hsp gold-blind --n-per-lang 100 --exclude-csv reports/generated/gold_eval_75_v1.csv --out data/gold/gold_holdout_clean.csv`) paired with a **natural-prevalence slice**, labeled purely by humans (**two independent raters** for Korean and ambiguous items, reporting pre-adjudication agreement / Krippendorff's $\alpha$).
