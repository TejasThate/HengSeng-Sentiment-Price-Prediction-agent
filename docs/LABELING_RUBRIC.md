# Gold Sentiment Annotation Rubric (`rubric-v2`)

This document defines the standardized labeling rules applied to the 75-item stratified gold evaluation set ([`reports/generated/gold_eval_75_v1.csv`](../reports/generated/gold_eval_75_v1.csv)) and future held-out evaluation batches.

## 5-Rule Protocol

1. **Target Verification (`target_check`):**
   - Confirm the post/article actually discusses the matched stock ticker (`matched_ticker`).
   - If the match is off-target (e.g., sibling company, unrelated news containing a URL domain like `premium.naver.com`, or general market spam), mark `is_wrong_entity = true` and `gold_stance = wrong_entity` instead of folding it into sentiment polarity.
2. **Stance (`gold_stance` — Expected Price Direction, Not Mood):**
   - Label expected directional impact on the target stock over the next 1–5 sessions: `bullish`, `neutral`, or `bearish`.
   - Do **not** label general macro complaints, humor, or emotional tone unless tied to expected stock performance.
3. **Neutral & Uncertainty Flag (`is_uncertain`):**
   - Use `neutral` when there is no actionable directional claim, the content is purely descriptive/factual without catalyst bias, or bullish/bearish evidence is genuinely balanced.
   - Set `is_uncertain = true` whenever ambiguity remains high rather than forcing a borderline item into a directional label without noting uncertainty.
4. **Linguistic Context Flags:**
   - Record boolean indicators (`has_sarcasm`, `has_negation`, `has_quote`, `is_conditional`, `depends_on_parent`) when the surface sentiment must be flipped or discounted by irony, negation, hypotheticals, or missing parent-thread context. Never invent missing thread context.
5. **Text-Anchored Rationale & Blinding:**
   - Require a concise `evidence_rationale` tied directly to the post text (preserving key foreign-language terms + brief English gloss where helpful).
   - Annotators **must never view model predictions or scores** before finalizing labels.

## Current Limitations & Recommended Next Collection (Human-Data Boundary)

- **Single-Annotator Status (`n = 75`):** The current 75-item public gold set (`25 EN`, `25 KR`, `25 ZH`) was reviewed by one human annotator without an independent second human annotator; therefore no synthetic pre-adjudication Krippendorff's $\alpha$ or inter-annotator Cohen's $\kappa$ is fabricated.
- **Sample Size & Prevalence:** Before trusting automated sentiment overlays in production, expand to **$\ge 100$ examples per language** from an independent future time window with two independent labelers for all Korean and ambiguous items, plus a **natural-prevalence holdout** alongside the source/language-balanced evaluation slice.
