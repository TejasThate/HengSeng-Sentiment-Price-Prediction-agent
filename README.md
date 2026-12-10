# HengSeng Sentiment Price-Prediction Agent (`hsp`)

Modular Python pipeline predicting **`n+1` (next trading-session close)** return & price across **HKEX (Hong Kong)** and **KRX (South Korea)** using **only official Apify actors and Exa news search**:
- **HKEX (`XHKG`):** `0700.HK` (Tencent), `9988.HK` (Alibaba), `1810.HK` (Xiaomi), `3690.HK` (Meituan), `1211.HK` (BYD) — sourced from **LIHKG**, **Telegram public channels** (`@clsvip`, `@bloombergzh` categorized strictly as institutional `research_news`/`news`, never mixed into retail sentiment), and **Exa News**.
- **KRX (`XKRX`):** `005930.KS` (Samsung Electronics), `000660.KS` (SK Hynix), `035420.KS` (NAVER), `035720.KS` (Kakao), `005380.KS` (Hyundai Motor) — sourced from **Naver Finance 종목토론실**, **Telegram public channels** (`@growthresearch`, `@ym_research`, `@FastStockNews`, `@yeouidostory2`), and **Exa News**.
- **Historical & Cross-Check Market Data:** `newpo/historical-stock-prices` (5y daily OHLCV) and `huggable_quote/krx-stock-scraper` / `parseforge/naver-finance-scraper` strictly via Apify.

> **Definition of `n+1` (`A-03`):** `n+1` strictly means the **next valid exchange trading-session close** computed via `exchange_calendars` (`XHKG` / `XKRX`) with `asof_utc = close[t]` and `available_at_utc <= asof_utc` enforcement.

---

## Sentiment Architecture & Design Notes

1. **Default Runtime (`--backend auto` → `hf_hybrid`, Zero Extra API Keys):**
   Requires **only `APIFY_TOKEN` and `EXA_API_KEY`**. Automatically routes every post & news article by script on GPU (CUDA) or CPU:
   - English → `ProsusAI/finbert`
   - Korean → `snunlp/KR-FinBert-SC` + general Naver technical/slang tie-breaker (`hf-v2+kr-lex`, rescuing hard-neutral collapses on forum terms like `데드크로스`, `하락장`, `작살`, `저평가`, `줍줍`)
   - Chinese / Cantonese / Mixed → `hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2` + Finance Lexicon tie-breaker (`hf-v2+zh-lex` rescues neutral collapse on Cantonese forum terms like `加倉`, `看好`, `升`, `大跌`; chosen at 409 MB over 1.11 GB `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` due to local `C:` disk space constraints).
   - **Calibration, Probability Logging & Abstention:** All transformer predictions persist temperature-scaled 3-class probabilities (`prob_bullish`, `prob_neutral`, `prob_bearish`), Shannon `entropy`, `calibrated_confidence`, URL-free entity `relevance`, and normalized `text_hash`, plus a rule/uncertainty abstention gate (`is_abstained`: low entity relevance `< 0.45`, sarcasm markers, `entropy > 1.04`, or `calibrated_confidence < 0.42`; `231 / 1,265` live items abstained rather than injecting noisy polarity).
   - Deterministic fallback (`--allow-fallback`) → Multilingual Finance Lexicon (`lexicon-v2`, used in offline fallback only).
2. **Position Extraction ("Position if any"):**
   Every ticker exposes two explicit `long` / `short` / `none` signals in the reports:
   - **Post Position:** Mined directly from post bodies across EN/KR/ZH/Cantonese (e.g., `"I'm long"`, `"buying"`, `"shorting"`, `매수`/`홀딩`/`공매도`, `買入`/`加倉`/`沽空` with explicit negation guards like `"not buying"` / `"唔會買"`), reporting net stance + `L/S` counts.
   - **Signal Position:** Derived causally from Support/Resistance geometry, 20/50d trend regime, and Bayesian-shrunk sentiment (`LONG_BIAS` → `long`, `SHORT_BIAS` → `short`, `FLAT` → `none`).
3. **Overlay Gating Policy:**
   Per out-of-sample ablation evidence, `PlusNews` is **disabled by default** (`allow_news_overlay=False`, as news degraded 7-session RMSE with `DM p = 0.035`), and `PlusSocial` is **gated off** in production `hsp predict` unless coverage meets `>= 3` active sessions and `>= 10` valid posts without truncation *and* OOS ablation proves significant RMSE reduction over `PriceOnly`.
4. **Optional Gemini LLM Cross-Check (`GEMINI_API_KEY`):**
   If `GEMINI_API_KEY` (or `OPENAI_API_KEY`) is set in `.env`, pass `--compare-llm` or `--backend llm` to run `gemini-2.5-flash` (`temperature=0`, `<untrusted_post>` prompt boundary) against the same inputs.
5. **Auditable Gold-Set Protocol (`rubric-v2.1`, Public Sanitized Export):**
   - Formal 5-rule protocol + pre-registered Rule 3.1 (*Target Revision vs Rating Reiterated*) documented in [`docs/LABELING_RUBRIC.md`](docs/LABELING_RUBRIC.md), exporting a privacy-safe public dataset [`reports/generated/gold_eval_75_v1.csv`](reports/generated/gold_eval_75_v1.csv) and SHA-256 provenance manifest [`reports/generated/gold_eval_manifest.json`](reports/generated/gold_eval_manifest.json).
   - Evaluates with strict 1-to-1 `(post_id, ticker)` uniqueness assertions, per-class P/R/F1, 3x3 confusion matrices, ECE/Brier calibration, selective accuracy/coverage, 95% Wilson/bootstrap CIs, and a chronological KR dev vs untouched holdout split via `hsp eval-gold` ([`reports/generated/gold_evaluation.json`](reports/generated/gold_evaluation.json), [`reports/generated/korean_error_analysis.json`](reports/generated/korean_error_analysis.json)).
   - For fresh holdout batches, `hsp gold-blind` automatically drops bare-URL-only posts (`< 4` non-URL characters), filters URL-domain false matches, excludes prior labeled `post_id`s (`--exclude-csv`), and embeds `rubric-v2.1` metadata columns directly.

---

## Empirical Results & Known Data Limitations (Honest Assessment)

### 1. Purged Walk-Forward, Panel Inference & 10-Day Sentiment Ablation (`reports/generated/metrics.json`)
Evaluated across `46` purged expanding folds (`embargo = 1`, `9,216` OOS observations, `10` candidate models) with **date-clustered panel standard errors** (eliminating cross-sectional dependence across the 10 correlated stocks) and **Benjamini-Hochberg FDR multiple-testing correction**:

| Model (5y Price-Core `v2`) | RMSE | $R^2_{\text{OS}}$ vs Zero | Dir Acc (Date-Clust $p$) | DM_clust vs Zero ($p$, BH $q$) | DM_clust vs AR1 ($p$, BH $q$) |
|---|---:|---:|---:|---:|---:|
| **`PriceCore_RandomForest`** | **0.028621** | **+0.00184** | 51.6% (`0.024`) | +0.30 (`0.763`, `1.000`) | +1.17 (`0.244`, `0.358`) |
| **`PriceCore_Ensemble_v2`** *(deployed)* | **0.028621** | **+0.00183** | 51.3% (`0.056`) | +0.33 (`0.740`, `1.000`) | +1.47 (`0.142`, `0.354`) |
| `PriceCore_HistGB` | 0.028635 | +0.00089 | 50.9% (`0.128`) | +0.29 (`0.768`, `1.000`) | +1.85 (`0.065`, `0.291`) |
| `PriceCore_ExtraTrees` | 0.028637 | +0.00073 | **51.8%** (`0.017`) | -0.02 (`0.987`, `1.000`) | +1.22 (`0.224`, `0.358`) |
| `PriceCore_Ridge` ($\alpha=10^4$) | 0.028645 | +0.00016 | 51.1% (`0.114`) | -0.21 (`0.837`, `1.000`) | +1.07 (`0.287`, `0.358`) |
| `ZeroReturn` | 0.028648 | +0.00000 | — | 0.00 (`1.000`, `1.000`) | +1.71 (`0.087`, `0.291`) |
| `HistoricalMean` | 0.028669 | -0.00146 | 50.3% (`0.416`) | -1.44 (`0.151`, `0.504`) | +1.14 (`0.254`, `0.358`) |
| `PriceCore_ElasticNet` | 0.028674 | -0.00185 | 50.5% (`0.322`) | -0.79 (`0.428`, `1.000`) | +0.15 (`0.881`, `0.979`) |
| `AR1` | 0.028690 | -0.00295 | 51.0% (`0.057`) | -1.71 (`0.087`, `0.437`) | 0.00 (`1.000`, `1.000`) |
| `EWMADrift` | 0.029111 | -0.03259 | 51.1% (`0.039`) | -3.72 (`0.000`, `0.002`) | -3.38 (`0.001`, `0.008`) |

- **Validation vs Untouched Final Test (`split = 2025-10-02`):**
  - *Validation (earliest 70%, `6,450` obs / `671` dates):* `PriceCore_Ensemble_v2` `RMSE = 0.025239`, $R^2_{\text{OS}} = -0.00543$ vs `ZeroReturn` `0.025171`.
  - *Untouched Test (latest 30%, `2,766` obs / `288` dates):* `PriceCore_Ensemble_v2` `RMSE = 0.035270`, $R^2_{\text{OS}} = +0.01036$, Dir Acc `52.4%` (`dir_clust p = 0.033`, `dm_clust vs AR1 = +1.87, p = 0.063`) vs `ZeroReturn` `0.035454`.
- **Per-Ticker Causal Conformal Intervals (`conformal.by_ticker`, 878–884 past-only steps/ticker):** Re-calibrating strictly on rolling past residuals yields `80.0%–81.5%` empirical 80% coverage (`9.80%` mean width on volatile `000660.KS` down to `4.99%` on `0700.HK`) and `90.0%–91.6%` 90% coverage across all 10 stocks.
- **10-Day Sentiment Overlay Ablation (`59` observations across `7` sessions):**
  - `PriceOnly`: RMSE **`0.022534`**, $R^2_{\text{OS}}$ **`+0.0369`**, Dir Acc **`54.2%`**, DM_clust vs Zero `+2.27` (`p = 0.064`)
  - `PlusSocial`: RMSE `0.023138`, $R^2_{\text{OS}}$ `-0.0154`, Dir Acc `52.5%`, DM_clust vs `PriceOnly` `-1.48` (`p = 0.190`)
  - `PlusNews`: RMSE `0.023579`, $R^2_{\text{OS}}$ `-0.0545`, Dir Acc `50.8%`, DM vs `PriceOnly` `-2.16` (`p = 0.035`)
  - `PlusBoth`: RMSE `0.023235`, $R^2_{\text{OS}}$ `-0.0240`, Dir Acc `52.5%`, DM vs `PriceOnly` `-2.11` (`p = 0.039`)
- **Plain Assessment:** While naive i.i.d. tests suggested significant gains over `AR1`, under strict **date-clustered panel tests and BH FDR adjustment**, `PriceCore_Ensemble_v2` does **not** establish a statistically significant RMSE improvement over `ZeroReturn` (`p = 0.740`) or `AR1` (`BH q = 0.354`). Furthermore, in the 7-session sentiment slice, `PriceOnly` outperformed all sentiment overlays—justifying keeping `PlusNews` disabled and `PlusSocial` gated off until a longer holdout shows a statistically verified improvement.

### 2. Auditable Gold Validation (`gold_eval_75_v1.csv`, `n = 73` Matched) & Korean Dev/Holdout Analysis
Evaluated strictly via 1-to-1 `(post_id, ticker)` joins ([`reports/generated/gold_eval_75_v1.csv`](reports/generated/gold_eval_75_v1.csv), [`reports/generated/gold_eval_manifest.json`](reports/generated/gold_eval_manifest.json)). Two of the 75 blind rows (`2e73c5f4...`, `369995ed...` on `1211.HK`) failed the `EMPTY_MESSAGE` data-quality quarantine and are excluded cleanly (`n_matched = 73`, `n_unmatched = 2`):

| Slice (`hf_hybrid` + Abstain + Rescue) | $n$ | Accuracy (95% Wilson CI) | Macro-F1 (95% Boot CI) | Cohen's $\kappa$ | SelCov% / ECE |
|---|---:|---|---|---:|---:|
| **OVERALL** | **73** | **67.1%** `[55.7%, 76.8%]` | **0.671** `[0.556, 0.776]` | **0.503** | 75.3% / 0.206 |
| `lang = en` (`ProsusAI/finbert`) | 25 | **68.0%** `[48.4%, 82.8%]` | **0.682** `[0.476, 0.856]` | 0.519 | 80.0% / 0.181 |
| `lang = kr` (`KR-FinBert-SC` + KR rescue) | 25 | **64.0%** `[44.5%, 79.8%]` | **0.636** `[0.420, 0.804]` | **0.458** | 80.0% / 0.235 |
| `lang = zh` (`hw2942` + ZH rescue) | 23 | **69.6%** `[49.1%, 84.4%]` | **0.683** `[0.448, 0.858]` | 0.535 | 65.2% / 0.291 |

- **By Source:** `telegram` **`90.0%`** (`n=10`, ECE `0.173`), `lihkg` **`70.0%`** (`n=10`), `naver` **`66.7%`** (`n=12`, up from `33.3%`, Macro-F1 **`0.676`**), `exa_news` **`61.0%`** (`n=41`, Macro-F1 `0.570`).
- **Chronological Korean Dev vs Untouched Holdout ([`reports/generated/korean_error_analysis.json`](reports/generated/korean_error_analysis.json)):**
  - `kr_finbert_raw`: `60.0%` (`0.579` F1, `ECE = 0.385`) on earlier dev (`n = 15`) → **`30.0%`** (`0.288` F1, `ECE = 0.626`) on untouched later holdout (`n = 10`).
  - `kr_finbert_plus_lex_abstain`: `66.7%` (`0.615` F1, `ECE = 0.288`, `80%` cov) on dev → **`50.0%`** (`0.467` F1, `ECE = 0.391`, `100%` cov) on untouched holdout (full-KR `60.0% / 0.595`, `ECE = 0.227`).
- **Annotation Limitations (`rubric-v2.1`):** The current 75-item set (`gold-75-v1`) was drafted with Claude Code assistance (`annotator_id = human_verified_claude_draft`, `llm_assisted_drafting = true`) and reviewed against post text without viewing HF/FinBERT predictions (no second independent human annotator / inter-annotator $\kappa$). It also precedes the bare-URL pre-filter (`4` raw links, `3` flagged off-target rows `G021`/`G022`/`G041`), and carries wide CIs on `n=25` slices. Formal future validation requires expanding to $\ge 100$/language on bare-URL-filtered holdouts (`hsp gold-blind --n-per-lang 100 --exclude-csv reports/generated/gold_eval_75_v1.csv`) labeled purely by hand (two independent raters for KR & edge cases), plus a natural-prevalence slice per [`docs/LABELING_RUBRIC.md`](docs/LABELING_RUBRIC.md).

### 3. Reconciled Pipeline Counts (`run_manifest.json`), Data Invariants & `1810.HK` Exclusion
All tables synchronize through [`reports/generated/run_manifest.json`](reports/generated/run_manifest.json) (`data_snapshot_id = 456cec03029672eb`) and [`reports/generated/data_quality_report.json`](reports/generated/data_quality_report.json):
- **Reconciled Social Funnel:** `939` raw rows − `11` duplicates − `18` spam − `4` quarantined `EMPTY_MESSAGE` (`1 HIGH_SPAM_SCORE` overlaps spam) = **`906` valid unique social posts** (`58 lihkg + 677 naver + 171 telegram == 906`), paired with **`359` Exa news** (`249` high-confidence, `110` low-confidence excluded from primary signals) = **`1,265` scored items** (`231` abstained).
- **Market Bar Validation Invariants (`12,261` bars):** `0` duplicate `(ticker, session_date, interval, source)` keys, `0` non-session calendar rows, `0` naive timestamps, `0` OHLC-ordering violations or clamped vendor rows, `0` negative volumes, `0` unadjusted split jumps (`106` historical zero-volume bars logged).
- **`1810.HK` (Xiaomi) Social Exclusion & Naver Truncation:** Live LIHKG scrapes yielded `0` standalone retail threads for `1810.HK`, and HK Telegram groups failed accessibility checks; `1810.HK` remains `MISSING / INSUFFICIENT_SOCIAL`. Naver scraper (`hgservices/naver-stock-discussion-scraper`) is verified newest-first `maxResults` without cursor pagination (`500`-item `TRUNCATED` flag sets `has_truncated_source = True`).

| Source | Valid Posts | UTC Timestamps | Likes | Views | Reposts | Author Followers |
|---|---:|---:|---:|---:|---:|---:|
| `lihkg` | 58 | 58 / 58 (100%) | 58 / 58 (100%) | 0 / 58 (N/A) | 0 / 58 (N/A) | 0 / 58 (N/A) |
| `naver` | 677 | 677 / 677 (100%) | 677 / 677 (100%) | 677 / 677 (100%) | 0 / 677 (N/A) | 0 / 677 (N/A) |
| `telegram` | 171 | 171 / 171 (100%) | 171 / 171 (100%) | 171 / 171 (100%) | 0 / 171 (N/A) | 171 / 171 *(channel subscribers)* |

---

## Live `n+1` Verification Results (Two Prospective Audits — Never Retroactively Altered)

- **Append-only forecast ledger:** [`reports/generated/prediction_ledger.jsonl`](reports/generated/prediction_ledger.jsonl) (`20` records: `1..10` `v1` for `2026-12-08`; `11..20` `v2` for `2026-12-09` written cleanly **before** fetching `2026-12-09` closes; SHA-256 chain `OK=True`).
- **Append-only realized verification ledger:** [`reports/generated/realized_checks.jsonl`](reports/generated/realized_checks.jsonl) (`30` entries, SHA-256 chain `OK=True`, all finalized bars fetched post-settlement cutoff `XKRX 06:50 UTC` / `XHKG 08:20 UTC`).

### Session 2 — `v2` Prospective Audit (`target_session = 2026-12-09`, Locked In Pre-Fetch)

| Exchange | Ticker | Last Close (`12-08`) | Predicted Close (`12-09`) | Actual Close (`12-09`) | Price Error | Abs Err% | Direction | 80% Conformal Band | 90% Band |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| HKEX | `0700.HK` | 349.40 | 348.29 (-0.32%) | 347.60 (-0.52%) | -0.69 | **0.20%** | **HIT** | **IN** `[337.56 .. 359.37]` | **IN** |
| HKEX | `1211.HK` | 55.00 | 54.99 (-0.01%) | 53.45 (-2.82%) | -1.54 | 2.89% | **HIT** | **IN** `[52.81 .. 57.26]` | **IN** |
| HKEX | `1810.HK` | 24.96 | 24.95 (-0.03%) | 24.66 (-1.20%) | -0.29 | 1.18% | **HIT** | **IN** `[23.82 .. 26.13]` | **IN** |
| HKEX | `3690.HK` | 67.80 | 67.74 (-0.09%) | 67.20 (-0.88%) | -0.54 | **0.80%** | **HIT** | **IN** `[64.85 .. 70.76]` | **IN** |
| HKEX | `9988.HK` | 85.80 | 85.72 (-0.10%) | 85.80 (+0.00%) | +0.08 | **0.10%** | **MISS** *(flat)* | **IN** `[82.49 .. 89.07]` | **IN** |
| KRX | `000660.KS` | 1,270,000 | 1,271,343 (+0.11%) | 1,229,000 (-3.23%) | -42,343 | 3.45% | **MISS** | **IN** `[1,188,077 .. 1,360,444]` | **IN** |
| KRX | `005380.KS` | 270,500 | 269,533 (-0.36%) | 274,500 (+1.48%) | +4,967 | 1.81% | **MISS** | **IN** `[257,245 .. 282,408]` | **IN** |
| KRX | `005930.KS` | 187,000 | 187,317 (+0.17%) | 182,400 (-2.46%) | -4,917 | 2.70% | **MISS** | **IN** `[178,442 .. 196,633]` | **IN** |
| KRX | `035420.KS` | 162,900 | 163,732 (+0.51%) | 163,700 (+0.49%) | -32 | **0.02%** | **HIT** | **IN** `[157,627 .. 170,073]` | **IN** |
| KRX | `035720.KS` | 31,250 | 31,062 (-0.60%) | 31,200 (-0.16%) | +138 | **0.44%** | **HIT** | **IN** `[29,966 .. 32,197]` | **IN** |

- **`v2` (`12-09`) Summary vs `v1` (`12-08`):** Direction accuracy **doubled (`3/10` → `6/10` = `60.0%`)**, mean absolute price error **fell 36% (`2.13%` → `1.36%`, with `0.02%` on `035420.KS`, `0.10%` on `9988.HK`, `0.20%` on `0700.HK`, `0.44%` on `035720.KS`, `0.80%` on `3690.HK`)**, and **`10 / 10` (`100%`)** settled cleanly inside both 80% and 90% conformal uncertainty intervals (`20 / 20` cumulative across both live sessions).

### Session 1 — `v1` Baseline Archive (`target_session = 2026-12-08`, Preserved Unchanged)

| Exchange | Ticker | Last Close (`12-07`) | Predicted Close (`12-08`) | Actual Close (`12-08`) | Price Error | Abs Err% | Direction | 80% Conformal Band | 90% Band |
|---|---|---:|---:|---:|---:|---:|---|---|---|
| HKEX | `0700.HK` | 339.20 | 338.89 (-0.09%) | 349.40 (+2.96%) | +10.51 | 3.01% | **MISS** | **IN** `[328.62 .. 349.49]` | **IN** |
| HKEX | `1211.HK` | 56.45 | 56.30 (-0.26%) | 55.00 (-2.60%) | -1.30 | 2.37% | **HIT** | **IN** `[54.19 .. 58.49]` | **IN** |
| HKEX | `1810.HK` | 24.20 | 24.24 (+0.15%) | 24.96 (+3.09%) | +0.72 | 2.90% | **HIT** | **IN** `[23.15 .. 25.38]` | **IN** |
| HKEX | `3690.HK` | 66.05 | 66.02 (-0.05%) | 67.80 (+2.62%) | +1.78 | 2.63% | **MISS** | **IN** `[63.23 .. 68.93]` | **IN** |
| HKEX | `9988.HK` | 84.55 | 84.45 (-0.12%) | 85.80 (+1.47%) | +1.35 | 1.57% | **MISS** | **IN** `[81.25 .. 87.77]` | **IN** |
| KRX | `000660.KS` | 1,234,000 | 1,227,684 (-0.51%) | 1,270,000 (+2.88%) | +42,316 | 3.33% | **MISS** | **IN** `[1,135,552 .. 1,327,292]` | **IN** |
| KRX | `005380.KS` | 268,000 | 267,586 (-0.15%) | 270,500 (+0.93%) | +2,914 | 1.08% | **MISS** | **IN** `[255,865 .. 279,845]` | **IN** |
| KRX | `005930.KS` | 185,500 | 184,714 (-0.42%) | 187,000 (+0.81%) | +2,286 | 1.22% | **MISS** | **IN** `[175,641 .. 194,257]` | **IN** |
| KRX | `035420.KS` | 161,300 | 159,572 (-1.08%) | 162,900 (+0.99%) | +3,328 | 2.04% | **MISS** | **IN** `[153,177 .. 166,234]` | **IN** |
| KRX | `035720.KS` | 30,850 | 30,896 (+0.15%) | 31,250 (+1.29%) | +354 | 1.13% | **HIT** | **IN** `[29,830 .. 32,001]` | **IN** |

- *Caveat: 10 tickers per session are single-day operational checks only; the 5-year purged walk-forward scorecard (`9,206` OOS observations across `46` folds) provides the statistical validation.*

---

## Apify Actors, Exa & Submission Reproduction

| Exchange | Stream | Actor / API Slug | Canonical Actor ID |
|---|---|---|---|
| HKEX | LIHKG (Search + Finance Board) | `claude_code_reviewer/lihkg-scraper-en` *(fallback `pwCnD34epqg3YfeMB`)* | `PJDFRxJdpPknN9nYn` |
| HKEX | LIHKG (Megathread Replies) | `thescrapelab/lihkg-posts-replies` | `LglGOvjs9zaGTR2vi` |
| HKEX / KRX | Telegram (Public Channels) | `pomlabs/telegram-channel-scraper` *(fallback `GEt2zRzZxbWqVpjhx`)* | `hcagb7uhGdnhn2kmd` |
| KRX | Naver 종목토론실 (Primary) | `hgservices/naver-stock-discussion-scraper` | `xXFbG2oX6UpaPtcTC` |
| HKEX / KRX | Historical Daily OHLCV (5y) | `newpo/historical-stock-prices` | `YWZJS3JOlxhGhb9io` |
| KRX | KRX OHLCV Cross-Check (10d) | `huggable_quote/krx-stock-scraper` | `fOzr1Krr5KqS139By` |
| KRX | Naver Finance Cross-Check | `parseforge/naver-finance-scraper` | `hfcdSLPz4pVMWKqyo` |
| HKEX / KRX | Financial News (10d) | `exa.com` (`exa-py` search + highlights) | `exa-py` |

- **Note on Tavily:** `Technical Requirements` in the assignment PDF requires only **Apify** and **Exa**; `tavily` appears only in the submission header and remains disabled by default (`tavily.enabled: false`).
- **Tokens & Privacy:** `.env`, raw scraped text (`data/raw/`), author PII (hashed via salted SHA-256 in `author_hash`), and `data/*.duckdb` are git-ignored and excluded from the repo. Sanitized HTML visual reports ([`reports/generated/`](reports/generated/)) and aggregated sample datasets ([`data/sample/`](data/sample/)) are committed so reviewers can inspect results offline without spending Apify credits. Send temporary API tokens via email only (`gilad@crowdwisdomtrading.com`) and rotate after review.

---

## Quickstart & CLI Reference

1. **Install & test offline suite (`pytest` mocks HF inference for speed; live 1,265-item transformer scoring was verified separately via `hsp score-sentiment`):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   pytest -v
   ```
2. **Inspect sanitized offline outputs without API keys:**
   - Open [`reports/generated/report_HKEX.html`](reports/generated/report_HKEX.html), [`reports/generated/report_KRX.html`](reports/generated/report_KRX.html), [`reports/generated/report_all.html`](reports/generated/report_all.html), [`reports/generated/run_manifest.json`](reports/generated/run_manifest.json), [`reports/generated/metrics.json`](reports/generated/metrics.json), [`reports/generated/gold_eval_75_v1.csv`](reports/generated/gold_eval_75_v1.csv), [`reports/generated/gold_evaluation.json`](reports/generated/gold_evaluation.json), [`reports/generated/korean_error_analysis.json`](reports/generated/korean_error_analysis.json), [`reports/generated/prediction_ledger.jsonl`](reports/generated/prediction_ledger.jsonl), and [`data/sample/`](data/sample/).
3. **Full live reproduction (requires `.env` with `APIFY_TOKEN` and `EXA_API_KEY`):**
   ```powershell
   hsp doctor
   hsp ingest-market --range 5y
   hsp ingest-social
   hsp ingest-news
   hsp audit-quality
   hsp run-pipeline          # score-sentiment -> build-levels -> build-features -> train-eval -> predict -> score -> build-report
   hsp score                 # safe post-close finalized-bar audit into realized_checks.jsonl
   hsp gold-blind            # filtered disjoint blinded CSV (drops bare URLs/wrong entities, hides HF outputs)
   hsp gold-blind --n-per-lang 100 --exclude-csv reports/generated/gold_eval_75_v1.csv --out data/gold/gold_holdout_clean.csv
   hsp eval-gold             # strict join check, public gold CSV/manifest, KR dev/holdout audit, confusion matrix & CIs
   ```

See [docs/SECURITY.md](docs/SECURITY.md), [docs/LABELING_RUBRIC.md](docs/LABELING_RUBRIC.md), and [docs/REPRODUCE.md](docs/REPRODUCE.md) for privacy rules, annotation guidelines, cost caps, and full runbook details.
