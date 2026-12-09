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
   - Korean → `snunlp/KR-FinBert-SC`
   - Chinese / Cantonese / Mixed → `hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2` + Finance Lexicon tie-breaker (`hf-v2+zh-lex` rescues neutral collapse on Cantonese forum terms like `加倉`, `看好`, `升`, `大跌`; chosen at 409 MB over 1.11 GB `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` due to local `C:` disk space constraints).
   - Deterministic fallback (`--allow-fallback`) → Multilingual Finance Lexicon (`lexicon-v1`, used in offline fallback only).
2. **Position Extraction ("Position if any"):**
   Every ticker exposes two explicit `long` / `short` / `none` signals in the reports:
   - **Post Position:** Mined directly from post bodies across EN/KR/ZH/Cantonese (e.g., `"I'm long"`, `"buying"`, `"shorting"`, `매수`/`홀딩`/`공매도`, `買入`/`加倉`/`沽空` with explicit negation guards like `"not buying"` / `"唔會買"`), reporting net stance + `L/S` counts.
   - **Signal Position:** Derived causally from Support/Resistance geometry, 20/50d trend regime, and Bayesian-shrunk sentiment (`LONG_BIAS` → `long`, `SHORT_BIAS` → `short`, `FLAT` → `none`).
3. **Optional Gemini LLM Cross-Check (`GEMINI_API_KEY`):**
   If `GEMINI_API_KEY` (or `OPENAI_API_KEY`) is set in `.env`, pass `--compare-llm` or `--backend llm` to run `gemini-2.5-flash` (`temperature=0`, `<untrusted_post>` prompt boundary) against the same inputs.
4. **Gold-Set Labeling Protocol:**
   - Export a blinded stratified EN/KR/ZH dataset (hiding all model predictions to avoid anchoring bias): `hsp gold-blind` (`data/gold/gold_blind_75.csv`).
   - **Labeling rule:** Annotate `gold_stance` (`bullish` / `neutral` / `bearish`) based on expected directional impact toward the stock's price, not the poster's general emotional mood, noting sarcasm or ambiguous posts in `gold_notes`.
   - Evaluate accuracy & Macro-F1 per language with 95% Wilson / bootstrap CIs via `hsp eval-gold` ([`reports/generated/gold_evaluation.json`](reports/generated/gold_evaluation.json)). *(See verified 75-item blinded evaluation results below.)*

---

## Empirical Results & Known Data Limitations (Honest Assessment)

### 1. Purged Walk-Forward & 10-Day Sentiment Ablation (`v2`, `reports/generated/metrics.json`)
Upgraded the pipeline from `v1` (`18` core features, un-winsorized `Ridge(250)`) to **`v2` (`35` causal microstructure/candlestick/Bollinger/range/volatility-adjusted features, `2%/98%` in-fold target winsorization, and `PriceCore_Ensemble_v2` = `0.45 RF + 0.30 ExtraTrees + 0.25 Ridge(10000)` + sentiment momentum/EWMA/post-position overlay)** across `46` purged expanding folds (`embargo = 1`, `9,206` OOS observations, 5y history):

| Model (5y Price-Core `v2`) | RMSE (LogRet) | $R^2_{\text{OS}}$ vs Zero | Dir Acc | Binom $p$ | DM vs Zero ($p$-val) | DM vs AR1 ($p$-val) |
|---|---:|---:|---:|---:|---:|---:|
| **`PriceCore_RandomForest`** *(v2)* | **0.028631** | **+0.00184** | 51.65% | 0.0009 | +0.68 (0.499) | +1.87 (0.062) |
| **`PriceCore_Ensemble_v2`** *(deployed)* | **0.028631** | **+0.00182** | **51.32%** | **0.0065** | **+0.85 (0.398)** | **+2.36 (0.018)** |
| `PriceCore_HistGB` *(v2)* | 0.028645 | +0.00089 | 50.90% | 0.0446 | +0.69 (0.491) | +2.45 (0.014) |
| `PriceCore_ExtraTrees` *(v2)* | 0.028647 | +0.00073 | **51.78%** | **0.0004** | +0.38 (0.705) | +2.06 (0.039) |
| `PriceCore_Ridge` ($\alpha=10^4$, v2) | 0.028656 | +0.00014 | 51.10% | 0.0188 | +0.07 (0.940) | +1.74 (0.081) |
| `ZeroReturn` | 0.028658 | +0.00000 | — | 1.000 | +0.00 (1.000) | +1.94 (0.053) |
| `HistoricalMean` | 0.028678 | -0.00145 | 50.30% | 0.288 | -1.83 (0.068) | +1.21 (0.226) |
| `PriceCore_ElasticNet` *(v2)* | 0.028685 | -0.00189 | 50.51% | 0.168 | -0.91 (0.363) | +0.52 (0.602) |
| `AR1` | 0.028700 | -0.00295 | 50.96% | 0.035 | -1.94 (0.053) | 0.00 (1.000) |
| `EWMADrift` | 0.029122 | -0.03271 | 51.08% | 0.021 | -5.25 (0.000) | -4.73 (0.000) |

- **10-Day Sentiment Overlay Ablation (`53` observations across `6` recent sessions):**
  - `PriceOnly` (`PriceCore_Ensemble_v2`): RMSE **`0.023015`**, $R^2_{\text{OS}}$ **`+0.0366`**, DM vs Zero `+2.71` (`p = 0.0092`), Dir Acc `52.8%`
  - `PlusSocial` (`v2` w/ momentum, EWMA-3d, post position): RMSE `0.023305`, $R^2_{\text{OS}}$ `+0.0122`, Dir Acc **`56.6%`**, DM vs `PriceOnly` `-0.63` (`p = 0.529`)
  - `PlusNews`: RMSE `0.024224`, $R^2_{\text{OS}}$ `-0.0672`, Dir Acc `52.8%`, DM `-2.39` (`p = 0.020`)
  - `PlusBoth`: RMSE `0.023627`, $R^2_{\text{OS}}$ `-0.0153`, Dir Acc `52.8%`, DM `-1.54` (`p = 0.129`)
- **Plain Assessment:** `v2` flips 5-year out-of-sample $R^2_{\text{OS}}$ **positive** (`+0.00182` vs `-0.00778` in `v1`), beats both `ZeroReturn` in RMSE and `AR1` statistically (`DM = +2.36`, `p = 0.018`), and achieves significant directional accuracy (`51.32%–51.78%`, `p < 0.007`). Over the 6-session sentiment window (`n=53`), `PlusSocial` pushes directional accuracy to `56.6%`, though its RMSE difference vs `PriceOnly` remains **non-significant** (`p = 0.529`). Trailing 252-day conformal quantiles (`q80=1.2195`, `q90=1.6901`) calibrated at `80.56%` (`80%` target) and `90.48%` (`90%` target).

### 2. Blinded Gold-Set Sentiment Validation (`reports/generated/gold_evaluation.json`, `n = 75`)
Evaluated on `75` blinded, thread-verified items (`25 EN`, `25 KR`, `25 ZH` balanced across retail social & Telegram/Exa news; `31 neutral`, `25 bullish`, `19 bearish`) after integrating the `hf-v2+zh-lex` Cantonese/finance tie-breaker:

| Slice (`hf_hybrid` + ZH rescue) | $n$ | Accuracy (95% Wilson CI) | Macro-F1 (95% Boot CI) | Cohen's $\kappa$ | Lexicon Baseline (Acc / Macro-F1) |
|---|---:|---|---|---:|---:|
| **OVERALL** | **75** | **64.0%** `[52.7%, 73.9%]` | **0.634** `[0.523, 0.738]` | **0.446** | 61.3% / 0.576 |
| `lang = en` (`ProsusAI/finbert`) | 25 | **68.0%** `[48.4%, 82.8%]` | **0.682** `[0.476, 0.856]` | 0.519 | 52.0% / 0.478 |
| `lang = zh` (`hw2942` + ZH lex rescue) | 25 | **72.0%** `[52.4%, 85.7%]` | **0.699** `[0.476, 0.869]` | **0.569** | 84.0% / 0.824 |
| `lang = kr` (`KR-FinBert-SC`) | 25 | **52.0%** `[33.5%, 70.0%]` | **0.476** `[0.265, 0.646]` | 0.240 | 48.0% / 0.434 |

- **By Source:** `telegram` **`90.0%`** (`n=10`), `lihkg` **`75.0%`** (`n=12`, up from `66.7%`, Macro-F1 `0.503` vs `0.267`), `exa_news` **`63.4%`** (`n=41`, Macro-F1 `0.606`), `naver` `33.3%` (`n=12`, Macro-F1 `0.333`).
- **Remaining Errors (`27/75`; wide CIs on `n=25` slices):** Rescuing Simplified-Chinese news BERT neutral collapses on ZH forum terms boosted ZH accuracy `+16pp` (`56% -> 72%`) and lifted overall Macro-F1 past the lexicon baseline (`0.634` vs `0.576`). Remaining errors concentrate in Korean `KR-FinBert-SC` defaulting to `neutral` on Naver slang (`작살나겟네`, `한강`) and sarcastic/thread-dependent posts (`김범수 무죄` irony; `咁燒得, 好事嚟喎!`), where optional LLM comparison (`--compare-llm`) helps.

### 3. Xiaomi (`1810.HK`) & Source Field Completeness
- **`1810.HK` (Xiaomi) Social Exclusion:** Live LIHKG keyword + Finance-category (`catIds=["15"]`) scrapes yielded `0` standalone retail threads for `1810.HK`, and HK public retail Telegram groups failed actor accessibility checks (`INCOMPATIBLE`). Only institutional channel `@clsvip` (`1` post, categorized as `telegram_research_news`) and Exa News (`19` articles, score `-0.175`) matched `1810.HK`. Per our **zero-imputation invariant**, `1810.HK` is reported as `MISSING / INSUFFICIENT_SOCIAL` and masked from social overlays rather than fabricated as `0.0`.
- **Naver Truncation Limit:** Verified via actor `inputSchema` that `hgservices/naver-stock-discussion-scraper` supports newest-first `maxResults` only (no page/cursor pagination).
- **Per-Source Post Metadata Availability (Verified across `910` valid unique `social_posts` rows; missing values explicitly flagged via `*_missing` booleans):**

| Source | Valid Posts | UTC Timestamps | Likes | Views | Reposts | Author Followers |
|---|---:|---:|---:|---:|---:|---:|
| `lihkg` | 62 | 62 / 62 (100%) | 62 / 62 (100%) | 0 / 62 (N/A) | 0 / 62 (N/A) | 0 / 62 (N/A) |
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

1. **Install & test offline suite (`pytest` mocks HF inference for speed; live 1,269-item transformer scoring was verified separately via `hsp run-pipeline`):**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   pytest -v
   ```
2. **Inspect sanitized offline outputs without API keys:**
   - Open [`reports/generated/report_HKEX.html`](reports/generated/report_HKEX.html), [`reports/generated/report_KRX.html`](reports/generated/report_KRX.html), [`reports/generated/report_all.html`](reports/generated/report_all.html), [`reports/generated/metrics.json`](reports/generated/metrics.json), [`reports/generated/prediction_ledger.jsonl`](reports/generated/prediction_ledger.jsonl), and [`data/sample/`](data/sample/).
3. **Full live reproduction (requires `.env` with `APIFY_TOKEN` and `EXA_API_KEY`):**
   ```powershell
   hsp doctor
   hsp ingest-market --range 5y
   hsp ingest-social
   hsp ingest-news
   hsp audit-quality
   hsp run-pipeline          # score-sentiment -> build-levels -> build-features -> train-eval -> predict -> score -> build-report
   hsp score                 # safe post-close finalized-bar audit into realized_checks.jsonl
   hsp gold-blind            # blinded 75-item EN/KR/ZH CSV (no model outputs) for manual labeling
   hsp eval-gold             # accuracy + Macro-F1 w/ 95% CIs per language after labeling
   ```

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/REPRODUCE.md](docs/REPRODUCE.md) for privacy rules, cost caps, and full runbook details.
