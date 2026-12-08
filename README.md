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
   - Chinese / Cantonese / Mixed → `hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2` *(409 MB Simplified Chinese financial news model selected over 1.11 GB `cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual` due to local `C:` disk space constraints; consequently expected to be weaker on Cantonese LIHKG forum slang)*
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

### 1. Purged Walk-Forward & 10-Day Sentiment Ablation (`reports/generated/metrics.json`)
Evaluated across `46` purged expanding folds (`embargo = 1`, `9,176` OOS observations, 5y history):

| Model (5y Price-Core) | RMSE (LogRet) | $R^2_{\text{OS}}$ vs Zero | Dir Acc | DM vs Zero ($p$-val) |
|---|---:|---:|---:|---:|
| `ZeroReturn` | 0.028659 | +0.0000 | — | 0.00 (1.000) |
| `HistoricalMean` | 0.028680 | -0.0015 | 50.3% | -1.84 (0.066) |
| `AR1` | 0.028703 | -0.0031 | 50.9% | -2.02 (0.044) |
| `PriceCore_RandomForest` | 0.028727 | -0.0048 | 50.8% | -1.04 (0.299) |
| `PriceCore_Ridge` | 0.028770 | -0.0078 | 50.7% | -2.48 (0.013) |
| `PriceCore_ElasticNet` | 0.028782 | -0.0086 | 50.1% | -3.23 (0.001) |
| `PriceCore_HistGB` | 0.028881 | -0.0156 | 50.4% | -2.79 (0.005) |
| `EWMADrift` | 0.029120 | -0.0324 | 51.1% | -5.20 (0.000) |

- **10-Day Sentiment Overlay Ablation (`44` observations across `5` recent sessions):**
  - `PriceOnly`: RMSE `0.024263`, $R^2_{\text{OS}}$ `-0.0290`, Dir Acc `45.5%`
  - `PlusSocial`: RMSE `0.024163`, $R^2_{\text{OS}}$ `-0.0205`, Dir Acc `50.0%`, DM vs `PriceOnly` `+0.36` (`p = 0.721`)
  - `PlusNews`: RMSE `0.024781`, $R^2_{\text{OS}}$ `-0.0734`, Dir Acc `47.7%`, DM `-0.94` (`p = 0.351`)
  - `PlusBoth`: RMSE `0.024346`, $R^2_{\text{OS}}$ `-0.0360`, Dir Acc `47.7%`, DM `-0.25` (`p = 0.806`)
- **Plain Assessment:** None of the price-core ML models beat the `ZeroReturn` MSE benchmark on daily equity returns, and the slight RMSE reduction from `PlusSocial` (`44` obs) is **not statistically significant** (`p = 0.721`). Trailing 252-day split-conformal bands calibrated at `80.56%` (`80%` target) and `90.48%` (`90%` target).

### 2. Blinded Gold-Set Sentiment Validation (`reports/generated/gold_evaluation.json`, `n = 75`)
Evaluated on `75` blinded, thread-verified items (`25 EN`, `25 KR`, `25 ZH` balanced across retail social & Telegram/Exa news; `31 neutral`, `25 bullish`, `19 bearish`) labeled strictly on price direction without showing model outputs:

| Slice (`hf_hybrid`) | $n$ | Accuracy (95% Wilson CI) | Macro-F1 (95% Boot CI) | Cohen's $\kappa$ | Lexicon Baseline (Acc / Macro-F1) |
|---|---:|---|---|---:|---:|
| **OVERALL** | **75** | **58.7%** `[47.4%, 69.1%]` | **0.582** `[0.458, 0.693]` | **0.359** | 61.3% / 0.576 |
| `lang = en` (`ProsusAI/finbert`) | 25 | **68.0%** `[48.4%, 82.8%]` | **0.682** `[0.476, 0.856]` | 0.519 | 52.0% / 0.478 |
| `lang = zh` (`hw2942` ZH FinBERT) | 25 | **56.0%** `[37.1%, 73.3%]` | **0.541** `[0.316, 0.725]` | 0.316 | **84.0% / 0.824** |
| `lang = kr` (`KR-FinBert-SC`) | 25 | **52.0%** `[33.5%, 70.0%]` | **0.476** `[0.265, 0.646]` | 0.240 | 48.0% / 0.434 |

- **By Source (`hf_hybrid`):** `telegram` `80.0%` (`n=10`, CI `[49.0%, 94.3%]`), `lihkg` `66.7%` (`n=12`, Macro-F1 `0.267` due to neutral skew on short/sarcastic replies), `exa_news` `58.5%` (`n=41`, Macro-F1 `0.566`), `naver` `33.3%` (`n=12`, Macro-F1 `0.333`).
- **Diagnostic Error Analysis (`31/75` misses; wide CIs on `n=25` slices):**
  1. *Formal News vs Forum Slang Domain Mismatch:* `ProsusAI/finbert` strongly beats rule matching on English articles (`0.682` vs `0.478` Macro-F1), whereas Korean `KR-FinBert-SC` and the 409 MB Simplified Chinese `hw2942` news model default to `neutral` on Naver idioms (`작살나겟네`, `한강`) and Cantonese slang (`加倉`, `呢次我跟`).
  2. *Sarcasm & Missing Parent Thread Context:* Both sarcasm (`咁燒得, 好事嚟喎!` mocking BYD fires in LIHKG thread `4188357`; Naver `김범수 무죄` irony) and brief thread replies (`呢次我跟` copying Peter So's Alibaba buy in thread `4185504`) cannot be inferred reliably by single-turn BERT models without parent-thread conditioning or full-context LLM cross-check (`--compare-llm`).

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

## Live `n+1` Verification Results (`target_session = 2026-12-08`, Finalized Post-Close Check)

- **Append-only forecast ledger:** [`reports/generated/prediction_ledger.jsonl`](reports/generated/prediction_ledger.jsonl) (`10` records written pre-close from `2026-12-07` bars, SHA-256 chain `OK=True`, never modified).
- **Append-only realized verification ledger:** [`reports/generated/realized_checks.jsonl`](reports/generated/realized_checks.jsonl) (`20` entries: initial `PENDING` + settled `FINAL_SCORED` referencing exact `pred_entry_hash`; `2026-12-08` bars fetched `13:46–13:47 UTC`, well past `XKRX 06:50 UTC` and `XHKG 08:20 UTC` settlement cutoffs).

| Exchange | Ticker | Last Close (`12-07`) | Predicted Close (`12-08`) | Actual Close (`12-08`) | Price Error | Abs Err% | Direction | 80% Conformal Band | 90% Conformal Band |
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

- **Live Summary (`10/10` settled):** **Direction Hit Rate = `3 / 10` (`30.0%`)**, **Mean Abs Error = `2.13%`**, **80% Band Coverage = `10 / 10` (`100%`)**, **90% Band Coverage = `10 / 10` (`100%`)**. Markets rallied broadly across both HKEX and KRX on `2026-12-08` while the mild negative-drift model predicted small pullbacks (missing 7/10 upside moves; capturing `1211.HK` down-move and `1810.HK`/`035720.KS` rallies). *Caveat: 10 tickers in a single session is an operational check only, not statistical evidence of forecasting skill.*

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
