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
   - Evaluate accuracy & Macro-F1 per language with 95% Wilson / bootstrap CIs via `hsp eval-gold` (`reports/generated/gold_evaluation.json`). *(Prior unlabelled `68.7%` figure measured inter-backend agreement with the lexicon baseline only — awaiting manual gold labels.)*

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

### 2. Xiaomi (`1810.HK`) & Source Field Completeness
- **`1810.HK` (Xiaomi) Social Exclusion:** Live LIHKG keyword + Finance-category (`catIds=["15"]`) scrapes yielded `0` standalone retail threads for `1810.HK`, and HK public retail Telegram groups failed actor accessibility checks (`INCOMPATIBLE`). Only institutional channel `@clsvip` (`1` post, categorized as `telegram_research_news`) and Exa News (`19` articles, score `-0.175`) matched `1810.HK`. Per our **zero-imputation invariant**, `1810.HK` is reported as `MISSING / INSUFFICIENT_SOCIAL` and masked from social overlays rather than fabricated as `0.0`.
- **Naver Truncation Limit:** Verified via actor `inputSchema` that `hgservices/naver-stock-discussion-scraper` supports newest-first `maxResults` only (no page/cursor pagination).
- **Per-Source Post Metadata Availability (Verified across `910` valid unique `social_posts` rows; missing values explicitly flagged via `*_missing` booleans):**

| Source | Valid Posts | UTC Timestamps | Likes | Views | Reposts | Author Followers |
|---|---:|---:|---:|---:|---:|---:|
| `lihkg` | 62 | 62 / 62 (100%) | 62 / 62 (100%) | 0 / 62 (N/A) | 0 / 62 (N/A) | 0 / 62 (N/A) |
| `naver` | 677 | 677 / 677 (100%) | 677 / 677 (100%) | 677 / 677 (100%) | 0 / 677 (N/A) | 0 / 677 (N/A) |
| `telegram` | 171 | 171 / 171 (100%) | 171 / 171 (100%) | 171 / 171 (100%) | 0 / 171 (N/A) | 171 / 171 *(channel subscribers)* |

---

## Live `n+1` Verification Status (`2026-12-08`)
- Append-only forecast ledger: [`reports/generated/prediction_ledger.jsonl`](reports/generated/prediction_ledger.jsonl) (`10` records, SHA-256 chain `OK=True`, never mutated post-generation).
- Finalized-close audit ledger: [`reports/generated/realized_checks.jsonl`](reports/generated/realized_checks.jsonl) enforces exact session settlement buffers (`XKRX` close `06:30 UTC + 20m`, `XHKG` close `08:00 UTC + 20m`) and blocks intraday/partial bars as `PENDING`.

*(Live `2026-12-08` close check results appended automatically once finalized bars are scored via `hsp score`.)*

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
