# HengSeng Sentiment Price-Prediction Agent (`hsp`)

Modular Python pipeline predicting **`n+1` (next trading-session close)** return & price across **HKEX (Hong Kong)** and **KRX (South Korea)** using **only official Apify actors and Exa news search**:
- **HKEX (`XHKG`):** `0700.HK` (Tencent), `9988.HK` (Alibaba), `1810.HK` (Xiaomi), `3690.HK` (Meituan), `1211.HK` (BYD) — sourced from **LIHKG**, **Telegram public channels** (`@clsvip`, `@bloombergzh` labeled strictly as `research_news`/`news`, never retail discussion), and **Exa News**.
- **KRX (`XKRX`):** `005930.KS` (Samsung Electronics), `000660.KS` (SK Hynix), `035420.KS` (NAVER), `035720.KS` (Kakao), `005380.KS` (Hyundai Motor) — sourced from **Naver Finance 종목토론실**, **Telegram public channels** (`@growthresearch`, `@ym_research`, `@FastStockNews`, `@yeouidostory2`), and **Exa News**.
- **Historical & Cross-Check Market Data:** `newpo/historical-stock-prices` (5y daily OHLCV) and `huggable_quote/krx-stock-scraper` / `parseforge/naver-finance-scraper` strictly via Apify.

> **Definition of `n+1` (`A-03`):** `n+1` strictly means the **next valid exchange trading-session close** computed via `exchange_calendars` (`XHKG` / `XKRX`) with `asof_utc = close[t]` and `available_at_utc <= asof_utc` enforcement.

---

## Sentiment Architecture (Zero-Extra-Key Default + Optional LLM Cross-Check)

1. **Default Runtime (`--backend auto` -> `hf_hybrid`, Zero Extra API Keys):**
   Requires **only `APIFY_TOKEN` and `EXA_API_KEY`**. Automatically routes every post & news article by language/domain on GPU (CUDA) or CPU:
   - English -> `ProsusAI/finbert`
   - Korean -> `snunlp/KR-FinBert-SC`
   - Chinese / Cantonese / Mixed -> `hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2`
   - Deterministic fallback (`--allow-fallback`) -> Multilingual Finance Lexicon (CI / offline tests).
2. **Optional Gemini LLM Accuracy Comparison (`GEMINI_API_KEY`):**
   If `GEMINI_API_KEY` (or `OPENAI_API_KEY`) is set in `.env`, pass `--compare-llm` or `--backend llm` to run the cached schema-constrained `gemini-2.5-flash` classifier (`temperature=0`, prompt-injection isolated `<untrusted_post>` boundary) and output side-by-side Macro-F1 / Cohen's $\kappa$ metrics on the 150-post stratified gold set (`reports/generated/gold_comparison.json`).

---

## Quickstart & Reproducible CLI Workflow

1. **Install environment:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```
2. **Configure API Keys in `.env`:**
   ```ini
   APIFY_TOKEN=...   # Required for Apify social + market ingestion
   EXA_API_KEY=...   # Required for financial news ingestion (exa.com)
   # Optional:
   # GEMINI_API_KEY=...
   # TAVILY_API_KEY=...
   ```
3. **Environment & Universe Check:**
   ```powershell
   hsp doctor
   hsp universe
   ```
4. **Data Ingestion & Quality Audit (Day 1):**
   ```powershell
   hsp ingest-all --dry-run
   hsp ingest-market --range 5y
   hsp ingest-social
   hsp ingest-news
   hsp audit-quality
   ```
5. **Sentiment, Levels, Out-of-Sample Modeling & Visual Reports (Days 2–4):**
   ```powershell
   hsp run-pipeline          # Runs score-sentiment -> build-levels -> build-features -> train-eval -> predict -> score -> build-report
   hsp gold-sample           # Exports 150 stratified rows for human QA (git-ignored)
   hsp score                 # Updates realized_close/realised_logret after target sessions close
   ```
   Visual static HTML reports are generated in `reports/generated/`:
   - `report_HKEX.html` (sorted by social mentions -> shrunk sentiment -> direction)
   - `report_KRX.html`
   - `report_all.html`
   - Optional interactive viewer: `hsp dashboard` (install optional `pip install -e ".[dashboard]"`).

## Offline Tests
```powershell
pytest -v
```

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/REPRODUCE.md](docs/REPRODUCE.md) for privacy rules, actor IDs, and run reproducibility details.
