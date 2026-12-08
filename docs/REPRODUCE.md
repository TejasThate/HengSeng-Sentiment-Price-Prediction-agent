# Reproducibility & Actor Registry (`R-22`)

All market, social, and news ingestion uses **only** the official assessment platforms (**Apify** and **Exa**, plus optional **Tavily**), while default local NLP scoring (`hf_hybrid`) requires no extra paid LLM keys.

## Apify Actors Used

| Exchange | Stream | Actor Slug | Canonical Actor ID | Notes |
|---|---|---|---|---|
| HKEX | LIHKG (Keyword + Search) | `claude_code_reviewer/lihkg-scraper-en` | `PJDFRxJdpPknN9nYn` | Thread search + Finance board `catIds=["15"]`; fallback `pwCnD34epqg3YfeMB` |
| HKEX | LIHKG (Megathread Replies) | `thescrapelab/lihkg-posts-replies` | `LglGOvjs9zaGTR2vi` | Low-cost per-reply scraper used on `4185234` (`hi 淡友 HSI`) and HKEX/BYD threads (`$0.0007`/item) |
| HKEX / KRX | Telegram (Public Channels) | `pomlabs/telegram-channel-scraper` | `hcagb7uhGdnhn2kmd` | Public `t.me/s/<channel>` previews; fallback `alexmorain/telegram-channel-scraper` (`GEt2zRzZxbWqVpjhx`) |
| KRX | Naver 종목토론실 (Social Primary) | `hgservices/naver-stock-discussion-scraper` | `xXFbG2oX6UpaPtcTC` | Filters out `postType == itemNewsPrice` auto-alerts; supports newest-first `maxResults` only (no page/cursor pagination) |
| HKEX / KRX | Historical OHLCV Prices | `newpo/historical-stock-prices` | `YWZJS3JOlxhGhb9io` | Batched 5-year daily OHLCV bars for all 10 tickers |
| KRX | KRX OHLCV Cross-Check | `huggable_quote/krx-stock-scraper` | `fOzr1Krr5KqS139By` | Optional 10-day KRX KOSPI/KOSDAQ cross-check (`mode="stock_detail"`) |
| KRX | Naver Finance (Optional) | `parseforge/naver-finance-scraper` | `hfcdSLPz4pVMWKqyo` | Fundamental/price cross-check (does not cover 종목토론실 discussion boards) |

## Reproducing Full Pipeline

1. Copy `.env.example` to `.env` and set **`APIFY_TOKEN`** and **`EXA_API_KEY`**.
2. Activate `.venv` and install package: `pip install -e ".[dev]"`.
3. Verify offline test suite (`pytest -v`) and config invariants (`hsp doctor`).
4. Execute Day 1 dry-run & live collection:
   - `hsp ingest-all --dry-run`
   - `hsp ingest-market --range 5y` -> `hsp ingest-social` -> `hsp ingest-news` -> `hsp audit-quality`
5. Execute Stage 2–4 sentiment, levels, modeling, and reports:
   - `hsp run-pipeline` (runs default Option 2 `hf_hybrid` transformer router on GPU/CPU -> causal Support/Resistance -> purged walk-forward + sentiment overlay ablation -> conformal $n+1$ prediction ledger -> Plotly HTML reports)
   - *(Optional)* Add `GEMINI_API_KEY` to `.env` and run `hsp score-sentiment --backend auto --compare-llm` to benchmark local HuggingFace against `gemini-2.5-flash` on the 150-post stratified gold sample (`reports/generated/gold_comparison.json`).

Every external API call writes immutable SHA-256 hashed raw JSONL snapshots to `data/raw/<provider>/<run_id>.jsonl` and logs `actor_id`, `build`, `run_id`, `dataset_id`, `input_hash`, and `cost_usd` in DuckDB table `source_runs`.
