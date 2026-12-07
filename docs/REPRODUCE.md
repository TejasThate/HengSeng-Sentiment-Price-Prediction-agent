# Reproducibility & Actor Registry (`R-22`)

All sentiment, news, and price data uses **only** the official assessment platforms (**Apify** and **Exa**, plus optional **Tavily**).

## Apify Actors Used
| Exchange | Stream | Actor Slug | Canonical Actor ID | Notes |
|---|---|---|---|---|
| HKEX | LIHKG (Social Primary) | `claude_code_reviewer/lihkg-scraper-en` | `PJDFRxJdpPknN9nYn` | English interface; fallback `pwCnD34epqg3YfeMB` |
| HKEX / KRX | Telegram (Social Secondary) | `pomlabs/telegram-channel-scraper` | `hcagb7uhGdnhn2kmd` | Public `t.me/s/<channel>` previews; fallback `alexmorain/telegram-channel-scraper` (`GEt2zRzZxbWqVpjhx`) |
| KRX | Naver 종목토론실 (Social Primary) | `hgservices/naver-stock-discussion-scraper` | `xXFbG2oX6UpaPtcTC` | Filters out `postType == itemNewsPrice` auto-alerts |
| HKEX / KRX | Historical OHLCV Prices | `newpo/historical-stock-prices` | `YWZJS3JOlxhGhb9io` | Batched multi-year daily OHLCV bars for all 10 tickers (~$0.0041/run) |
| KRX | KRX OHLCV Cross-Check | `huggable_quote/krx-stock-scraper` | `fOzr1Krr5KqS139By` | Optional 10-day KRX KOSPI/KOSDAQ cross-check (`mode="stock_detail"`) |
| KRX | Naver Finance (Optional) | `parseforge/naver-finance-scraper` | `hfcdSLPz4pVMWKqyo` | Naver Finance fundamental metrics cross-check |

## Reproducing Day 1 Data Collection
1. Copy `.env.example` to `.env` and set `APIFY_TOKEN` and `EXA_API_KEY`.
2. Activate `.venv` and install package: `pip install -e ".[dev]"`.
3. Verify offline unit tests and config validation: `pytest`.
4. Run cost dry-run before paid scraping: `hsp ingest-all --dry-run`.
5. Execute live collection: `hsp ingest-market --range 5y` and `hsp ingest-social` and `hsp ingest-news`.

Every external API call writes immutable SHA-256 hashed raw JSONL to `data/raw/<provider>/<run_id>.jsonl` and logs `actor_id`, `build`, `run_id`, `dataset_id`, `input_hash`, and `cost_usd` in DuckDB table `source_runs`.
