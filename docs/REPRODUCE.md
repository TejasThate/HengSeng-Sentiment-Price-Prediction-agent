# Reproducibility & Actor Registry (`R-22`)

All sentiment, news, and price data uses **only** the official assessment platforms (**Apify** and **Exa**, plus optional **Tavily**).

## Apify Actors Used
| Exchange | Stream | Actor Slug | Canonical Actor ID | Notes |
|---|---|---|---|---|
| HKEX | LIHKG (Social Primary) | `claude_code_reviewer/lihkg-scraper-en` | `PJDFRxJdpPknN9nYn` | English interface; fallback `pwCnD34epqg3YfeMB` |
| HKEX / KRX | Telegram (Social Secondary) | `pomlabs/telegram-channel-scraper` | *(resolved at runtime via Apify API & logged in `source_runs`)* | Public `t.me/s/<channel>` previews; fallback `datalume/telegram-channel-scraper` |
| KRX | Naver 종목토론실 (Social Primary) | `hgservices/naver-stock-discussion-scraper` | `xXFbG2oX6UpaPtcTC` | Filters out `postType == itemNewsPrice` auto-alerts |
| HKEX / KRX | Historical OHLCV Prices | `newpo/historical-stock-prices` | *(resolved at runtime)* | Multi-year daily OHLCV bars for HKEX & KRX |
| HKEX | AAStocks Quotes (Official Source) | `claude_code_reviewer/aastocks-scraper-en` | *(resolved at runtime)* | HKEX stock quotes & market data cross-check |
| KRX | KRX OHLCV Scraper | `huggable_quote/krx-stock-scraper` | *(resolved at runtime)* | KRX KOSPI/KOSDAQ daily OHLCV bars (`mode="stock_detail"`) |
| KRX | Naver Finance (Official Source) | `parseforge/naver-finance-scraper` | *(resolved at runtime)* | Naver Finance KRX metrics cross-check |

## Reproducing Day 1 Data Collection
1. Copy `.env.example` to `.env` and set `APIFY_TOKEN` and `EXA_API_KEY`.
2. Activate `.venv` and install package: `pip install -e ".[dev]"`.
3. Verify offline unit tests and config validation: `pytest`.
4. Run cost dry-run before paid scraping: `hsp ingest-all --dry-run`.
5. Execute live collection: `hsp ingest-all`.

Every external API call writes immutable SHA-256 hashed raw JSONL to `data/raw/<provider>/<run_id>.jsonl` and logs `actor_id`, `build`, `run_id`, `dataset_id`, `input_hash`, and `cost_usd` in DuckDB table `source_runs`.
