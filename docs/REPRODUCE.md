# Reproducibility & Actor Registry (`R-22`)

## Apify Actors Used
| Exchange | Source | Actor Slug | Canonical Actor ID | Notes |
|---|---|---|---|---|
| HKEX | LIHKG (Primary) | `claude_code_reviewer/lihkg-scraper-en` | `PJDFRxJdpPknN9nYn` | English interface; fallback `pwCnD34epqg3YfeMB` |
| HKEX / KRX | Telegram (Secondary) | `pomlabs/telegram-channel-scraper` | *(resolved at runtime via Apify API & logged in `source_runs`)* | Reads public `t.me/s/<channel>` previews; fallback `datalume/telegram-channel-scraper` |
| KRX | Naver 종목토론실 (Primary) | `hgservices/naver-stock-discussion-scraper` | `xXFbG2oX6UpaPtcTC` | Filters out `postType == itemNewsPrice` auto-alerts |

## Reproducing Day 1 Data Collection
1. Copy `.env.example` to `.env` and set `APIFY_TOKEN` and `EXA_API_KEY`.
2. Activate `.venv` and install package: `pip install -e ".[dev]"`.
3. Verify offline unit tests and config validation: `pytest`.
4. Run market data (no API key needed): `hsp ingest market --years 3`.
5. Run cost dry-run before paid scraping: `hsp ingest all --dry-run`.
6. Execute live 10-day ingestion: `hsp ingest all`.

Every external API call writes immutable SHA-256 hashed raw JSONL to `data/raw/<provider>/<run_id>.jsonl` and logs `actor_id`, `build`, `run_id`, `dataset_id`, `input_hash`, and `cost_usd` in DuckDB table `source_runs`.
