# Reproducibility & Reviewer Verification Guide (`R-22`)

This project is structured so a technical reviewer can verify **everything offline in under 60 seconds** without spending Apify/Exa credits, **or** execute the full live ingestion & prediction pipeline end-to-end using `.env` keys.

---

## 1. Fast Offline Verification (Zero API Keys Required)

```powershell
# Activate virtual environment (Windows PowerShell)
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"

# Run the full deterministic 27-test offline suite (HF & Gemini HTTP calls mocked)
pytest -v
```

**Pre-generated, sanitized artifacts committed for offline inspection:**
- Visual Reports (open locally in any browser): `reports/generated/report_all.html`, `reports/generated/report_HKEX.html`, `reports/generated/report_KRX.html`
- Unified Run Manifest & Stage Reconciliation: `reports/generated/run_manifest.json`, `reports/generated/data_quality_report.json`
- Quantitative Walk-Forward & Conformal Evaluation: `reports/generated/metrics.json`
- Auditable Gold Set (`rubric-v2.1`, 75 items + KR chronological audit): `reports/generated/gold_eval_75_v1.csv`, `reports/generated/gold_evaluation.json`, `reports/generated/korean_error_analysis.json`
- Append-Only Tamper-Evident Ledgers: `reports/generated/prediction_ledger.jsonl`, `reports/generated/realized_checks.jsonl`
- Non-PII Sample Tables (`buckets=135`, `levels=30`, `preds=20`, `bars=600`): `data/sample/`

---

## 2. Apify Actors & External API Registry

All market, social, and news ingestion uses **only** official **Apify** actors and **Exa** search (`exa-py`). Sentiment routing (`hf_hybrid`) is a two-layer engine: **Layer 1** runs cached open-weights HuggingFace models (`ProsusAI/finbert`, `snunlp/KR-FinBert-SC`, `hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2`), and **Layer 2** selectively activates `gemini-3.5-flash` (fallback `gemini-3.5-flash-lite`) escalation (`--hybrid-mode auto|selective|all`) whenever `GEMINI_API_KEY` is present in `.env` to resolve sarcasm, ambiguous entropy, and low-confidence ZH/KR forum slang.

| Exchange | Stream | Actor / API Slug | Canonical Actor ID | Notes |
|---|---|---|---|---|
| HKEX | LIHKG (Keyword + Search) | `claude_code_reviewer/lihkg-scraper-en` | `PJDFRxJdpPknN9nYn` | Thread search + Finance board `catIds=["15"]`; fallback `pwCnD34epqg3YfeMB` |
| HKEX | LIHKG (Megathread Replies) | `thescrapelab/lihkg-posts-replies` | `LglGOvjs9zaGTR2vi` | Low-cost per-reply scraper extracting ticker mentions from bodies |
| HKEX / KRX | Telegram (Public Channels) | `pomlabs/telegram-channel-scraper` | `hcagb7uhGdnhn2kmd` | Public `t.me/s/<channel>` previews; fallback `GEt2zRzZxbWqVpjhx` |
| KRX | Naver 종목토론실 (Primary) | `hgservices/naver-stock-discussion-scraper` | `xXFbG2oX6UpaPtcTC` | Filters `itemNewsPrice` alerts; newest-first `maxResults` only (no cursor pagination) |
| HKEX / KRX | Historical OHLCV Prices (5y) | `newpo/historical-stock-prices` | `YWZJS3JOlxhGhb9io` | Batched 5-year daily OHLCV bars across all 10 tickers |
| KRX | KRX OHLCV Cross-Check (10d) | `huggable_quote/krx-stock-scraper` | `fOzr1Krr5KqS139By` | Optional KRX daily bar cross-check (`mode="stock_detail"`) |
| KRX | Naver Finance Cross-Check | `parseforge/naver-finance-scraper` | `hfcdSLPz4pVMWKqyo` | Supplemental price/fundamental check |
| HKEX / KRX | Financial News (10d) | `exa.com` (`exa-py`) | `exa-py` | Search + highlights with strict `date_confidence` gating (`tavily.enabled: false`) |

---

## 3. Full Live End-to-End Reproduction (With `.env` Tokens)

```powershell
# 1. Configure .env from .env.example with APIFY_TOKEN, EXA_API_KEY, and optional GEMINI_API_KEY
hsp doctor

# 2. Dry-run and ingest live market (5y), social (10d), and news (10d) data
hsp ingest-all --dry-run
hsp ingest-market --range 5y
hsp ingest-social
hsp ingest-news
hsp audit-quality

# 3. Run full post-ingestion NLP (Layer-1 HF + Layer-2 Gemini if GEMINI_API_KEY set), levels, eval & reports
hsp run-pipeline
# To re-score sentiment after adding GEMINI_API_KEY without re-scraping Apify/Exa:
# hsp score-sentiment --hybrid-mode selective
# hsp eval-gold --backend hf_hybrid
# hsp build-report

# 4. Safe post-close verification against finalized session bars (append-only)
hsp score

# 5. Export clean disjoint holdout CSV or run strict 1-to-1 gold evaluation
hsp gold-blind --n-per-lang 100 --exclude-csv reports/generated/gold_eval_75_v1.csv --out data/gold/gold_holdout_clean.csv
hsp eval-gold --backend hf_hybrid

# 6. Rebuild reconciled reports, run_manifest.json, and non-PII samples
hsp build-report
hsp export-sample
```

Every external API call archives immutable SHA-256 hashed raw JSONL snapshots under `data/raw/<provider>/<run_id>.jsonl` and logs `actor_id`, `build`, `run_id`, `dataset_id`, `input_hash`, and `cost_usd` in DuckDB (`source_runs`).
