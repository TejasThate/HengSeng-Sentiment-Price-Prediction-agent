# HengSeng Sentiment Price-Prediction Agent (`hsp`)

Modular Python pipeline predicting `n+1` returns/prices across **HKEX (Hong Kong)** and **KRX (South Korea)** using **only the sources specified in the assessment brief**:
- **Apify (`apify.com`)** for both **Sentiment & Price Ingestion**:
  - HKEX social: **LIHKG** + **Telegram public channels** (and **AAStocks** quote support)
  - KRX social: **Naver Finance 종목토론실** + **Telegram public channels**
  - Historical OHLCV & KRX/HKEX quotes via Apify actors (`newpo/historical-stock-prices`, `huggable_quote/krx-stock-scraper`, `claude_code_reviewer/aastocks-scraper-en`, `parseforge/naver-finance-scraper`)
- **Exa (`exa.com`)** for recent financial news sentiment (with optional **Tavily** cross-check behind a feature flag).

## Day 1 Setup & Commands

1. **Activate virtual environment & install:**
   ```powershell
   .\.venv\Scripts\Activate.ps1
   pip install -e ".[dev]"
   ```
2. **Configure API Keys:**
   Copy `.env.example` to `.env` and add:
   - `APIFY_TOKEN` (from Apify Console -> Settings -> API & Integrations)
   - `EXA_API_KEY` (from Exa Dashboard -> API Keys)
3. **Verify environment, configs, and universe:**
   ```powershell
   hsp doctor
   hsp universe
   ```
4. **Dry-run Apify (market + social) and Exa news before spending credits:**
   ```powershell
   hsp ingest-all --dry-run
   ```
5. **Run live 10-day ingestion & OHLCV market collection:**
   *(First vet public channels in `config/telegram_channels.yaml` and set `vetted: true`.)*
   ```powershell
   hsp ingest-market --years 3
   hsp ingest-social
   hsp ingest-news
   hsp coverage
   ```

## Offline Tests
```powershell
pytest
```

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/REPRODUCE.md](docs/REPRODUCE.md) for token hygiene and actor reproducibility logs.
