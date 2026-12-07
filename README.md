# HengSeng Sentiment Price-Prediction Agent (`hsp`)

Modular Python pipeline predicting `n+1` returns/prices across **HKEX (Hong Kong)** and **KRX (South Korea)** using social sentiment (**Apify**: LIHKG, Naver Finance 종목토론실, public Telegram channels), recent financial news (**Exa**), historical market bars (**yfinance** + **FinanceDataReader**), and strict out-of-sample validation.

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
4. **Fetch free 3-year historical OHLCV & run KRX reconciliation (no API key required):**
   ```powershell
   hsp ingest-market --years 3
   ```
5. **Dry-run paid scrapers & news before spending credits:**
   ```powershell
   hsp ingest-social --dry-run
   hsp ingest-news --dry-run
   ```
6. **Run live 10-day social & news collection:**
   *(First vet public channels in `config/telegram_channels.yaml` and set `vetted: true`.)*
   ```powershell
   hsp ingest-social
   hsp ingest-news
   hsp coverage
   ```

## Offline Tests
```powershell
pytest
```

See [docs/SECURITY.md](docs/SECURITY.md) and [docs/REPRODUCE.md](docs/REPRODUCE.md) for token hygiene and actor reproducibility logs.
