# HengSeng Sentiment Price-Prediction Agent

[![Offline CI](https://github.com/TejasThate/HengSeng-Sentiment-Price-Prediction-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/TejasThate/HengSeng-Sentiment-Price-Prediction-agent/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Ingestion: Apify + Exa](https://img.shields.io/badge/Ingestion-Apify%20%2B%20Exa-00A86B)
![Storage: DuckDB + Parquet](https://img.shields.io/badge/Storage-DuckDB%20%2B%20Parquet-FFF000?logo=duckdb&logoColor=black)
![NLP: HF FinBERT · KR · ZH](https://img.shields.io/badge/NLP-FinBERT%20%C2%B7%20KR%20%C2%B7%20ZH-8A2BE2)

A reproducible, leakage-safe multi-exchange (`HKEX` + `KRX`) financial sentiment & `n+1` price-forecasting pipeline built for the **CrowdWisdomTrading AI Agents Developer Assessment**. It ingests real retail discussions (`LIHKG`, `Naver 종목토론실`), quantitatively vetted `Telegram` channels, `Exa.com` news, and 5-year OHLCV bars via official `Apify` actors, scores multilingual sentiment offline using domain-specific transformer models with calibrated abstention, evaluates walk-forward forecasting under strict statistical significance gates, and logs prospective `n+1` checks to an append-only hash-chained ledger.

> **Quick Navigation:** [At a Glance](#at-a-glance) · [Architecture](#architecture) · [Visual Reports](#visual-reports) · [Quickstart](#quickstart) · [Repository Structure](#repository-structure) · [Detailed Benchmarks & Actor Registry](#detailed-benchmarks--actor-registry)

---

## At a Glance

| Requirement / Engineering Pillar | Implementation in This Repo | Verified Evidence |
|---|---|---|
| **Multi-Exchange Asset Universe** | 5 HKEX (`0700.HK`, `9988.HK`, `1810.HK`, `3690.HK`, `1211.HK`) & 5 KRX (`005930.KS`, `000660.KS`, `035420.KS`, `035720.KS`, `005380.KS`) | [`config/universe.yaml`](config/universe.yaml) · `12,261` daily bars |
| **2+ Social Sources / Exchange + Exa** | HKEX: `LIHKG` + vetted institutional `Telegram`; KRX: `Naver 종목토론실` + vetted `Telegram`; `Exa.com` news | `906` valid unique social posts · `359` news items (`249` high-conf) |
| **Multilingual Sentiment & Position** | Two-layer hybrid: Layer-1 `FinBERT` + `KR-FinBert-SC` + `ZH-FinBERT`, Layer-2 selective `gemini-3.5-flash-lite` (`151` escalated, `86` rescued), Empirical Bayes (`τ=5.0`), regex position & `S/R` levels | `gold-75-v1` (`n=73`): `69.9%` Acc / `0.698` Macro-F1 (`+2.7pp` over HF alone) |
| **Causal Walk-Forward & Conformal** | 35-feature `PriceCore_Ensemble_v2` across `46` purged folds (`9,216` OOS obs) + rolling per-ticker conformal `80%`/`90%` bands | `RMSE 0.02862` · Conformal `80.0%–81.5%` / `90.0%–91.6%` |
| **Statistical Honesty Gate** | Date-clustered Diebold–Mariano tests + Benjamini–Hochberg FDR across 10 models; sparse `7`-session sentiment overlays gated **off** | `PriceOnly` (`0.02253`) beats `PlusSocial` (`0.02300`) & `PlusNews` (`0.02357`) |
| **Prospective `n+1` Verification** | Append-only SHA-256 hash-chained `prediction_ledger.jsonl` & `realized_checks.jsonl` scoring finalized bars post-close | `20/20` bands hit · `12-08`: `3/10` (`2.13%` err) -> `12-09`: `6/10` (`1.36%` err) |

### Key Engineering Principles
1. **Zero Lookahead & Strict Session Alignment:** Every social post and Exa news article is normalized to UTC and bucketed against exchange closing calendars (`Asia/Hong_Kong`, `Asia/Seoul`) so only items published before prediction cutoff enter features.
2. **Retail vs. Institutional Separation — No Fake Neutrality:** Institutional HKEX Telegram feeds (`@clsvip`, `@bloombergzh`) are isolated under *Inst / News*, never mixed into retail investor sentiment. Low-coverage assets (`1810.HK`, 1 post) explicitly surface `INSUFFICIENT_SOCIAL` / `MISSING` instead of fabricating `0.0`.
3. **Evidence-Gated Production Policy:** Five-year walk-forward accuracy differences over `ZeroReturn` / `AR1` are **not** statistically significant after date clustering and BH-FDR correction, and adding sparse 10-day sentiment (`n=59` obs, 7 sessions) did not improve OOS MSE. Rather than overfitting noise, `PlusNews` and `PlusSocial` remain gated **off** in `run_manifest.json` until larger multi-month social history accumulates.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["1. Ingestion (Apify + Exa)"]
        direction TB
        S["Social Scrapers<br/>LIHKG · Naver · Vetted Telegram"]
        N["News Collector<br/>Exa.com (249 High-Conf)"]
        M["OHLCV Market<br/>5y Bars (12,261) + KRX Cross-Check"]
    end

    subgraph Hygiene["2. QA & Causal Bucketing"]
        direction TB
        DQ["src/validation/data_quality.py<br/>Spam · Dedup · Alias Match"]
        CAL["session_align.py<br/>UTC -> HKEX / KRX Cutoffs"]
    end

    subgraph NLP["3. Two-Layer Hybrid Sentiment"]
        direction TB
        HF["Layer 1: EN FinBERT · KR-FinBert · ZH-FinBERT<br/>No-Lookahead Lexicon Rescue"]
        GEM["Layer 2: Selective Gemini 3.5 Flash-Lite<br/>Escalates Sarcasm & Low-Conf Cases"]
        SHR["Kish + Empirical Bayes (tau=5)<br/>Abstain Gate & Position Extractor"]
    end

    subgraph Forecast["4. Forecasting & Calibration"]
        direction TB
        ENS["PriceCore_Ensemble_v2 (35 Features)<br/>46 Purged Folds · DM & BH-FDR"]
        CNF["Per-Ticker Rolling Conformal<br/>80% & 90% Price Intervals"]
    end

    subgraph Audit["5. Ledger & Visual Outputs"]
        direction TB
        LGR["prediction_ledger.jsonl<br/>realized_checks.jsonl (SHA-256)"]
        VIS["report_all / HKEX / KRX HTML<br/>& Streamlit Dashboard"]
    end

    S --> DQ --> CAL
    N --> DQ
    M --> CAL
    CAL --> HF --> GEM --> SHR --> ENS --> CNF --> LGR --> VIS
```

---

## Visual Reports

Generated offline via `hsp build-report` into standalone interactive Plotly HTML dashboards ([`report_all.html`](reports/generated/report_all.html), [`report_HKEX.html`](reports/generated/report_HKEX.html), [`report_KRX.html`](reports/generated/report_KRX.html)) ordered strictly by **Social Mentions → Shrunk Sentiment → Direction**:

### Cross-Exchange Dashboard (`ALL`)
![HengSeng Sentiment Agent Cross-Exchange Visual Report](docs/images/report_all_preview.png)

### Exchange-Specific Views (`HKEX` & `KRX`)
<table>
  <tr>
    <th width="50%">HKEX Dashboard (<a href="reports/generated/report_HKEX.html">HTML</a> · <a href="docs/images/report_hkex_preview.png">Full PNG</a>)</th>
    <th width="50%">KRX Dashboard (<a href="reports/generated/report_KRX.html">HTML</a> · <a href="docs/images/report_krx_preview.png">Full PNG</a>)</th>
  </tr>
  <tr>
    <td><img src="docs/images/report_hkex_preview.png" alt="HKEX Visual Report Preview"/></td>
    <td><img src="docs/images/report_krx_preview.png" alt="KRX Visual Report Preview"/></td>
  </tr>
</table>

---

## Quickstart

### Option A — Instant Offline Review (< 60 Seconds, Zero API Keys)

Inspect pre-generated reports, sample artifacts, run metadata, and execute the full test suite locally without spending Apify/Exa credits:

```bash
git clone https://github.com/TejasThate/HengSeng-Sentiment-Price-Prediction-agent.git
cd HengSeng-Sentiment-Price-Prediction-agent

python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1  |  macOS/Linux: source .venv/bin/activate
pip install -e ".[dev]"

pytest -v
```

- **Open Visual Reports:** Open [`reports/generated/report_all.html`](reports/generated/report_all.html), [`report_HKEX.html`](reports/generated/report_HKEX.html), or [`report_KRX.html`](reports/generated/report_KRX.html) in any browser.
- **Inspect Tracked Data & Metrics:** [`data/sample/`](data/sample/) contains sanitized CSV exports (`levels`, `predictions`, `price_bars_tail`, `sentiment_buckets`), while [`reports/generated/`](reports/generated/) holds `metrics.json`, `gold_evaluation.json`, `data_quality_report.json`, and hash-chained ledgers.

### Option B — Full Live End-to-End Pipeline (With Reviewer Tokens)

```bash
cp .env.example .env
# Populate APIFY_TOKEN and EXA_API_KEY (optionally GEMINI_API_KEY for optional LLM comparison)

hsp doctor                    # Verify configs, DuckDB paths, and API/Gemini key readiness
hsp ingest-all --dry-run      # Preview Apify & Exa ingestion payloads without spending credits
hsp ingest-all                # Ingest 5y OHLCV + 10d LIHKG/Naver/Telegram + Exa news into DuckDB
hsp run-pipeline              # Two-layer HF+Gemini sentiment -> S/R levels -> walk-forward -> predict -> reports
# Or re-score sentiment only after adding GEMINI_API_KEY:
# hsp score-sentiment --hybrid-mode selective && hsp eval-gold && hsp build-report
hsp score                     # Optional standalone check of finalized n+1 closes (append-only)
hsp build-report              # Rebuild report_{HKEX,KRX,all}.html & reconcile run_manifest.json
```

> **Optional Live Streamlit UI:** Install `pip install -e ".[dashboard]"` and run `hsp dashboard` (reads your locally populated `data/hsp.duckdb` after ingestion). See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for actor parameters, gold evaluation commands (`hsp gold-blind`, `hsp eval-gold`), and budget guard settings (`apify_total_max_usd: 4.50`).

---

## Repository Structure

```text
hengseng-sentiment-agent/
├── .github/workflows/
│   └── ci.yml                       # Offline CI: secret/raw-data hygiene check + pytest
├── config/
│   ├── universe.yaml                # 10 assets (5 HKEX + 5 KRX) & multilingual aliases
│   ├── ticker_aliases.yaml          # Contextual regex rules & false-positive filters
│   ├── sources.yaml                 # Apify Actor IDs & Exa/market source routing
│   ├── telegram_channels.yaml       # Vetted vs deprioritized/incompatible channel registry
│   └── settings.yaml                # Budget caps, lookback windows & scraper limits
├── src/
│   ├── hsp/
│   │   ├── cli.py                   # Typer CLI entrypoint (`hsp`)
│   │   ├── core/                    # Config, structured logging, UTC & holiday calendar utils
│   │   ├── ingest/                  # Apify (LIHKG, Naver, Telegram, Market), Exa & channel vetting
│   │   ├── sentiment/               # HF FinBERT/KR/ZH inference, lexicon rescue, Kish/EB shrinkage, gold eval
│   │   ├── features/                # Technical indicators & causal session bucketing
│   │   ├── levels/                  # Pivot/swing support & resistance + position extraction
│   │   ├── models/                  # PriceCore_Ensemble_v2, walk-forward CV, DM/BH tests & conformal bands
│   │   ├── reports/                 # Standalone Plotly HTML report generator (`builder.py`)
│   │   ├── storage/                 # DuckDB schema, Parquet persistence & SHA-256 ledgers
│   │   └── dashboard/               # Streamlit dashboard (`app.py`)
│   └── validation/
│       └── data_quality.py          # Dedup, spam scoring, truncation & missingness diagnostics
├── reports/generated/               # Tracked HTML reports, metrics.json, ledgers & gold eval artifacts
├── data/sample/                     # Tracked sanitized sample CSVs for offline inspection
├── docs/
│   ├── images/                      # Rendered PNG previews of generated HTML dashboards
│   ├── LABELING_RUBRIC.md           # rubric-v2.1 protocol & AI-assistance disclosure
│   ├── REPRODUCE.md                 # End-to-end reproduction & Apify actor table
│   └── SECURITY.md                  # Token isolation & hashed author privacy policy
└── tests/                           # Offline unit/integration suite (`test_day1`, `test_day2`, `test_day3_day4`)
```

---

## Detailed Benchmarks & Actor Registry

<details>
<summary><b>1. Asset Universe &amp; 10-Day Coverage Diagnostics (HKEX &amp; KRX)</b></summary>

From [`config/universe.yaml`](config/universe.yaml) and [`reports/generated/coverage_report.csv`](reports/generated/coverage_report.csv) across the `9` trading sessions in the 10-day window (`939` raw social rows -> `906` valid unique: `58` LIHKG, `677` Naver, `171` Telegram; `11` duplicates, `18` flagged spam, `5` quarantined non-duplicates):

| Exchange | Ticker | Company | Sector | Valid Social (10d) | Valid Session Days | Coverage Notes |
|---|---|---|---|---:|---:|---|
| **KRX** | `005380.KS` | Hyundai Motor | Automotive / Mobility | `198` | `4 / 9` (`0.444`) | `187` Naver (`TRUNCATED`) + `11` Telegram |
| **KRX** | `035420.KS` | NAVER Corporation | Internet / AI | `194` | `6 / 9` (`0.667`) | `100` Naver (`TRUNCATED`) + `94` Telegram |
| **KRX** | `035720.KS` | Kakao Corporation | Internet / Platform | `189` | `3 / 9` (`0.333`) | `189` Naver (`TRUNCATED`), `0` Telegram hits |
| **KRX** | `005930.KS` | Samsung Electronics | Semiconductors | `144` | `6 / 9` (`0.667`) | `101` Naver (`TRUNCATED`) + `43` Telegram |
| **KRX** | `000660.KS` | SK Hynix | Semiconductors / HBM | `116` | `3 / 9` (`0.333`) | `100` Naver (`TRUNCATED`) + `16` Telegram |
| **HKEX** | `9988.HK` | Alibaba Group | E-Commerce / Cloud | `32` | `4 / 9` (`0.444`) | `30` LIHKG + `2` Telegram (shrinkage `τ=5`) |
| **HKEX** | `1211.HK` | BYD Company | EVs / Batteries | `23` | `2 / 9` (`0.222`) | `22` LIHKG + `1` Telegram |
| **HKEX** | `0700.HK` | Tencent Holdings | Technology / Internet | `5` | `1 / 9` (`0.111`) | `3` LIHKG + `2` Telegram (`LOW`) |
| **HKEX** | `3690.HK` | Meituan | Local Services / Tech | `4` | `0 / 9` (`0.000`) | Weekend/non-trading timestamps only (`LOW`) |
| **HKEX** | `1810.HK` | Xiaomi Corporation | Consumer Elec. / EV | `1` | `1 / 9` (`0.111`) | Reported `INSUFFICIENT_SOCIAL` (zero fake `0.0`) |

> **Naver Pagination Investigation (`data_quality_report.json`):** Inspected `hgservices/naver-stock-discussion-scraper` Apify input schema directly; it accepts only `stocks`, `dateFrom`, and newest-first `maxResults` without page cursors or `dateTo`. High-volume tickers hit the actor cap (`apify_naver_20261207T184700Z_e5852f36`, `500` items, `TRUNCATED`), so recency truncation is surfaced directly in every table and report badge rather than hidden.

</details>

<details>
<summary><b>2. Official Apify Actor IDs, Exa Integration &amp; Telegram Vetting</b></summary>

All live scraping uses the configured Apify actors and Exa SDK defined in [`config/sources.yaml`](config/sources.yaml) and [`docs/REPRODUCE.md`](docs/REPRODUCE.md):

| Exchange | Stream | Actor Slug / SDK | Actor ID | Notes |
|---|---|---|---|---|
| **HKEX** | LIHKG Search | `claude_code_reviewer/lihkg-scraper-en` *(fb: `lihkg-scraper`)* | `PJDFRxJdpPknN9nYn` *(fb: `pwCnD34epqg3YfeMB`)* | Primary HK retail forum (`catIds=["15"]` finance sweep) |
| **HKEX** | LIHKG Replies | `thescrapelab/lihkg-posts-replies` | `LglGOvjs9zaGTR2vi` | Body-level ticker/alias extraction inside megathreads |
| **KRX** | Naver Finance | `hgservices/naver-stock-discussion-scraper` | `xXFbG2oX6UpaPtcTC` | Filters `postType == itemNewsPrice` auto-alerts |
| **HKEX / KRX** | Telegram | `pomlabs/telegram-channel-scraper` *(fb: `alexmorain/...`)* | `hcagb7uhGdnhn2kmd` *(fb: `GEt2zRzZxbWqVpjhx`)* | Vetted public channels via 100-pt rubric |
| **HKEX / KRX** | Historical OHLCV | `newpo/historical-stock-prices` | `YWZJS3JOlxhGhb9io` | 5-year daily OHLCV (`0` ordering/calendar violations) |
| **KRX** | Market Cross-Check | `huggable_quote/krx-stock-scraper` & `parseforge/naver-finance-scraper` | `fOzr1Krr5KqS139By` · `hfcdSLPz4pVMWKqyo` | Secondary KRX close/bar verification |
| **HKEX / KRX** | Financial News | `exa-py` (`https://api.exa.ai/search`) | `exa-py` (`category: news`) | Queries per asset (`249` high-conf / `110` filtered) |

- **Telegram Vetting (`reports/generated/telegram_source_quality_report.csv`):** Retained KRX `@growthresearch` (`89.4/100`), `@ym_research` (`85.0/100`), `@FastStockNews` (`79.1/100`), `@yeouidostory2` (`75.4/100`) and HKEX institutional/news channels `@clsvip` (`69.8/100`), `@bloombergzh` (`54.6/100`); deprioritized `@corevalue` (high forward/news overlap), `@yeouido_lab` (`0` ticker hits, `86.7%` forwards), `@jin10news` (`39.8/100`), and incompatible invite groups (`@china300trade`, invite hash).

</details>

<details>
<summary><b>3. Purged Walk-Forward Models, 10d Sentiment Ablation &amp; Live Realized Check Ledger</b></summary>

#### 5-Year Purged Walk-Forward Scorecard (`46` Folds, `9,216` OOS Obs, `958` Unique Dates)
From [`reports/generated/metrics.json`](reports/generated/metrics.json):

| Model | RMSE (LogRet) | `R²_OS` vs Zero | Dir Acc | `DM_clust` vs Zero (`p`) | `DM_clust` vs AR1 (`p`) | BH `q` (vs Zero / AR1) |
|---|---:|---:|---:|---:|---:|---|
| `PriceCore_RandomForest` | `0.028621` | `+0.00184` | `51.65%` | `+0.30 (0.763)` | `+1.17 (0.244)` | `1.000 / 0.358` |
| `PriceCore_Ensemble_v2` | `0.028621` | `+0.00183` | `51.34%` | `+0.33 (0.740)` | `+1.47 (0.142)` | `1.000 / 0.354` |
| `PriceCore_HistGB` | `0.028635` | `+0.00089` | `50.92%` | `+0.29 (0.768)` | `+1.85 (0.065)` | `1.000 / 0.291` |
| `PriceCore_ExtraTrees` | `0.028637` | `+0.00073` | `51.80%` | `-0.02 (0.987)` | `+1.22 (0.224)` | `1.000 / 0.358` |
| `PriceCore_Ridge` | `0.028645` | `+0.00016` | `51.12%` | `-0.21 (0.837)` | `+1.07 (0.287)` | `1.000 / 0.358` |
| `ZeroReturn` *(baseline)* | `0.028648` | `0.00000` | `—` | `0.00 (1.000)` | `+1.71 (0.087)` | `1.000 / 0.291` |
| `HistoricalMean` | `0.028669` | `-0.00146` | `50.31%` | `-1.44 (0.151)` | `+1.14 (0.254)` | `0.504 / 0.358` |
| `PriceCore_ElasticNet` | `0.028674` | `-0.00185` | `50.54%` | `-0.79 (0.428)` | `+0.15 (0.881)` | `1.000 / 0.979` |
| `AR1` *(baseline)* | `0.028690` | `-0.00295` | `50.96%` | `-1.71 (0.087)` | `0.00 (1.000)` | `0.437 / 1.000` |
| `EWMADrift` | `0.029111` | `-0.03259` | `51.09%` | `-3.72 (0.0002)` | `-3.38 (0.0008)` | `0.002 / 0.008` |

- **Validation (`< 2025-10-02`, `6,450` obs) vs. Untouched Test (`>= 2025-10-02`, `2,766` obs):** `PriceCore_Ensemble_v2` improves on the untouched test split (`RMSE 0.035270` vs `ZeroReturn 0.035454`, `R²_OS = +0.01036`, `Dir Acc = 52.39%`, `dir_clust p = 0.033`, `DM_clust vs AR1 = +1.87, p = 0.063`) relative to validation (`RMSE 0.025239`, `R²_OS = -0.00543`).
- **Causal Per-Ticker Conformal Calibration:** Rolling out-of-sample coverage ranges from `80.0%` (`000660.KS`) to `81.5%` (`035720.KS`) on 80% bands, and `90.0%` (`3690.HK`) to `91.6%` (`035720.KS`) on 90% bands.

#### 10-Day Sentiment Overlay Ablation (`n = 59` Obs Across `7` Sessions)
| Variant | RMSE (LogRet) | `R²_OS` vs Zero | Dir Acc | `DM_clust` vs PriceOnly (`p`) | Production Status |
|---|---:|---:|---:|---:|---|
| **`PriceOnly`** | **`0.022534`** | **`+0.03686`** | **`54.24%`** | `0.00 (1.000)` | **Active Default** |
| `PlusSocial` | `0.022999` | `-0.00326` | `55.93%` | `-0.67 (0.526)` *(unclust `p=0.351`)* | Gated **OFF** |
| `PlusBoth` | `0.023132` | `-0.01494` | `54.24%` | `-0.94 (0.383)` *(unclust `p=0.118`)* | Gated **OFF** |
| `PlusNews` | `0.023568` | `-0.05354` | `50.85%` | `-1.50 (0.185)` *(unclust `p=0.038`)* | Disabled |

#### Prospective `n+1` Live Verification ([`realized_checks.jsonl`](reports/generated/realized_checks.jsonl))
| Session Date | Model Rev | Tickers Scored | Direction HITs | Mean Abs Price Err% | 80% Conformal In-Band | 90% Conformal In-Band |
|---|---|---:|---:|---:|---:|---:|
| **`2026-12-08`** | `v1` | `10 / 10` (`FINAL_SCORED`) | `3 / 10` (`30.0%`) | `2.13%` | `10 / 10` (`100%`) | `10 / 10` (`100%`) |
| **`2026-12-09`** | `v2` (`Ensemble_v2`) | `10 / 10` (`FINAL_SCORED`) | `6 / 10` (`60.0%`) | `1.36%` | `10 / 10` (`100%`) | `10 / 10` (`100%`) |

> With only `10` assets per session, live check results demonstrate end-to-end operational integrity (immutable ledger + finalized close settlement guards), **not** statistical proof of live alpha.

</details>

<details>
<summary><b>4. Multilingual Sentiment Gold Evaluation, Error Analysis &amp; Disclosure (<code>rubric-v2.1</code>)</b></summary>

Evaluated against [`reports/generated/gold_eval_75_v1.csv`](reports/generated/gold_eval_75_v1.csv) under [`docs/LABELING_RUBRIC.md`](docs/LABELING_RUBRIC.md) ([`gold_evaluation.json`](reports/generated/gold_evaluation.json), [`gold_eval_manifest.json`](reports/generated/gold_eval_manifest.json)):

- **Live Layer-2 Escalation (`gemini-3.5-flash-lite`, selective):** `151 / 1,265` tricky posts escalated (`0` errors), **`86` posts rescued** from Layer-1 HF abstentions (`231 -> 147` abstained across the corpus), and **`52` promo/off-topic rows rejected**.
- **Overall (`n = 73` matched of `75`; `2` unmatched keys):** Accuracy **`69.86%`** (`95% CI [58.6%, 79.2%]`), Macro-F1 **`0.6978`**, Cohen's `κ = 0.5466`, Calibration `Brier = 0.5342` / `ECE = 0.1941`; Non-abstained coverage `80.82%` (`14` abstained) — up from `67.12%` Acc / `0.6706` F1 / `75.34%` coverage on Layer-1 HF alone.
- **By Language:** English (`n=25`): **`72.00%`** Acc (`0.7242` F1, `84.0%` cov) · Chinese (`n=23`): `69.57%` Acc (`0.6833` F1, `65.2%` cov) · Korean (`n=25`): **`68.00%`** Acc (`0.6798` F1, `92.0%` cov); Naver social slice reached `75.00%` Acc (`0.7504` F1, `100%` cov).
- **Chronological Korean Layer-1 Error Analysis (`korean_error_analysis.json`, `60%` dev / `40%` untouched holdout before `2026-12-07 06:33:46 UTC`):** Zero-lookahead phrase/negation/sarcasm rescue + calibration raised Layer-1 `KR-FinBert` accuracy on `dev (n=15)` from `60.0%` -> `66.7%`, and on `untouched holdout (n=10)` from `30.0%` (`0.2879` F1) -> **`50.0%`** (`0.4667` F1).
- **Mandatory Disclosures & Limitations:**
  1. **Gold Provenance:** `gold-75-v1` (`31` neutral, `25` bullish, `19` bearish) was drafted with Claude Code assistance (`human_verified_claude_draft`, `n=1` rater) without viewing HF or Gemini predictions, and includes `4` bare-URL rows and `3` flagged off-target rows (`inter_annotator_kappa_available = false`). Treat `69.9%` as a baseline diagnostic; formal claims require a clean bare-URL-filtered `>= 100/lang` multi-rater holdout (`hsp gold-blind --exclude-csv reports/generated/gold_eval_75_v1.csv`).
  2. **Chinese Model Tradeoff:** Uses `hw2942/bert-base-chinese-finetuning-financial-news-sentiment-v2` (`409 MB` disk-budget swap), weaker on colloquial LIHKG Cantonese slang (`20%` non-abstained coverage on LIHKG vs `97.6%` on Exa news).
  3. **Privacy & Key Safety:** `.env`, raw Apify/Exa payloads, and DuckDB binaries are excluded from version control and checked in CI; author handles are hashed (`sha256` prefix) in public outputs per [`docs/SECURITY.md`](docs/SECURITY.md).

</details>
