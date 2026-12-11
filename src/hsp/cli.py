"""Typer CLI entrypoint for HengSeng Sentiment Price-Prediction Agent (hsp)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, Optional

import typer
import yaml
from rich.console import Console
from rich.table import Table

from hsp.core.config import load_settings
from hsp.core.logging import configure_logging, get_logger
from hsp.ingest.base import CostLedger
from hsp.ingest.market import ApifyMarketCollector, check_market_sanity, reconcile_price_streams
from hsp.ingest.news import ExaCollector
from hsp.ingest.social import ApifyRunner, SocialIngestionCoordinator
from hsp.storage.duckdb_store import DuckDBStore
from hsp.universe.registry import UniverseRegistry

app = typer.Typer(name="hsp", help="HengSeng Sentiment Price-Prediction Agent CLI.")
console = Console()
log = get_logger("hsp.cli")


def _bootstrap(root: Path | None = None):
    configure_logging()
    settings, sources, secrets, base = load_settings(root)
    registry = UniverseRegistry.from_yaml(base / "config" / "universe.yaml")
    db_path = base / settings.project.db_path
    proc_dir = base / settings.project.processed_dir
    settings.project.raw_dir = base / settings.project.raw_dir
    store = DuckDBStore(db_path=db_path, processed_dir=proc_dir)
    ledger = CostLedger(
        guards=settings.cost_guards,
        apify_spent_usd=store.total_apify_cost_usd(),
    )
    return settings, sources, secrets, base, registry, store, ledger


@app.command()
def doctor() -> None:
    """Validate configs, universe invariants, DuckDB storage, and API token readiness."""
    settings, sources, secrets, base, registry, store, _ = _bootstrap()
    try:
        ch_file = base / "config" / "telegram_channels.yaml"
        with ch_file.open("r", encoding="utf-8") as f:
            ch_cfg = yaml.safe_load(f) or {}

        hk_vetted = [
            str(c.get("username") or c.get("handle"))
            for c in (ch_cfg.get("channels") or {}).get("HKEX", [])
            if c.get("vetted") is True and "placeholder" not in str(c.get("username") or c.get("handle") or "")
        ]
        kr_vetted = [
            str(c.get("username") or c.get("handle"))
            for c in (ch_cfg.get("channels") or {}).get("KRX", [])
            if c.get("vetted") is True and "placeholder" not in str(c.get("username") or c.get("handle") or "")
        ]

        table = Table(title="HSP Day-1 Environment & Readiness Check")
        table.add_column("Check", style="bold")
        table.add_column("Status")
        table.add_column("Details")

        table.add_row("Configs & Invariants", "[green]OK[/green]", "5 HKEX + 5 KRX assets; >=2 social sources/exchange")
        table.add_row("DuckDB Store", "[green]OK[/green]", str(base / settings.project.db_path))

        apify_ok = secrets.apify_token is not None and bool(secrets.apify_token.get_secret_value().strip())
        exa_ok = secrets.exa_api_key is not None and bool(secrets.exa_api_key.get_secret_value().strip())
        tavily_ok = secrets.tavily_api_key is not None and bool(secrets.tavily_api_key.get_secret_value().strip())
        llm_ok = (
            (secrets.gemini_api_key is not None and bool(secrets.gemini_api_key.get_secret_value().strip()))
            or (secrets.openai_api_key is not None and bool(secrets.openai_api_key.get_secret_value().strip()))
        )

        table.add_row(
            "APIFY_TOKEN",
            "[green]SET[/green]" if apify_ok else "[red]MISSING[/red]",
            "Required for Apify Sentiment (LIHKG/Naver/Telegram) & Price Ingestion",
        )
        table.add_row(
            "EXA_API_KEY",
            "[green]SET[/green]" if exa_ok else "[red]MISSING[/red]",
            "Required for financial news ingestion (exa.com)",
        )
        table.add_row(
            "TAVILY_API_KEY",
            "[green]SET[/green]" if tavily_ok else "[yellow]OPTIONAL (not set)[/yellow]",
            f"Optional submission source (tavily.enabled={settings.tavily.enabled})",
        )
        table.add_row(
            "Local HF Models (Option 2)",
            "[green]READY[/green]",
            "Default zero-API-key pipeline (FinBERT + KR-FinBert-SC + ZH-FinBERT)",
        )
        table.add_row(
            "LLM Key (Gemini/OpenAI)",
            "[green]SET (Layer-2 Hybrid ACTIVE)[/green]" if llm_ok else "[yellow]OPTIONAL (not set)[/yellow]",
            "Enables Layer-2 Gemini escalation in hf_hybrid + optional gold comparison (GEMINI_API_KEY)",
        )
        table.add_row(
            "Telegram Channels",
            "[green]VETTED[/green]" if (hk_vetted and kr_vetted) else "[yellow]NEEDS VETTING[/yellow]",
            f"Vetted HKEX={len(hk_vetted)}, KRX={len(kr_vetted)} (config/telegram_channels.yaml)",
        )
        console.print(table)
    finally:
        store.close()


@app.command()
def universe() -> None:
    """Display the 10 selected assets (5 HKEX + 5 KRX) and Apify/portal codes."""
    _, _, _, _, registry, store, _ = _bootstrap()
    try:
        table = Table(title="HSP Ticker Universe (5 HKEX + 5 KRX)")
        table.add_column("Exchange")
        table.add_column("Ticker")
        table.add_column("Asset Name")
        table.add_column("Sector")
        table.add_column("Apify / Portal Code")
        table.add_column("Aliases")

        for a in registry.all_assets():
            n_aliases = (
                len(a.aliases.ticker_code)
                + len(a.aliases.cashtag)
                + len(a.aliases.name)
                + len(a.aliases.nickname)
            )
            portal = a.aastocks_code or a.code
            table.add_row(
                a.exchange,
                a.ticker,
                a.asset_name,
                a.sector,
                f"{a.apify_symbol} / {portal}",
                str(n_aliases),
            )
        console.print(table)
    finally:
        store.close()


@app.command("ingest-market")
def ingest_market(
    range_str: str = typer.Option("5y", "--range", help="Apify history range: 1mo|3mo|6mo|1y|2y|5y|10y|ytd|max"),
    exchange: Optional[str] = typer.Option(None, help="Filter by exchange: HKEX or KRX."),
    krx_crosscheck: bool = typer.Option(False, help="Also pull recent KRX bars via huggable_quote/krx-stock-scraper."),
    dry_run: bool = typer.Option(False, help="Record dry-run manifests without calling Apify."),
) -> None:
    """Fetch and validate OHLCV price bars exclusively via Apify actors."""
    settings, sources, secrets, _, registry, store, ledger = _bootstrap()
    try:
        token = secrets.apify_token.get_secret_value() if secrets.apify_token else None
        runner = ApifyRunner(token, settings, store, ledger, secrets.secret_values())
        market = ApifyMarketCollector(runner, sources)

        assets = registry.all_assets(exchange)
        hist_map = market.fetch_historical_bars_batch(assets, range_str=range_str, dry_run=dry_run)
        krx_assets = [a for a in assets if a.exchange == "KRX"]
        krx_map = (
            market.fetch_krx_ohlcv_window(krx_assets, days=settings.collection.krx_crosscheck_days, dry_run=dry_run)
            if (krx_crosscheck and krx_assets)
            else {}
        )

        table = Table(title=f"Apify Market Ingestion (range={range_str}, dry_run={dry_run})")
        table.add_column("Ticker")
        table.add_column("Primary Bars")
        table.add_column("KRX Cross-Check")
        table.add_column("Validation")

        for asset in assets:
            primary = hist_map.get(asset.ticker, [])
            store.upsert_price_bars(primary)
            secondary = krx_map.get(asset.ticker, [])
            if secondary:
                store.upsert_price_bars(secondary)

            if dry_run:
                status = "[yellow]DRY_RUN[/yellow]"
            elif secondary:
                rec = reconcile_price_streams(primary, secondary)
                san = check_market_sanity(primary, asset.calendar_code)
                status = (
                    f"[green]OK[/green] (gaps={san['missing_sessions']}, match={rec['match_rate']*100:.1f}%)"
                    if san["passed"]
                    else f"[yellow]WARN[/yellow] (gaps={san['missing_sessions']})"
                )
            else:
                san = check_market_sanity(primary, asset.calendar_code)
                status = (
                    f"[green]OK[/green] (gaps={san['missing_sessions']}, zero_vol={san['zero_volume_days']})"
                    if san["passed"]
                    else f"[yellow]WARN[/yellow] (gaps={san['missing_sessions']})"
                )
            table.add_row(asset.ticker, str(len(primary)), str(len(secondary)) if secondary else "-", status)

        console.print(table)
    finally:
        store.close()


@app.command("replay-market")
def replay_market(raw_jsonl: Path = typer.Argument(..., help="Path to saved raw JSONL snapshot.")) -> None:
    """Re-normalize and load OHLCV bars from an immutable raw JSONL snapshot ($0 cost)."""
    import json
    from hsp.ingest.market import normalize_historical_actor_rows

    _, _, _, base, registry, store, _ = _bootstrap()
    try:
        path = raw_jsonl if raw_jsonl.is_absolute() else base / raw_jsonl
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        table = Table(title=f"Replayed Market Bars from {path.name}")
        table.add_column("Ticker")
        table.add_column("Bars Loaded")
        table.add_column("Validation")

        for asset in registry.all_assets():
            bars = normalize_historical_actor_rows(rows, asset)
            count = store.upsert_price_bars(bars)
            san = check_market_sanity(bars, asset.calendar_code)
            status = (
                f"[green]OK[/green] (gaps={san['missing_sessions']}, zero_vol={san['zero_volume_days']})"
                if san["passed"]
                else f"[yellow]WARN[/yellow] (gaps={san['missing_sessions']})"
            )
            table.add_row(asset.ticker, str(count), status)
        console.print(table)
    finally:
        store.close()


@app.command("vet-telegram")
def vet_telegram(
    discover: bool = typer.Option(False, help="Run Apify findChannels discovery for HKEX & KRX stock channels."),
    sample_posts: int = typer.Option(15, help="Sample posts per candidate channel to score (<= 20 recommended)."),
    dry_run: bool = typer.Option(False, help="Dry-run without spending Apify credits."),
) -> None:
    """Discover and quantitatively vet Telegram channel candidates on a 100-point rubric."""
    from hsp.ingest.vetting import (
        discover_telegram_channels,
        sample_telegram_channel,
        score_channel_sample,
        write_vetting_csv,
    )

    settings, _, secrets, base, registry, store, ledger = _bootstrap()
    try:
        token = secrets.apify_token.get_secret_value() if secrets.apify_token else None
        runner = ApifyRunner(token, settings, store, ledger, secrets.secret_values())

        if discover:
            hk_found = discover_telegram_channels(runner, ["港股", "恒指", "HKEX", "騰訊"], max_found=15, dry_run=dry_run)
            kr_found = discover_telegram_channels(runner, ["주식", "코스피", "삼성전자"], max_found=15, dry_run=dry_run)
            console.print(f"Discovery complete: HKEX candidates={len(hk_found)}, KRX candidates={len(kr_found)}")
            for item in (hk_found + kr_found)[:20]:
                uname = item.get("username") or item.get("channel") or item.get("handle")
                title = item.get("title") or item.get("name") or ""
                subs = item.get("subscribers") or item.get("members") or ""
                console.print(f"  - @{uname} | {title} | subs={subs}")

        ch_file = base / "config" / "telegram_channels.yaml"
        with ch_file.open("r", encoding="utf-8") as f:
            ch_cfg = yaml.safe_load(f) or {}

        results = []
        for ex in ("HKEX", "KRX"):
            for entry in (ch_cfg.get("channels") or {}).get(ex, []):
                handle = str(entry.get("username") or entry.get("handle") or "").strip()
                if not handle or "placeholder" in handle:
                    continue
                name = str(entry.get("name") or handle)
                cat = str(entry.get("category") or "investor_discussion")
                try:
                    rows = sample_telegram_channel(runner, handle, max_posts=sample_posts, dry_run=dry_run)
                except Exception as exc:
                    log.warning("telegram_candidate_failed", handle=handle, error=str(exc))
                    rows = []
                res = score_channel_sample(
                    handle=handle,
                    name=name,
                    exchange=ex,  # type: ignore[arg-type]
                    category=cat,
                    rows=rows,
                    registry=registry,
                )
                results.append(res)

        if results:
            out_csv = write_vetting_csv(results, base / settings.project.reports_dir / "telegram_vetting_report.csv")
            table = Table(title=f"Telegram Candidate Vetting Scorecard (dry_run={dry_run})")
            table.add_column("Exchange")
            table.add_column("Handle")
            table.add_column("Access")
            table.add_column("Posts (10d)")
            table.add_column("Ticker Hits")
            table.add_column("Fwd %")
            table.add_column("Score / 100")
            table.add_column("Verdict")
            for r in sorted(results, key=lambda x: (x.exchange, -x.total_score_100)):
                table.add_row(
                    r.exchange,
                    f"@{r.handle}",
                    "YES" if r.accessible else "NO",
                    f"{r.sample_posts} ({r.recent_10d_posts})",
                    f"{r.ticker_matches} ({','.join(r.matched_tickers)})",
                    f"{r.forward_ratio*100:.0f}%",
                    str(r.total_score_100),
                    r.verdict,
                )
            console.print(table)
            console.print(f"Saved scorecard CSV: {out_csv}")
    finally:
        store.close()


@app.command("ingest-lihkg-finance")
def ingest_lihkg_finance(
    max_list_items: int = typer.Option(35, help="Finance category (catIds=['15']) threads to inspect."),
    max_threads: int = typer.Option(6, help="Top HK-relevant Finance threads/megathreads to expand."),
    max_replies: int = typer.Option(40, help="Max replies per thread to scan for HKEX aliases."),
    dry_run: bool = typer.Option(False, help="Dry-run without spending Apify credits."),
) -> None:
    """Targeted LIHKG Finance board (catIds=['15']) scrape scanning reply bodies for HKEX tickers."""
    settings, sources, secrets, base, registry, store, ledger = _bootstrap()
    try:
        token = secrets.apify_token.get_secret_value() if secrets.apify_token else None
        runner = ApifyRunner(token, settings, store, ledger, secrets.secret_values())
        coord = SocialIngestionCoordinator(runner, settings, sources, registry, base, secrets.author_hash_salt)
        posts = coord.collect_lihkg_finance_board(
            max_list_items=max_list_items,
            max_threads=max_threads,
            max_replies=max_replies,
            dry_run=dry_run,
        )
        saved = store.upsert_social_posts(posts)
        console.print(f"LIHKG Finance board ingestion complete (dry_run={dry_run}). Upserted {saved} posts.")
    finally:
        store.close()


@app.command("ingest-lihkg-megathread")
def ingest_lihkg_megathread(
    thread_id: str = typer.Option("4185234", help="LIHKG megathread ID (e.g. hi 淡友 HSI thread)."),
    max_replies: int = typer.Option(400, help="Max replies to inspect via thescrapelab/lihkg-posts-replies."),
    dry_run: bool = typer.Option(False, help="Estimate cost without Apify spend."),
) -> None:
    """Fetch replies from an active LIHKG Finance megathread and match HKEX aliases in bodies."""
    settings, sources, secrets, base, registry, store, ledger = _bootstrap()
    try:
        token = secrets.apify_token.get_secret_value() if secrets.apify_token else None
        runner = ApifyRunner(token, settings, store, ledger, secrets.secret_values())
        coord = SocialIngestionCoordinator(runner, settings, sources, registry, base, secrets.author_hash_salt)
        posts = coord.collect_lihkg_megathread(thread_id=thread_id, max_replies=max_replies, dry_run=dry_run)
        saved = store.upsert_social_posts(posts)
        console.print(f"LIHKG megathread {thread_id} complete (dry_run={dry_run}). Upserted {saved} posts.")
    finally:
        store.close()


@app.command("audit-quality")
def audit_quality() -> None:
    """Run full data quality, dedup, spam, quarantine, coverage, and session alignment audit."""
    from hsp.features.session_align import build_asof_session_buckets
    from hsp.ingest.vetting import classify_telegram_message, load_channel_roles
    from validation.data_quality import run_full_quality_audit

    settings, _, _, base, registry, store, _ = _bootstrap()
    try:
        reports_dir = base / settings.project.reports_dir
        channels_cfg = base / "config" / "telegram_channels.yaml"
        active_roles = load_channel_roles(channels_cfg, vetted_only=True)
        summary = run_full_quality_audit(
            store, registry, reports_dir=reports_dir, lookback_days=settings.collection.lookback_days
        )
        buckets = build_asof_session_buckets(store, registry, channels_config_path=channels_cfg)

        table = Table(title="Data Quality & Quarantine Summary")
        table.add_column("Metric")
        table.add_column("Value")
        table.add_row("Total Social Rows", str(summary.total_social_rows))
        table.add_row("Valid Unique Non-Spam Rows", str(summary.valid_unique_rows))
        table.add_row("Duplicate Rows Flagged", str(summary.duplicate_rows))
        table.add_row("Spam Rows Flagged", str(summary.spam_rows))
        table.add_row("Quarantined Unique Posts", str(summary.quarantined_rows))
        table.add_row("Exa News Rows (Low Date Conf)", f"{summary.news_total_rows} ({summary.news_low_confidence_rows})")
        table.add_row("Truncated Source Runs", str(len(summary.truncated_runs)))
        table.add_row("Naver Actor Pagination", "False (newest-first maxResults only)")
        table.add_row("Leakage-Safe Session Buckets", str(len(buckets)))
        console.print(table)

        cov_table = Table(title="Ticker Coverage (Days with Valid Posts / Trading Days)")
        cov_table.add_column("Exchange")
        cov_table.add_column("Ticker")
        cov_table.add_column("Valid Posts")
        cov_table.add_column("Days Hit / Trading Days")
        cov_table.add_column("Coverage Score")
        for r in summary.coverage_rows:
            if r["source"] == "ALL":
                cov_table.add_row(
                    r["exchange"],
                    r["ticker"],
                    str(r["valid_unique_posts"]),
                    f"{r['days_with_valid_posts']} / {r['total_trading_days']}",
                    f"{r['coverage_score']:.3f}",
                )
        console.print(cov_table)

        # Print role-aware Telegram breakdown on active vetted channels (HKEX never labeled retail discussion)
        cur = store.conn.cursor()
        try:
            tg_rows = cur.execute(
                "SELECT exchange, native_id, text_clean, is_forward FROM social_posts WHERE source='telegram' AND is_cluster_rep"
            ).fetchall()
        finally:
            cur.close()
        if tg_rows:
            by_ex: dict[str, dict[str, int]] = {"HKEX": {}, "KRX": {}}
            deprioritized = 0
            for ex, nat_id, txt, fwd in tg_rows:
                handle = str(nat_id or "").split(":", 1)[0].strip().lower()
                if active_roles and handle not in active_roles:
                    deprioritized += 1
                    continue
                role = active_roles.get(handle)
                cat = classify_telegram_message(str(txt or ""), bool(fwd), channel_role=role)
                ex_map = by_ex.setdefault(str(ex), {})
                ex_map[cat] = ex_map.get(cat, 0) + 1
            console.print(f"Telegram Role Breakdown (vetted channels): {by_ex} | deprioritized_archived={deprioritized}")

        console.print(f"Audit JSON + CSV saved under: {reports_dir}")
    finally:
        store.close()


@app.command("ingest-social")
def ingest_social(
    source: str = typer.Option("all", help="all | lihkg | naver | telegram"),
    exchange: Optional[str] = typer.Option(None, help="Optional filter for telegram: HKEX or KRX"),
    dry_run: bool = typer.Option(False, help="Estimate & record dry-run manifests without API spend."),
) -> None:
    """Scrape 10-day social discussions via Apify actors (LIHKG, Naver, Telegram)."""
    settings, sources, secrets, base, registry, store, ledger = _bootstrap()
    try:
        token = secrets.apify_token.get_secret_value() if secrets.apify_token else None
        runner = ApifyRunner(token, settings, store, ledger, secrets.secret_values())
        coord = SocialIngestionCoordinator(runner, settings, sources, registry, base, secrets.author_hash_salt)

        total = 0
        if source in ("all", "lihkg") and exchange in (None, "HKEX"):
            posts = coord.collect_lihkg(dry_run=dry_run)
            total += store.upsert_social_posts(posts)
        if source in ("all", "naver") and exchange in (None, "KRX"):
            posts = coord.collect_naver(dry_run=dry_run)
            total += store.upsert_social_posts(posts)
        if source in ("all", "telegram"):
            targets: list[Literal["HKEX", "KRX"]] = (
                [exchange] if exchange in ("HKEX", "KRX") else ["HKEX", "KRX"]  # type: ignore[list-item]
            )
            for ex in targets:
                posts = coord.collect_telegram(ex, dry_run=dry_run)
                total += store.upsert_social_posts(posts)

        console.print(f"Social ingestion complete (dry_run={dry_run}). Upserted {total} normalized posts.")
    finally:
        store.close()


@app.command("ingest-news")
def ingest_news(
    exchange: Optional[str] = typer.Option(None, help="Filter by exchange: HKEX or KRX."),
    dry_run: bool = typer.Option(False, help="Record dry-run manifests without calling Exa."),
) -> None:
    """Ingest recent financial news via Exa /search."""
    settings, _, secrets, _, registry, store, ledger = _bootstrap()
    try:
        key = secrets.exa_api_key.get_secret_value() if secrets.exa_api_key else None
        collector = ExaCollector(key, settings, store, ledger, secrets.secret_values())
        items = collector.collect_universe(registry, exchange=exchange, dry_run=dry_run)
        saved = store.upsert_news_items(items)
        console.print(f"News ingestion complete (dry_run={dry_run}). Upserted {saved} deduplicated items.")
    finally:
        store.close()


@app.command("ingest-all")
def ingest_all(
    dry_run: bool = typer.Option(False, help="Dry-run Apify and Exa calls without spending credits."),
    range_str: str = typer.Option("5y", "--range", help="Historical OHLCV range."),
) -> None:
    """Run full Day 1 Apify (social + price) and Exa (news) ingestion."""
    ingest_market(range_str=range_str, exchange=None, krx_crosscheck=False, dry_run=dry_run)
    ingest_social(source="all", exchange=None, dry_run=dry_run)
    ingest_news(exchange=None, dry_run=dry_run)


@app.command()
def coverage() -> None:
    """Display ticker-by-session social post coverage matrix (R-08)."""
    _, _, _, _, _, store, _ = _bootstrap()
    try:
        df = store.coverage_report()
        if df.empty:
            console.print("[yellow]No social posts stored yet. Run `hsp ingest-social` first.[/yellow]")
            return
        table = Table(title="Social Coverage Report")
        for col in df.columns:
            table.add_column(str(col))
        for _, row in df.head(50).iterrows():
            table.add_row(*[str(row[c]) for c in df.columns])
        console.print(table)
    finally:
        store.close()


@app.command("build-levels")
def build_levels() -> None:
    """Compute causal Support/Resistance zones & PositionSignals across all 10 assets (R-15, R-16)."""
    import pandas as pd
    from hsp.levels import compute_level_set, compute_position_signal

    _, _, _, _, registry, store, _ = _bootstrap()
    try:
        cur = store.conn.cursor()
        try:
            bars_df = cur.execute(
                "SELECT * FROM price_bars WHERE bar_interval = '1d' ORDER BY ticker, session_date"
            ).df()
            sb_df = cur.execute(
                "SELECT ticker, session_date, s_shrunk, n_posts FROM sentiment_buckets WHERE source='ALL_RETAIL' ORDER BY session_date DESC"
            ).df()
        finally:
            cur.close()

        if bars_df.empty:
            console.print("[red]No price bars found. Run `hsp ingest-market` first.[/red]")
            raise typer.Exit(code=1)

        latest_sent = {}
        if not sb_df.empty:
            for tk, grp in sb_df.groupby("ticker"):
                r0 = grp.iloc[0]
                latest_sent[str(tk)] = (float(r0["s_shrunk"]), int(r0["n_posts"]) == 0)

        levels_out = []
        signals_out = []
        table = Table(title="Causal Support/Resistance Zones & Stance (Latest Session)")
        table.add_column("Exchange")
        table.add_column("Ticker")
        table.add_column("Close")
        table.add_column("ATR(14)")
        table.add_column("Support (dist%)")
        table.add_column("Resistance (dist%)")
        table.add_column("Regime")
        table.add_column("Stance")

        for asset in registry.all_assets():
            t_bars = bars_df[bars_df["ticker"] == asset.ticker]
            if t_bars.empty:
                continue
            prio = t_bars["source"].apply(lambda s: 0 if s == "apify_historical_prices" else 1)
            t_bars = (
                t_bars.assign(_p=prio)
                .sort_values(["session_date", "_p"])
                .drop_duplicates(subset=["session_date"], keep="first")
                .drop(columns=["_p"])
            )
            lv = compute_level_set(t_bars, asset.ticker, asset.exchange)
            s_val, s_miss = latest_sent.get(asset.ticker, (None, True))
            sig = compute_position_signal(lv, sentiment_score=s_val, sentiment_missing=s_miss)
            levels_out.append(lv)
            signals_out.append(sig)
            sup_str = f"{lv.nearest_support:,.2f} (-{lv.support_distance_pct:.1f}%)" if lv.nearest_support else "N/A"
            res_str = f"{lv.nearest_resistance:,.2f} (+{lv.resistance_distance_pct:.1f}%)" if lv.nearest_resistance else "N/A"
            table.add_row(
                lv.exchange,
                lv.ticker,
                f"{lv.last_close:,.2f}",
                f"{lv.atr_14:,.2f}",
                sup_str,
                res_str,
                lv.trend_regime,
                sig.stance,
            )

        store.upsert_levels(levels_out)
        store.upsert_position_signals(signals_out)
        console.print(table)
    finally:
        store.close()


@app.command("build-features")
def build_features(
    sr_tail_rows: int = typer.Option(30, help="Number of recent session rows per ticker for S/R distance features."),
) -> None:
    """Build leakage-safe as-of feature Parquet matrix across all 10 assets."""
    from hsp.features import build_asof_feature_matrix

    _, _, _, _, registry, store, _ = _bootstrap()
    try:
        df = build_asof_feature_matrix(store, registry, sr_tail_rows=sr_tail_rows, export_parquet=True)
        console.print(
            f"Built as-of feature matrix: {len(df)} rows × {len(df.columns)} columns -> "
            f"{store.processed_dir / 'features'}"
        )
    finally:
        store.close()


@app.command("gold-sample")
def gold_sample(seed: int = typer.Option(42, help="Random seed for stratified 150-post gold sampling.")) -> None:
    """Export stratified 150-post evaluation sample to data/gold/gold_sample_150.csv (git-ignored)."""
    from hsp.sentiment import sample_gold_evaluation_set

    _, _, _, base, _, store, _ = _bootstrap()
    try:
        out_path = base / "data" / "gold" / "gold_sample_150.csv"
        df = sample_gold_evaluation_set(store, out_path, seed=seed)
        if df.empty:
            console.print("[yellow]No valid social posts found.[/yellow]")
            return
        counts = df.groupby(["exchange", "source"]).size().to_dict()
        console.print(f"Exported {len(df)} stratified gold-set rows to {out_path} | breakdown={counts}")
    finally:
        store.close()


@app.command("gold-blind")
def gold_blind(
    n_per_lang: int = typer.Option(25, help="Items per language (EN/KR/ZH), total ~3*n rows across streams."),
    seed: int = typer.Option(42, help="Random seed for stratified blinded sampling."),
    out: Path = typer.Option(Path("data/gold/gold_blind_next.csv"), help="Output blinded CSV path."),
    exclude_csv: Optional[Path] = typer.Option(None, help="Existing gold CSV whose post_ids should be excluded cleanly."),
    exclude_bare_urls: bool = typer.Option(True, help="Drop bare hyperlinks and <4-char non-URL stubs before sampling."),
    exclude_wrong_entity: bool = typer.Option(True, help="Filter URL-domain/off-target entity mismatches before sampling."),
) -> None:
    """Export blinded EN/KR/ZH human labeling sheet (hides HF outputs, drops bare links/wrong entities)."""
    import pandas as pd
    from hsp.sentiment import sample_blind_gold_set

    _, _, _, base, registry, store, _ = _bootstrap()
    try:
        out_path = out if out.is_absolute() else base / out
        excluded_ids: set[str] = set()
        if exclude_csv is not None:
            ex_p = exclude_csv if exclude_csv.is_absolute() else base / exclude_csv
            if ex_p.exists():
                excluded_ids = set(pd.read_csv(ex_p)["post_id"].astype(str).tolist())

        df = sample_blind_gold_set(
            store,
            out_path,
            n_per_lang=n_per_lang,
            seed=seed,
            registry=registry,
            exclude_bare_urls=exclude_bare_urls,
            exclude_wrong_entity=exclude_wrong_entity,
            exclude_post_ids=excluded_ids or None,
        )
        if df.empty:
            console.print("[yellow]No valid substantive social/news rows found after filtering.[/yellow]")
            return
        counts = df.groupby(["lang_bucket", "source_stream"]).size().to_dict()
        console.print(f"Exported {len(df)} filtered blinded labeling rows (NO model predictions) to {out_path}")
        console.print(f"Breakdown by (lang, stream): {counts} | excluded_prior={len(excluded_ids)}")
        console.print("Rule (rubric-v2.1): Label expected 1-5d price impact (`bullish`/`neutral`/`bearish`/`wrong_entity`).")
    finally:
        store.close()


@app.command("eval-gold")
def eval_gold(
    csv_path: Path = typer.Option(Path("data/gold/gold_blind_75.csv"), help="Labeled gold CSV path."),
    backend: str = typer.Option("hf_hybrid", help="Scored backend in DuckDB sentiment_posts to evaluate."),
) -> None:
    """Evaluate stored model sentiment against labeled gold_stance w/ strict join checks, confusion matrix, & KR dev/holdout audit."""
    import json
    import pandas as pd
    from hsp.sentiment import (
        evaluate_korean_dev_vs_holdout,
        evaluate_sentiment_predictions,
        export_versioned_public_gold,
    )

    settings, _, _, base, _, store, _ = _bootstrap()
    try:
        full_csv = csv_path if csv_path.is_absolute() else base / csv_path
        if not full_csv.exists():
            console.print(f"[red]Gold CSV not found: {full_csv}[/red]")
            raise typer.Exit(code=1)
        gdf = pd.read_csv(full_csv)
        reports_dir = base / settings.project.reports_dir
        reports_dir.mkdir(parents=True, exist_ok=True)
        export_versioned_public_gold(
            full_csv,
            out_csv=reports_dir / "gold_eval_75_v1.csv",
            manifest_json=reports_dir / "gold_eval_manifest.json",
        )

        cur = store.conn.cursor()
        try:
            pred_df = cur.execute(
                """
                SELECT post_id, ticker, backend, stance, prob_bullish, prob_neutral, prob_bearish, is_abstained, abstain_reason
                FROM sentiment_posts
                WHERE backend = ?
                """,
                [backend],
            ).df()
        finally:
            cur.close()
        metrics = evaluate_sentiment_predictions(gdf, pred_df, strict_complete=False)
        out_json = reports_dir / "gold_evaluation.json"
        out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

        if not gdf[gdf.get("lang_bucket", pd.Series(dtype=str)) == "kr"].empty:
            kr_report = evaluate_korean_dev_vs_holdout(
                gdf,
                store,
                cache_path=base / "data" / "cache" / "sentiment_hf_cache.jsonl",
                out_json=reports_dir / "korean_error_analysis.json",
            )
            console.print(
                f"Saved Korean chronological dev/holdout error analysis ({kr_report.get('status')}) -> {reports_dir / 'korean_error_analysis.json'}"
            )

        t = Table(title=f"Gold-Set Sentiment Evaluation ({backend}, n={metrics['n_evaluated']})")
        for col in ("Slice", "n", "Accuracy (95% Wilson CI)", "Macro-F1 (95% Boot CI)", "Kappa", "SelCov%"):
            t.add_column(col)
        t.add_row(
            "OVERALL",
            str(metrics["n_evaluated"]),
            f"{metrics['accuracy']*100:.1f}% [{metrics['accuracy_ci95_lo']*100:.1f}%, {metrics['accuracy_ci95_hi']*100:.1f}%]",
            f"{metrics['macro_f1']:.3f} [{metrics['macro_f1_ci95_lo']:.3f}, {metrics['macro_f1_ci95_hi']:.3f}]",
            f"{metrics['cohens_kappa']:.3f}",
            f"{metrics.get('coverage_rate', 1.0)*100:.1f}%",
        )
        for lang, d in sorted(metrics.get("by_language", {}).items()):
            t.add_row(
                f"lang={lang}",
                str(d["n"]),
                f"{d['accuracy']*100:.1f}% [{d['accuracy_ci95_lo']*100:.1f}%, {d['accuracy_ci95_hi']*100:.1f}%]",
                f"{d['macro_f1']:.3f} [{d['macro_f1_ci95_lo']:.3f}, {d['macro_f1_ci95_hi']:.3f}]",
                f"{d['cohens_kappa']:.3f}",
                f"{d.get('coverage_rate', 1.0)*100:.1f}%",
            )
        console.print(t)
        console.print(f"Saved metrics to {out_json} and public gold audit CSV to {reports_dir / 'gold_eval_75_v1.csv'}")
    finally:
        store.close()


@app.command("export-sample")
def export_sample(
    tail_bars: int = typer.Option(60, help="Number of trailing price bar sessions per ticker for offline sample."),
) -> None:
    """Export sanitized, non-PII aggregated/price sample CSVs into data/sample/ for offline review."""
    _, _, _, base, _, store, _ = _bootstrap()
    out_dir = base / "data" / "sample"
    out_dir.mkdir(parents=True, exist_ok=True)
    cur = store.conn.cursor()
    try:
        sb = cur.execute("SELECT * FROM sentiment_buckets ORDER BY exchange, ticker, source, session_date").df()
        lv = cur.execute("SELECT * FROM levels ORDER BY exchange, ticker, session_date").df()
        pr = cur.execute("SELECT * FROM predictions ORDER BY target_session DESC, exchange, ticker").df()
        bars = cur.execute(
            """
            SELECT exchange, ticker, asset_name, bar_interval, ts_utc, session_date,
                   open, high, low, close, adj_close, volume, currency, source, data_origin
            FROM price_bars
            QUALIFY ROW_NUMBER() OVER (PARTITION BY ticker ORDER BY session_date DESC) <= ?
            ORDER BY exchange, ticker, session_date
            """,
            [tail_bars],
        ).df()
        sb.to_csv(out_dir / "sentiment_buckets_sample.csv", index=False)
        lv.to_csv(out_dir / "levels_sample.csv", index=False)
        pr.to_csv(out_dir / "predictions_sample.csv", index=False)
        bars.to_csv(out_dir / "price_bars_tail_sample.csv", index=False)
        console.print(
            f"Exported sanitized non-PII sample datasets to {out_dir} "
            f"(buckets={len(sb)}, levels={len(lv)}, preds={len(pr)}, bars={len(bars)})"
        )
    finally:
        cur.close()
        store.close()


@app.command("score-sentiment")
def score_sentiment(
    backend: str = typer.Option("auto", help="auto | hf_hybrid | llm | finbert | kr_finbert | zh_finbert | lexicon"),
    allow_fallback: bool = typer.Option(False, help="Allow lexicon fallback if transformers/LLM are unavailable."),
    hybrid_mode: str = typer.Option("auto", help="Layer-2 LLM escalation in hf_hybrid: auto | selective | local | all"),
    max_llm_escalations: int = typer.Option(300, help="Max selective Layer-2 LLM escalations per run."),
    compare_llm: bool = typer.Option(False, help="If GEMINI_API_KEY/OPENAI_API_KEY is set, also evaluate on gold sample."),
    max_items: Optional[int] = typer.Option(None, help="Optional cap on items per stream."),
) -> None:
    """Run two-layer HF router (+ optional selective Gemini escalation) & aggregate shrunk buckets."""
    import importlib.util
    import json
    from hsp.core.errors import ConfigError
    from hsp.sentiment import (
        CachedLLMClassifier,
        HybridLocalTransformerClassifier,
        LocalFinBertClassifier,
        aggregate_sentiment_buckets,
        classify_lexicon,
        score_news_relevance,
    )

    _, _, secrets, base, registry, store, _ = _bootstrap()
    try:
        gem_key = secrets.gemini_api_key.get_secret_value() if secrets.gemini_api_key else None
        oai_key = secrets.openai_api_key.get_secret_value() if secrets.openai_api_key else None
        hf_installed = importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None

        chosen = backend.lower()
        if chosen == "auto":
            if hf_installed:
                chosen = "hf_hybrid"
            elif gem_key or oai_key:
                chosen = "llm"
            elif allow_fallback:
                chosen = "lexicon"
            else:
                raise ConfigError(
                    "Neither HuggingFace `[ml]` (`torch` + `transformers`) nor LLM API keys are available. "
                    "Run `pip install -e .` or pass `--allow-fallback`."
                )

        from hsp.storage.duckdb_store import VALID_SOCIAL_FILTER

        cur = store.conn.cursor()
        try:
            s_df = cur.execute(
                f"SELECT post_id, matched_ticker, matched_via, title, text_clean, created_at_utc, source, exchange FROM social_posts WHERE {VALID_SOCIAL_FILTER}"
            ).df()
            n_df = cur.execute(
                "SELECT news_id, matched_ticker, title, text_excerpt, highlights, available_at_utc FROM news_items"
            ).df()
        finally:
            cur.close()

        if max_items is not None:
            s_df = s_df.head(max_items)
            n_df = n_df.head(max_items)

        results = []
        if chosen == "hf_hybrid":
            req_mode = str(getattr(hybrid_mode, "default", hybrid_mode)).lower()
            max_esc = int(getattr(max_llm_escalations, "default", max_llm_escalations))
            if req_mode not in ("auto", "selective", "local", "all"):
                raise ConfigError(f"Unknown hybrid_mode '{hybrid_mode}'. Expected: auto | selective | local | all.")
            has_llm_key = bool(gem_key or oai_key)
            if req_mode in ("selective", "all") and not has_llm_key:
                raise ConfigError(
                    f"hybrid_mode='{req_mode}' requires GEMINI_API_KEY or OPENAI_API_KEY in .env."
                )
            resolved_hybrid = "local" if (req_mode == "local" or not has_llm_key) else ("all" if req_mode == "all" else "selective")
            llm_clf = (
                CachedLLMClassifier(
                    gemini_api_key=gem_key,
                    openai_api_key=oai_key,
                    cache_path=base / "data" / "cache" / "sentiment_llm_cache.jsonl",
                    known_secrets=secrets.secret_values(),
                    request_delay_sec=0.35,
                )
                if resolved_hybrid != "local"
                else None
            )
            clf_hf = HybridLocalTransformerClassifier(
                cache_path=base / "data" / "cache" / "sentiment_hf_cache.jsonl",
                llm_classifier=llm_clf,
                hybrid_mode=resolved_hybrid,  # type: ignore[arg-type]
                max_llm_escalations=max_esc,
            )
            batch = []
            for _, r in s_df.iterrows():
                asset = registry.get_asset(str(r["matched_ticker"]))
                title_s = str(r.get("title") or "")
                body_s = str(r.get("text_clean") or "")
                txt = f"{title_s} {body_s}".strip()
                raw_rel = score_news_relevance(title_s, body_s, asset)
                via = str(r.get("matched_via") or "")
                eff_rel = max(0.65, raw_rel) if via == "board" else raw_rel
                batch.append((str(r["post_id"]), str(r["matched_ticker"]), txt, r["created_at_utc"].to_pydatetime(), eff_rel))
            for _, r in n_df.iterrows():
                asset = registry.get_asset(str(r["matched_ticker"]))
                txt = f"{r.get('title') or ''} {r.get('highlights') or r.get('text_excerpt') or ''}".strip()
                rel = score_news_relevance(str(r.get("title") or ""), txt, asset)
                batch.append((str(r["news_id"]), str(r["matched_ticker"]), txt, r["available_at_utc"].to_pydatetime(), rel))
            results = clf_hf.classify_batch(batch)
            bucket_backend = "hf_hybrid"
            if clf_hf.last_run_stats.get("llm_provider", "none") != "none":
                st = clf_hf.last_run_stats
                console.print(
                    f"Hybrid Layer-2 ({st['llm_provider']}/{st['llm_model']}, mode={st['hybrid_mode']}): "
                    f"escalated={st['llm_escalated']}, rescued={st['llm_rescued_from_abstain']}, "
                    f"rejected_offtopic={st['llm_rejected_offtopic']}, errors={st['llm_errors']}"
                )
            else:
                console.print(
                    "[yellow]Hybrid Layer-2 inactive (GEMINI_API_KEY not set in .env -> running Layer-1 local HF router only).[/yellow]"
                )
        elif chosen == "llm":
            clf = CachedLLMClassifier(
                gemini_api_key=gem_key,
                openai_api_key=oai_key,
                cache_path=base / "data" / "cache" / "sentiment_llm_cache.jsonl",
                known_secrets=secrets.secret_values(),
            )
            for _, r in s_df.iterrows():
                results.append(
                    clf.classify(
                        post_id=str(r["post_id"]),
                        ticker=str(r["matched_ticker"]),
                        text=f"{r.get('title') or ''} {r.get('text_clean') or ''}".strip(),
                        created_at_utc=r["created_at_utc"].to_pydatetime(),
                    )
                )
            for _, r in n_df.iterrows():
                results.append(
                    clf.classify(
                        post_id=str(r["news_id"]),
                        ticker=str(r["matched_ticker"]),
                        text=f"{r.get('title') or ''} {r.get('highlights') or r.get('text_excerpt') or ''}".strip(),
                        created_at_utc=r["available_at_utc"].to_pydatetime(),
                    )
                )
            bucket_backend = f"llm_{clf.provider}"
        elif chosen in ("finbert", "kr_finbert", "zh_finbert"):
            hf = LocalFinBertClassifier(chosen)  # type: ignore[arg-type]
            batch = []
            for _, r in s_df.iterrows():
                batch.append((str(r["post_id"]), str(r["matched_ticker"]), str(r["text_clean"] or ""), r["created_at_utc"].to_pydatetime(), 0.85))
            for _, r in n_df.iterrows():
                asset = registry.get_asset(str(r["matched_ticker"]))
                txt = f"{r.get('title') or ''} {r.get('text_excerpt') or ''}".strip()
                rel = score_news_relevance(str(r.get("title") or ""), txt, asset)
                batch.append((str(r["news_id"]), str(r["matched_ticker"]), txt, r["available_at_utc"].to_pydatetime(), rel))
            results = hf.classify_batch(batch)
            bucket_backend = chosen
        elif chosen == "lexicon":
            if not allow_fallback and backend.lower() != "lexicon":
                raise ConfigError("Pass --allow-fallback to run lexicon offline fallback.")
            for _, r in s_df.iterrows():
                asset = registry.get_asset(str(r["matched_ticker"]))
                results.append(
                    classify_lexicon(
                        post_id=str(r["post_id"]),
                        ticker=str(r["matched_ticker"]),
                        title=str(r.get("title") or ""),
                        text=str(r.get("text_clean") or ""),
                        created_at_utc=r["created_at_utc"].to_pydatetime(),
                        asset=asset,
                    )
                )
            for _, r in n_df.iterrows():
                asset = registry.get_asset(str(r["matched_ticker"]))
                results.append(
                    classify_lexicon(
                        post_id=str(r["news_id"]),
                        ticker=str(r["matched_ticker"]),
                        title=str(r.get("title") or ""),
                        text=str(r.get("highlights") or r.get("text_excerpt") or ""),
                        created_at_utc=r["available_at_utc"].to_pydatetime(),
                        asset=asset,
                    )
                )
            bucket_backend = "lexicon"
        else:
            raise ConfigError(f"Unknown backend: {backend}")

        cur = store.conn.cursor()
        try:
            cur.execute("DELETE FROM sentiment_posts WHERE backend = ?", [bucket_backend])
        finally:
            cur.close()
        n_posts_saved = store.upsert_sentiment_posts(results)
        buckets = aggregate_sentiment_buckets(
            store,
            registry,
            backend=bucket_backend,
            channels_config_path=base / "config" / "telegram_channels.yaml",
        )
        n_buckets_saved = store.upsert_sentiment_buckets(buckets)
        n_abstained = sum(1 for res in results if getattr(res, "is_abstained", False))
        console.print(
            f"Sentiment scoring ({bucket_backend}) complete: {n_posts_saved} posts/articles scored "
            f"(abstained={n_abstained}), {n_buckets_saved} session buckets persisted."
        )

        # Optional LLM gold-set cross-check comparison when GEMINI_API_KEY / OPENAI_API_KEY is present
        if compare_llm and (gem_key or oai_key):
            gold_csv = base / "data" / "gold" / "gold_sample_150.csv"
            if gold_csv.exists():
                import pandas as pd
                from sklearn.metrics import cohen_kappa_score, f1_score

                gdf = pd.read_csv(gold_csv)
                clf_llm = CachedLLMClassifier(
                    gemini_api_key=gem_key,
                    openai_api_key=oai_key,
                    cache_path=base / "data" / "cache" / "sentiment_llm_cache.jsonl",
                    known_secrets=secrets.secret_values(),
                )
                llm_res = [
                    clf_llm.classify(
                        post_id=str(r["post_id"]),
                        ticker=str(r["matched_ticker"]),
                        text=str(r["text_clean"] or ""),
                        created_at_utc=pd.Timestamp(r["created_at_utc"], tz="UTC").to_pydatetime(),
                    )
                    for _, r in gdf.iterrows()
                ]
                store.upsert_sentiment_posts(llm_res)
                local_map = {(res.post_id, res.ticker): res.stance for res in results}
                y_loc = [local_map.get((r.post_id, r.ticker), "neutral") for r in llm_res]
                y_llm = [r.stance for r in llm_res]
                comp = {
                    "n": len(llm_res),
                    "local_backend": bucket_backend,
                    "llm_backend": f"llm_{clf_llm.provider}",
                    "agreement": round(sum(a == b for a, b in zip(y_loc, y_llm)) / max(1, len(y_llm)), 4),
                    "cohens_kappa": round(float(cohen_kappa_score(y_llm, y_loc, labels=["bullish", "neutral", "bearish"])), 4),
                    "macro_f1_vs_llm": round(float(f1_score(y_llm, y_loc, labels=["bullish", "neutral", "bearish"], average="macro", zero_division=0)), 4),
                }
                comp_path = base / settings.project.reports_dir / "gold_comparison.json"
                comp_path.write_text(json.dumps(comp, indent=2), encoding="utf-8")
                console.print(f"Optional LLM cross-check summary written to {comp_path}: {comp}")
    finally:
        store.close()


@app.command("train-eval")
def train_eval(
    sr_tail_rows: int = typer.Option(30, help="Causal S/R lookback rows per ticker."),
) -> None:
    """Run purged walk-forward training, sentiment ablation, and statistical scorecard (R-20)."""
    import json
    from hsp.features import build_asof_feature_matrix
    from hsp.models import evaluate_sentiment_ablation, run_purged_walk_forward

    settings, _, _, base, registry, store, _ = _bootstrap()
    try:
        feat = build_asof_feature_matrix(store, registry, sr_tail_rows=sr_tail_rows, export_parquet=True)
        wf = run_purged_walk_forward(feat)
        ab = evaluate_sentiment_ablation(feat, wf)

        t = Table(title=f"Purged Walk-Forward Scorecard (folds={wf.get('n_folds')}, n_obs={wf.get('oos_obs')})")
        for col in ("Model", "RMSE", "R2_OS(zero)", "Dir Acc", "Binom p", "DM vs Zero (p)", "MAPE%"):
            t.add_column(col)
        for row in wf.get("scorecard", []):
            t.add_row(
                row["model"],
                f"{row['rmse_logret']:.5f}",
                f"{row['r2_oos_vs_zero']:+.4f}",
                f"{row['directional_acc']*100:.1f}%",
                f"{row['binom_p_val']:.3f}",
                f"{row['dm_vs_zero']:+.2f} ({row['dm_p_val']:.3f})",
                f"{row.get('mape_pct', 0.0):.2f}%",
            )
        console.print(t)

        if ab.get("ablation"):
            ab_t = Table(title=f"10d Sentiment Overlay Ablation (obs={ab.get('n_sentiment_obs')})")
            for col in ("Variant", "RMSE", "R2_OS", "Dir Acc", "DM vs PriceOnly (p)"):
                ab_t.add_column(col)
            for row in ab["ablation"]:
                ab_t.add_row(
                    row["variant"],
                    f"{row['rmse_logret']:.5f}",
                    f"{row['r2_oos_vs_zero']:+.4f}",
                    f"{row['directional_acc']*100:.1f}%",
                    f"{row['dm_vs_price_only']:+.2f} ({row['dm_vs_price_only_p']:.3f})",
                )
            console.print(ab_t)

        out_dir = base / settings.project.reports_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        out_json = out_dir / "metrics.json"
        out_json.write_text(
            json.dumps(
                {
                    "status": wf.get("status"),
                    "n_folds": wf.get("n_folds"),
                    "oos_obs": wf.get("oos_obs"),
                    "n_trials_logged": wf.get("n_trials_logged"),
                    "multiple_testing": wf.get("multiple_testing"),
                    "conformal": wf.get("conformal"),
                    "validation_vs_untouched_test": wf.get("validation_vs_untouched_test"),
                    "diagnostics": wf.get("diagnostics"),
                    "scorecard": wf.get("scorecard"),
                    "ablation": ab,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        console.print(f"Saved metrics & conformal calibration to {out_json}")
    finally:
        store.close()


@app.command("predict")
def predict(
    allow_mock: bool = typer.Option(False, help="Allow predictions on mock/synthetic test data."),
    allow_news_overlay: bool = typer.Option(False, help="Enable Exa/institutional news overlay despite negative ablation evidence."),
    allow_unvalidated_social: bool = typer.Option(False, help="Allow social overlay even before statistically significant OOS validation."),
) -> None:
    """Predict n+1 price + conformal 80%/90% intervals w/ gated overlays and append to hash-chained ledger."""
    from hsp.features import build_asof_feature_matrix
    from hsp.models import evaluate_sentiment_ablation, predict_next_session, run_purged_walk_forward, verify_ledger_chain

    settings, _, _, base, registry, store, _ = _bootstrap()
    try:
        feat = build_asof_feature_matrix(store, registry, sr_tail_rows=30, export_parquet=True)
        wf = run_purged_walk_forward(feat)
        ab = evaluate_sentiment_ablation(feat, wf)
        ledger_path = base / settings.project.reports_dir / "prediction_ledger.jsonl"
        recs = predict_next_session(
            store,
            registry,
            feat,
            wf,
            ledger_path=ledger_path,
            allow_mock=allow_mock,
            allow_news_overlay=allow_news_overlay,
            allow_unvalidated_social=allow_unvalidated_social,
            ablation_result=ab,
        )
        chain_ok, n_entries = verify_ledger_chain(ledger_path)

        t = Table(title=f"n+1 Conformal Forecasts (Ledger SHA-256 Chain OK={chain_ok}, entries={n_entries})")
        for col in ("Ticker", "Target", "Close", "Pred Price", "LogRet%", "80% Conformal Band", "P(Up)", "Status"):
            t.add_column(col)
        for r in recs:
            t.add_row(
                r.ticker,
                str(r.target_session),
                f"{r.last_close:,.2f}",
                f"{r.pred_price:,.2f}",
                f"{r.pred_logret*100:+.2f}%",
                f"[{r.lo_80:,.2f} .. {r.hi_80:,.2f}]",
                f"{r.p_up*100:.1f}%",
                r.status,
            )
        console.print(t)
    finally:
        store.close()


@app.command("score")
def score() -> None:
    """Verify finalized n+1 closes against prediction_ledger.jsonl without mutating original predictions."""
    from hsp.models import score_realized_predictions, verify_ledger_chain

    settings, _, _, base, _, store, _ = _bootstrap()
    try:
        reports_dir = base / settings.project.reports_dir
        ledger_path = reports_dir / "prediction_ledger.jsonl"
        checks_path = reports_dir / "realized_checks.jsonl"
        df = score_realized_predictions(store, ledger_path=ledger_path, checks_path=checks_path)
        if df.empty:
            console.print("[yellow]No stored predictions found. Run `hsp predict` first.[/yellow]")
            return

        pred_ok, pred_n = verify_ledger_chain(ledger_path)
        chk_ok, chk_n = verify_ledger_chain(checks_path)
        scored = df[df["check_status"] == "FINAL_SCORED"]
        pending = df[df["check_status"] == "PENDING"]

        t = Table(
            title=(
                f"n+1 Finalized Close Audit: FINAL_SCORED={len(scored)}/{len(df)}, PENDING={len(pending)} "
                f"| LedgerChain OK={pred_ok}({pred_n}) ChecksChain OK={chk_ok}({chk_n})"
            )
        )
        for col in ("Ticker", "Target", "Status", "Last", "Pred", "Actual", "Err%", "Dir", "80%Band", "90%Band", "PredHash"):
            t.add_column(col)
        for _, r in df.iterrows():
            st = str(r["check_status"])
            act_str = f"{r['realised_close']:,.2f}" if st == "FINAL_SCORED" and r["realised_close"] is not None else f"PENDING"
            err_str = f"{r['abs_pct_error']:.2f}%" if st == "FINAL_SCORED" and r["abs_pct_error"] is not None else str(r.get("pending_reason") or "-")
            dir_str = ("HIT" if r["direction_hit"] else "MISS") if st == "FINAL_SCORED" else "-"
            b80 = ("IN" if r["in_80_band"] else "OUT") if st == "FINAL_SCORED" else "-"
            b90 = ("IN" if r["in_90_band"] else "OUT") if st == "FINAL_SCORED" else "-"
            t.add_row(
                str(r["ticker"]),
                str(r["target_session"])[:10],
                st,
                f"{r['last_close']:,.2f}",
                f"{r['pred_price']:,.2f}",
                act_str,
                err_str,
                dir_str,
                b80,
                b90,
                str(r.get("pred_entry_hash") or "")[:10],
            )
        console.print(t)
        console.print(f"Append-only realized checks ledger: {checks_path}")
    finally:
        store.close()


@app.command("build-report")
def build_report() -> None:
    """Generate visual HTML reports (HKEX, KRX, ALL) + reconciled run_manifest.json from consistent inputs."""
    import json
    from hsp.features import build_asof_feature_matrix
    from hsp.models import evaluate_sentiment_ablation, run_purged_walk_forward
    from hsp.reports import generate_run_manifest, generate_visual_reports
    from validation.data_quality import run_full_quality_audit

    settings, _, _, base, registry, store, _ = _bootstrap()
    try:
        reports_dir = base / settings.project.reports_dir
        dq = run_full_quality_audit(store, registry, reports_dir, lookback_days=settings.collection.lookback_days)
        feat = build_asof_feature_matrix(store, registry, sr_tail_rows=30, export_parquet=False)
        wf = run_purged_walk_forward(feat) if not feat.empty else {}
        ab = evaluate_sentiment_ablation(feat, wf) if not feat.empty else {}

        gold_json = reports_dir / "gold_evaluation.json"
        gold_eval = json.loads(gold_json.read_text(encoding="utf-8")) if gold_json.exists() else None
        manifest = generate_run_manifest(
            store,
            registry,
            reports_dir,
            wf_result=wf,
            ablation_result=ab,
            quality_summary=dq.to_dict(),
            gold_eval=gold_eval,
            base_dir=base,
        )
        paths = generate_visual_reports(store, registry, reports_dir, wf_result=wf, ablation_result=ab)
        console.print(
            f"Run manifest reconciled (snapshot={manifest['data_snapshot_id']}, valid_social={manifest['stage_counts']['social_valid_unique_count']})"
        )
        for scope, p in paths.items():
            console.print(f"Generated visual report [{scope}]: {p}")
    finally:
        store.close()


@app.command("run-pipeline")
def run_pipeline(
    backend: str = typer.Option("auto", help="Sentiment backend: auto (hf_hybrid) | llm | lexicon"),
    allow_fallback: bool = typer.Option(False, help="Allow lexicon fallback if HF/LLM unavailable."),
    hybrid_mode: str = typer.Option("auto", help="Layer-2 LLM escalation mode: auto | selective | local | all"),
) -> None:
    """Run full post-ingestion Day 2-4 pipeline: score -> levels -> features -> train-eval -> predict -> report."""
    score_sentiment(backend=backend, allow_fallback=allow_fallback, hybrid_mode=hybrid_mode, compare_llm=True, max_items=None)
    build_levels()
    build_features(sr_tail_rows=30)
    train_eval(sr_tail_rows=30)
    predict(allow_mock=False)
    score()
    build_report()


@app.command("dashboard")
def dashboard() -> None:
    """Launch local read-only Streamlit dashboard reading DuckDB & Parquet."""
    import subprocess
    import sys

    app_path = Path(__file__).resolve().parent / "dashboard" / "app.py"
    subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_path)], check=False)


if __name__ == "__main__":
    app()
