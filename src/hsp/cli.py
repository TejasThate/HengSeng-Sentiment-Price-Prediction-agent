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
            "LLM Key (Gemini/OpenAI)",
            "[green]SET[/green]" if llm_ok else "[yellow]NEEDED ON DAY 3[/yellow]",
            "Used for multilingual slang sentiment classifier",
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


if __name__ == "__main__":
    app()
