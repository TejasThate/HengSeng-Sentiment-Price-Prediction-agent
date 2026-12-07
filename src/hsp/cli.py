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
            c["handle"]
            for c in (ch_cfg.get("channels") or {}).get("HKEX", [])
            if c.get("vetted") is True and "placeholder" not in c["handle"]
        ]
        kr_vetted = [
            c["handle"]
            for c in (ch_cfg.get("channels") or {}).get("KRX", [])
            if c.get("vetted") is True and "placeholder" not in c["handle"]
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
        llm_ok = (secrets.gemini_api_key is not None) or (secrets.openai_api_key is not None)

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
    years: int = typer.Option(3, help="Years of daily historical OHLCV bars to fetch via Apify."),
    exchange: Optional[str] = typer.Option(None, help="Filter by exchange: HKEX or KRX."),
    dry_run: bool = typer.Option(False, help="Record dry-run manifests without calling Apify."),
) -> None:
    """Fetch and validate OHLCV price bars exclusively via Apify actors."""
    settings, sources, secrets, _, registry, store, ledger = _bootstrap()
    try:
        token = secrets.apify_token.get_secret_value() if secrets.apify_token else None
        runner = ApifyRunner(token, settings, store, ledger, secrets.secret_values())
        market = ApifyMarketCollector(runner, sources)

        table = Table(title=f"Apify Market Ingestion ({years}y daily, dry_run={dry_run})")
        table.add_column("Ticker")
        table.add_column("Primary Bars")
        table.add_column("Secondary Bars")
        table.add_column("Validation")

        for asset in registry.all_assets(exchange):
            if asset.exchange == "KRX":
                primary = market.fetch_krx_ohlcv(asset, years=years, dry_run=dry_run)
                secondary = market.fetch_historical_bars(asset, years=years, dry_run=dry_run)
                store.upsert_price_bars(primary)
                store.upsert_price_bars(secondary)
                if dry_run:
                    status = "[yellow]DRY_RUN[/yellow]"
                else:
                    rec = reconcile_price_streams(primary, secondary)
                    status = (
                        f"[green]MATCH {rec['match_rate']*100:.1f}%[/green]"
                        if rec["passed"]
                        else f"[yellow]CHECK {rec['match_rate']*100:.1f}%[/yellow]"
                    )
                table.add_row(asset.ticker, str(len(primary)), str(len(secondary)), status)
            else:
                primary = market.fetch_historical_bars(asset, years=years, dry_run=dry_run)
                store.upsert_price_bars(primary)
                if dry_run:
                    status = "[yellow]DRY_RUN[/yellow]"
                else:
                    san = check_market_sanity(primary, asset.calendar_code)
                    status = (
                        f"[green]OK[/green] (gaps={san['missing_sessions']})"
                        if san["passed"]
                        else f"[yellow]WARN[/yellow] (gaps={san['missing_sessions']})"
                    )
                table.add_row(asset.ticker, str(len(primary)), "-", status)

        console.print(table)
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
    years: int = typer.Option(3, help="Years of daily OHLCV market history."),
) -> None:
    """Run full Day 1 Apify (social + price) and Exa (news) ingestion."""
    ingest_market(years=years, exchange=None, dry_run=dry_run)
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
