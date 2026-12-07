"""Apify-based social media collectors for LIHKG, Naver, and Telegram (R-03, R-05, R-08, R-10)."""

from __future__ import annotations

from decimal import Decimal
import re
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import yaml
from apify_client import ApifyClient
from tenacity import retry, stop_after_attempt, wait_exponential

from hsp.core.config import SettingsConfig, SourcesConfig
from hsp.core.errors import CostGuardError, IngestionError
from hsp.core.logging import get_logger, redact
from hsp.core.time_utils import align_to_session_bucket, lookback_window_utc, now_utc, to_local, to_utc
from hsp.ingest.base import CostLedger, hash_payload, new_run_id
from hsp.storage.duckdb_store import DuckDBStore, write_raw_jsonl
from hsp.storage.models import DataOrigin, SocialPost, SourceRun, hash_author, make_post_id
from hsp.universe.registry import AssetSpec, UniverseRegistry

log = get_logger("hsp.ingest.social")


def _clean_text(text: str | None) -> str:
    if not text:
        return ""
    return re.sub(r"\s+", " ", text).strip()


def _parse_int_or_none(val: Any) -> int | None:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    if isinstance(val, str):
        s = val.strip().upper().replace(",", "")
        mult = 1
        if s.endswith("K"):
            mult = 1_000
            s = s[:-1]
        elif s.endswith("M"):
            mult = 1_000_000
            s = s[:-1]
        try:
            return int(float(s) * mult)
        except ValueError:
            return None
    return None


class ApifyRunner:
    """Thin audited wrapper around ApifyClient with cost guards and raw JSONL archiving."""

    def __init__(
        self,
        token: str | None,
        settings: SettingsConfig,
        store: DuckDBStore,
        ledger: CostLedger,
        known_secrets: list[str] | None = None,
    ) -> None:
        self.token = token
        self.settings = settings
        self.store = store
        self.ledger = ledger
        self.known_secrets = known_secrets or []
        self._client = ApifyClient(token=token) if token else None

    def resolve_actor_id(self, slug_or_id: str) -> str:
        if self._client is None:
            return slug_or_id
        try:
            info = self._client.actor(slug_or_id).get()
            if info is not None:
                aid = info.get("id") if isinstance(info, dict) else getattr(info, "id", None)
                if aid:
                    return str(aid)
        except Exception:
            pass
        return slug_or_id

    @retry(stop=stop_after_attempt(2), wait=wait_exponential(min=2, max=10), reraise=True)
    def run_actor(
        self,
        *,
        stream: str,
        actor_slug: str,
        actor_id: str | None,
        run_input: dict[str, Any],
        dry_run: bool = False,
        projected_usd: float = 0.5,
    ) -> tuple[str, list[dict[str, Any]], SourceRun]:
        self.ledger.check_apify_budget(stream, projected_usd=projected_usd)
        run_id = new_run_id(f"apify_{stream}")
        in_hash = hash_payload(run_input)
        started_at = now_utc()

        if dry_run:
            raw_path, raw_sha = write_raw_jsonl(
                self.settings.project.raw_dir, f"apify_{stream}", run_id, [{"dry_run": True, "input": run_input}]
            )
            sr = SourceRun(
                run_id=run_id,
                provider=f"apify_{stream}",
                actor_slug=actor_slug,
                actor_id=actor_id or actor_slug,
                build="dry-run",
                input_hash=in_hash,
                dataset_id=None,
                started_at=started_at,
                finished_at=now_utc(),
                n_items=0,
                cost_usd=0.0,
                status="DRY_RUN",
                raw_path=str(raw_path),
                raw_sha256=raw_sha,
                data_origin=DataOrigin.REAL,
            )
            self.store.record_source_run(sr)
            return run_id, [], sr

        if self._client is None:
            raise IngestionError("APIFY_TOKEN is missing in .env; cannot run live Apify collector.")

        target = actor_id or actor_slug
        resolved_id = actor_id or self.resolve_actor_id(actor_slug)
        try:
            actor_run = self._client.actor(target).call(
                run_input=run_input,
                max_total_charge_usd=Decimal(str(round(projected_usd, 4))),
            )
        except Exception as exc:
            msg = redact(str(exc), self.known_secrets)
            raise IngestionError(f"Apify actor '{actor_slug}' failed: {msg}") from exc

        if not actor_run:
            raise IngestionError(f"Apify actor '{actor_slug}' returned empty run handle.")

        if isinstance(actor_run, dict):
            dataset_id = actor_run.get("defaultDatasetId")
            build_num = str(actor_run.get("buildNumber") or actor_run.get("buildId") or "")
            cost_usd = float(actor_run.get("usageTotalUsd") or actor_run.get("usageUsd") or 0.0)
        else:
            dataset_id = getattr(actor_run, "default_dataset_id", None)
            build_num = str(getattr(actor_run, "build_number", None) or getattr(actor_run, "build_id", None) or "")
            cost_usd = float(getattr(actor_run, "usage_total_usd", None) or getattr(actor_run, "usage_usd", None) or 0.0)

        items: list[dict[str, Any]] = []
        if dataset_id:
            items = list(self._client.dataset(str(dataset_id)).iterate_items())

        self.ledger.record_apify_spend(stream, cost_usd)
        raw_path, raw_sha = write_raw_jsonl(self.settings.project.raw_dir, f"apify_{stream}", run_id, items)

        status: Literal["OK", "FAILED", "DRY_RUN", "TRUNCATED", "EMPTY"] = "OK" if items else "EMPTY"
        sr = SourceRun(
            run_id=run_id,
            provider=f"apify_{stream}",
            actor_slug=actor_slug,
            actor_id=resolved_id,
            build=build_num,
            input_hash=in_hash,
            dataset_id=str(dataset_id) if dataset_id else None,
            started_at=started_at,
            finished_at=now_utc(),
            n_items=len(items),
            cost_usd=cost_usd,
            status=status,
            raw_path=str(raw_path),
            raw_sha256=raw_sha,
            data_origin=DataOrigin.REAL,
        )
        self.store.record_source_run(sr)
        return run_id, items, sr


def normalize_lihkg_rows(
    rows: list[dict[str, Any]],
    asset: AssetSpec,
    run_id: str,
    matched_via: Literal["ticker_code", "cashtag", "alias", "keyword", "board"],
    salt: str,
    data_origin: DataOrigin = DataOrigin.REAL,
) -> list[SocialPost]:
    """Map raw LIHKG actor items into canonical SocialPost objects."""
    snap = now_utc()
    posts: list[SocialPost] = []
    for row in rows:
        if row.get("dry_run"):
            continue
        native_id = str(row.get("reply_id") or row.get("thread_id") or "")
        if not native_id:
            continue
        # Prefer own_text to avoid quote-reply echo poisoning sentiment
        raw_text = str(row.get("own_text") or row.get("content") or row.get("title") or "").strip()
        if not raw_text:
            continue
        ts_raw = row.get("created_at") or row.get("last_reply_at")
        if not ts_raw:
            continue
        created_utc = to_utc(str(ts_raw), assume_tz="Asia/Hong_Kong")
        sess_date, _ = align_to_session_bucket(created_utc, asset.calendar_code)

        posts.append(
            SocialPost(
                post_id=make_post_id("lihkg", native_id),
                source="lihkg",
                exchange="HKEX",
                run_id=run_id,
                native_id=native_id,
                url=row.get("thread_url"),
                matched_ticker=asset.ticker,
                matched_via=matched_via,
                title=row.get("title"),
                text_raw=raw_text,
                text_clean=_clean_text(raw_text),
                lang="zh-HK",
                created_at_utc=created_utc,
                created_at_local=to_local(created_utc, asset.timezone),
                available_at_utc=created_utc,
                first_seen_at_utc=snap,
                session_date=sess_date,
                likes=_parse_int_or_none(row.get("like_count")),
                dislikes=_parse_int_or_none(row.get("dislike_count")),
                reposts=None,
                views=None,
                replies=_parse_int_or_none(row.get("reply_count")),
                likes_missing=row.get("like_count") is None,
                reposts_missing=True,
                views_missing=True,
                views_is_rounded=False,
                engagement_snapshot_utc=snap,
                author_hash=hash_author(row.get("author"), salt),
                author_followers=None,
                followers_missing=True,
                holder_verified=None,
                is_reply=bool(row.get("reply_id")),
                parent_id=str(row.get("thread_id")) if row.get("reply_id") else None,
                is_forward=False,
                data_origin=data_origin,
            )
        )
    return posts


def normalize_naver_rows(
    rows: list[dict[str, Any]],
    asset: AssetSpec,
    run_id: str,
    salt: str,
    filter_price_alerts: bool = True,
    data_origin: DataOrigin = DataOrigin.REAL,
) -> list[SocialPost]:
    """Map raw Naver stock discussion board items into canonical SocialPost objects."""
    snap = now_utc()
    posts: list[SocialPost] = []
    for row in rows:
        if row.get("dry_run"):
            continue
        if filter_price_alerts and row.get("postType") == "itemNewsPrice":
            continue
        native_id = str(row.get("postId") or "")
        if not native_id:
            continue
        title = str(row.get("title") or "").strip()
        body = str(row.get("text") or "").strip()
        raw_text = f"{title}\n{body}".strip() if title and body else (body or title)
        if not raw_text:
            continue
        ts_raw = row.get("writtenAt")
        if not ts_raw:
            continue
        created_utc = to_utc(str(ts_raw), assume_tz="Asia/Seoul")
        sess_date, _ = align_to_session_bucket(created_utc, asset.calendar_code)

        views = _parse_int_or_none(row.get("views"))
        likes = _parse_int_or_none(row.get("likes"))
        dislikes = _parse_int_or_none(row.get("dislikes"))
        author_id = str(row.get("authorProfileId") or row.get("author") or "")

        posts.append(
            SocialPost(
                post_id=make_post_id("naver", native_id),
                source="naver",
                exchange="KRX",
                run_id=run_id,
                native_id=native_id,
                url=row.get("url"),
                matched_ticker=asset.ticker,
                matched_via="board",
                title=title or None,
                text_raw=raw_text,
                text_clean=_clean_text(raw_text),
                lang="ko",
                created_at_utc=created_utc,
                created_at_local=to_local(created_utc, asset.timezone),
                available_at_utc=created_utc,
                first_seen_at_utc=snap,
                session_date=sess_date,
                likes=likes,
                dislikes=dislikes,
                reposts=None,
                views=views,
                replies=None,
                likes_missing=likes is None,
                reposts_missing=True,
                views_missing=views is None,
                views_is_rounded=False,
                engagement_snapshot_utc=snap,
                author_hash=hash_author(author_id, salt),
                author_followers=None,
                followers_missing=True,
                holder_verified=row.get("isHolderVerified"),
                is_reply=False,
                parent_id=None,
                is_forward=False,
                data_origin=data_origin,
            )
        )
    return posts


def normalize_telegram_rows(
    rows: list[dict[str, Any]],
    exchange: Literal["HKEX", "KRX"],
    registry: UniverseRegistry,
    run_id: str,
    salt: str,
    data_origin: DataOrigin = DataOrigin.REAL,
) -> list[SocialPost]:
    """Map public Telegram channel messages and match tickers locally via alias table."""
    snap = now_utc()
    posts: list[SocialPost] = []
    cal_code = registry.exchanges[exchange].calendar_code
    tz_name = registry.exchanges[exchange].timezone

    # Map channel subscriber counts emitted on type=='channel' metadata rows
    subs_by_channel: dict[str, int] = {}
    for row in rows:
        if row.get("type") == "channel" or row.get("rowType") == "channel":
            ch_key = str(row.get("channel") or row.get("username") or "").lower()
            s_val = _parse_int_or_none(row.get("subscribers") or row.get("subscriberCount"))
            if ch_key and s_val is not None:
                subs_by_channel[ch_key] = s_val

    for row in rows:
        if row.get("dry_run") or row.get("type") in ("channel", "error") or row.get("rowType") == "channel":
            continue
        raw_text = str(row.get("text") or row.get("message") or "").strip()
        if not raw_text:
            continue
        match = registry.resolve_alias(raw_text, exchange)
        if match is None:
            continue
        ticker, matched_via = match

        channel = str(row.get("channel") or row.get("channelUsername") or row.get("channelName") or "unknown")
        msg_id = str(
            row.get("postId") or row.get("id") or row.get("messageId") or hash_payload({"c": channel, "t": raw_text[:80]})
        )
        native_id = f"{channel}:{msg_id}"
        ts_raw = row.get("date") or row.get("timestamp") or row.get("createdAt")
        if not ts_raw:
            continue
        created_utc = to_utc(str(ts_raw), assume_tz="UTC")
        sess_date, _ = align_to_session_bucket(created_utc, cal_code)

        raw_views_str = str(row.get("viewsText") or row.get("views") or "")
        views = _parse_int_or_none(row.get("views") or row.get("viewsText"))
        views_rounded = (
            ("K" in raw_views_str.upper() or "M" in raw_views_str.upper())
            if raw_views_str
            else (views is not None)
        )

        react_val = row.get("reactionsTotal")
        if react_val is None and isinstance(row.get("reactions"), list):
            react_val = sum(int(r.get("count", 0)) for r in row["reactions"] if isinstance(r, dict))
        if react_val is None:
            react_val = row.get("reactionsCount") or row.get("likes")
        likes = _parse_int_or_none(react_val)

        subs = _parse_int_or_none(row.get("subscribers") or row.get("channelSubscribers"))
        if subs is None:
            subs = subs_by_channel.get(channel.lower())

        posts.append(
            SocialPost(
                post_id=make_post_id("telegram", native_id),
                source="telegram",
                exchange=exchange,
                run_id=run_id,
                native_id=native_id,
                url=row.get("url") or row.get("link"),
                matched_ticker=ticker,
                matched_via=matched_via,
                title=None,
                text_raw=raw_text,
                text_clean=_clean_text(raw_text),
                lang="zh-HK" if exchange == "HKEX" else "ko",
                created_at_utc=created_utc,
                created_at_local=to_local(created_utc, tz_name),
                available_at_utc=created_utc,
                first_seen_at_utc=snap,
                session_date=sess_date,
                likes=likes,
                dislikes=None,
                reposts=None,
                views=views,
                replies=_parse_int_or_none(row.get("commentCount") or row.get("replies")),
                likes_missing=likes is None,
                reposts_missing=True,
                views_missing=views is None,
                views_is_rounded=views_rounded,
                engagement_snapshot_utc=snap,
                author_hash=hash_author(channel, salt),
                author_followers=subs,
                followers_missing=subs is None,
                holder_verified=None,
                is_reply=bool(row.get("replyToMessageId") or row.get("replyTo")),
                parent_id=str(row.get("replyToMessageId") or row.get("replyTo"))
                if (row.get("replyToMessageId") or row.get("replyTo"))
                else None,
                is_forward=bool(row.get("forwardedFrom") or row.get("isForwarded") or row.get("isForward")),
                data_origin=data_origin,
            )
        )
    return posts


class SocialIngestionCoordinator:
    """Orchestrates LIHKG, Naver, and Telegram Apify ingestion."""

    def __init__(
        self,
        runner: ApifyRunner,
        settings: SettingsConfig,
        sources: SourcesConfig,
        registry: UniverseRegistry,
        root_dir: Path,
        salt: str,
    ) -> None:
        self.runner = runner
        self.settings = settings
        self.sources = sources
        self.registry = registry
        self.root_dir = root_dir
        self.salt = salt

    def collect_lihkg(self, dry_run: bool = False) -> list[SocialPost]:
        spec = next(s for s in self.sources.social_sources["HKEX"] if s.id == "lihkg")
        all_posts: list[SocialPost] = []
        for asset in self.registry.all_assets("HKEX"):
            keywords = list(dict.fromkeys(asset.aliases.ticker_code[:2] + asset.aliases.name[:2]))
            search_input = {
                "mode": "search",
                "keywords": keywords,
                "order": "desc_reply_time",
                "dateFrom": f"{self.settings.collection.lookback_days}d",
                "maxItems": self.settings.lihkg.max_items_search,
                "maxReplies": self.settings.lihkg.max_replies_per_thread,
                "aiLabels": False,
            }
            run_id, items, _ = self.runner.run_actor(
                stream="lihkg",
                actor_slug=spec.actor_slug,
                actor_id=spec.actor_id,
                run_input=search_input,
                dry_run=dry_run,
                projected_usd=min(1.0, self.settings.cost_guards.lihkg_per_ticker_max_usd),
            )
            posts = normalize_lihkg_rows(items, asset, run_id, "keyword", self.salt)
            all_posts.extend(posts)
        return all_posts

    def collect_naver(self, dry_run: bool = False) -> list[SocialPost]:
        spec = next(s for s in self.sources.social_sources["KRX"] if s.id == "naver")
        start_utc, _ = lookback_window_utc(self.settings.collection.lookback_days)
        kst_date_from = to_local(start_utc, "Asia/Seoul").date().isoformat()
        all_posts: list[SocialPost] = []

        for asset in self.registry.all_assets("KRX"):
            run_input = {
                "stocks": [asset.code],
                "dateFrom": kst_date_from,
                "maxResults": self.settings.naver.max_results_per_ticker,
            }
            run_id, items, sr = self.runner.run_actor(
                stream="naver",
                actor_slug=spec.actor_slug,
                actor_id=spec.actor_id,
                run_input=run_input,
                dry_run=dry_run,
                projected_usd=0.5,
            )
            if not dry_run and len(items) >= self.settings.naver.max_results_per_ticker:
                log.warning("naver_possible_truncation", ticker=asset.ticker, count=len(items))
                sr.status = "TRUNCATED"
                self.runner.store.record_source_run(sr)

            posts = normalize_naver_rows(
                items,
                asset,
                run_id,
                self.salt,
                filter_price_alerts=self.settings.naver.filter_auto_price_alerts,
            )
            all_posts.extend(posts)
        return all_posts

    def collect_telegram(self, exchange: Literal["HKEX", "KRX"], dry_run: bool = False) -> list[SocialPost]:
        ch_file = self.root_dir / "config" / "telegram_channels.yaml"
        with ch_file.open("r", encoding="utf-8") as f:
            ch_cfg = yaml.safe_load(f) or {}

        entries = (ch_cfg.get("channels") or {}).get(exchange, [])
        vetted = [
            str(e.get("username") or e.get("handle"))
            for e in entries
            if e.get("vetted") is True
            and e.get("status", "vetted") != "incompatible"
            and "placeholder" not in str(e.get("username") or e.get("handle") or "")
        ]
        if not vetted:
            log.warning(
                "telegram_no_vetted_channels",
                exchange=exchange,
                hint="Add vetted public channel handles in config/telegram_channels.yaml (vetted: true).",
            )
            return []

        spec = next(s for s in self.sources.social_sources[exchange] if s.id == "telegram")
        run_input = {
            "channels": vetted,
            "lastNDays": self.settings.collection.lookback_days,
            "maxPostsPerChannel": self.settings.telegram.max_messages_per_channel,
            "includeChannelInfo": True,
        }
        run_id, items, _ = self.runner.run_actor(
            stream="telegram",
            actor_slug=spec.actor_slug,
            actor_id=spec.actor_id,
            run_input=run_input,
            dry_run=dry_run,
            projected_usd=0.32,
        )
        return normalize_telegram_rows(items, exchange, self.registry, run_id, self.salt)
