"""Shared ingestion helpers: cost ledger, run IDs, and retry policies (N-03)."""

from __future__ import annotations

import hashlib
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime

from hsp.core.config import CostGuardsConfig
from hsp.core.errors import CostGuardError
from hsp.core.time_utils import now_utc


def new_run_id(prefix: str) -> str:
    ts = now_utc().strftime("%Y%m%dT%H%M%SZ")
    short = uuid.uuid4().hex[:8]
    return f"{prefix}_{ts}_{short}"


def hash_payload(payload: dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


@dataclass
class CostLedger:
    """Enforces per-stream and total run cost/request ceilings."""

    guards: CostGuardsConfig
    apify_spent_usd: float = 0.0
    stream_spent_usd: dict[str, float] = field(default_factory=dict)
    exa_requests: int = 0
    tavily_requests: int = 0

    def check_apify_budget(self, stream: str, projected_usd: float = 0.0) -> None:
        if self.apify_spent_usd + projected_usd > self.guards.apify_total_max_usd:
            raise CostGuardError(
                f"Apify total cost guard exceeded: {self.apify_spent_usd:.2f} + "
                f"{projected_usd:.2f} > {self.guards.apify_total_max_usd:.2f} USD"
            )
        stream_cap = {
            "market": self.guards.market_total_max_usd,
            "lihkg": self.guards.lihkg_total_max_usd,
            "naver": self.guards.naver_total_max_usd,
            "telegram": self.guards.telegram_total_max_usd,
        }.get(stream)
        if stream_cap is not None:
            current = self.stream_spent_usd.get(stream, 0.0)
            if current + projected_usd > stream_cap:
                raise CostGuardError(
                    f"Apify stream '{stream}' guard exceeded: {current:.2f} + "
                    f"{projected_usd:.2f} > {stream_cap:.2f} USD"
                )

    def record_apify_spend(self, stream: str, cost_usd: float) -> None:
        self.apify_spent_usd += cost_usd
        self.stream_spent_usd[stream] = self.stream_spent_usd.get(stream, 0.0) + cost_usd
        self.check_apify_budget(stream, 0.0)

    def consume_exa_request(self) -> None:
        if self.exa_requests + 1 > self.guards.exa_max_requests_per_run:
            raise CostGuardError(
                f"Exa request budget exceeded ({self.guards.exa_max_requests_per_run} max)."
            )
        self.exa_requests += 1

    def consume_tavily_request(self) -> None:
        if self.tavily_requests + 1 > self.guards.tavily_max_requests_per_run:
            raise CostGuardError(
                f"Tavily request budget exceeded ({self.guards.tavily_max_requests_per_run} max)."
            )
        self.tavily_requests += 1
