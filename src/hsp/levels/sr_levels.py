"""Strictly causal Support/Resistance zones, ATR volatility, and PositionSignal (R-15, R-16)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class SupportResistanceZone(BaseModel):
    """Clustered confirmed-pivot support or resistance price zone."""

    kind: Literal["support", "resistance"]
    zone_low: float
    zone_high: float
    center: float
    touches: int
    last_touch_date: date
    strength: float


class LevelSet(BaseModel):
    """Per-ticker causal Support/Resistance and trend snapshot at close[t]."""

    ticker: str
    exchange: Literal["HKEX", "KRX"]
    session_date: date
    asof_utc: datetime
    last_close: float
    atr_14: float
    trend_regime: Literal["UPTREND", "DOWNTREND", "RANGE"]
    nearest_support: float | None = None
    nearest_resistance: float | None = None
    support_distance_pct: float | None = None
    resistance_distance_pct: float | None = None
    zones: list[SupportResistanceZone] = Field(default_factory=list)


class PositionSignal(BaseModel):
    """Causal model directional stance relative to S/R and trend (A-09, R-15)."""

    ticker: str
    exchange: Literal["HKEX", "KRX"]
    session_date: date
    asof_utc: datetime
    stance: Literal["LONG_BIAS", "SHORT_BIAS", "FLAT"]
    trend_regime: Literal["UPTREND", "DOWNTREND", "RANGE"]
    rationale: str


def compute_atr(bars: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute Wilder/SMA Average True Range strictly causally."""
    high = bars["high"].astype(float)
    low = bars["low"].astype(float)
    prev_close = bars["close"].astype(float).shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=period, min_periods=max(1, min(period, len(bars)))).mean()


def confirmed_pivots(
    bars: pd.DataFrame,
    left: int = 3,
    right: int = 3,
) -> tuple[list[tuple[int, float, date]], list[tuple[int, float, date]]]:
    """Identify local swing highs and lows requiring `right` confirming bars AFTER pivot i.

    Because index `i` is only confirmed at `t >= i + right`, calling this on bars[:t+1]
    guarantees zero future lookahead leakage.
    """
    n = len(bars)
    highs: list[tuple[int, float, date]] = []
    lows: list[tuple[int, float, date]] = []
    if n < left + right + 1:
        return highs, lows

    h_vals = bars["high"].astype(float).to_numpy()
    l_vals = bars["low"].astype(float).to_numpy()
    dates = pd.to_datetime(bars["session_date"]).dt.date.tolist()

    for i in range(left, n - right):
        win_h = h_vals[i - left : i + right + 1]
        win_l = l_vals[i - left : i + right + 1]
        if h_vals[i] >= float(np.max(win_h)) and np.sum(win_h == h_vals[i]) == 1:
            highs.append((i, float(h_vals[i]), dates[i]))
        if l_vals[i] <= float(np.min(win_l)) and np.sum(win_l == l_vals[i]) == 1:
            lows.append((i, float(l_vals[i]), dates[i]))

    return highs, lows


def _cluster_pivots(
    pivots: list[tuple[int, float, date]],
    kind: Literal["support", "resistance"],
    cluster_tol: float,
    total_bars: int,
) -> list[SupportResistanceZone]:
    if not pivots:
        return []
    ordered = sorted(pivots, key=lambda x: x[1])
    groups: list[list[tuple[int, float, date]]] = [[ordered[0]]]
    for p in ordered[1:]:
        curr_center = float(np.mean([x[1] for x in groups[-1]]))
        if abs(p[1] - curr_center) <= cluster_tol:
            groups[-1].append(p)
        else:
            groups.append([p])

    zones: list[SupportResistanceZone] = []
    for g in groups:
        prices = [x[1] for x in g]
        center = float(np.mean(prices))
        half_w = max(cluster_tol * 0.35, (max(prices) - min(prices)) * 0.5)
        max_idx = max(x[0] for x in g)
        recency_wt = 0.5 + 0.5 * (max_idx / max(1, total_bars - 1))
        strength = round(len(g) * recency_wt, 3)
        zones.append(
            SupportResistanceZone(
                kind=kind,
                zone_low=round(center - half_w, 4),
                zone_high=round(center + half_w, 4),
                center=round(center, 4),
                touches=len(g),
                last_touch_date=max(x[2] for x in g),
                strength=strength,
            )
        )
    return zones


def compute_level_set(
    bars: pd.DataFrame,
    ticker: str,
    exchange: Literal["HKEX", "KRX"],
    lookback_bars: int = 180,
    left: int = 3,
    right: int = 3,
) -> LevelSet:
    """Compute Support/Resistance zones and trend regime strictly from historical bars up to tail."""
    if bars.empty:
        raise ValueError(f"Cannot compute LevelSet on empty bars for {ticker}")

    ordered = bars.sort_values("session_date").tail(lookback_bars).reset_index(drop=True)
    atr_series = compute_atr(ordered, period=14)
    last_row = ordered.iloc[-1]
    last_close = float(last_row["close"])
    atr_14 = float(atr_series.iloc[-1]) if pd.notna(atr_series.iloc[-1]) else max(last_close * 0.02, 1e-6)
    atr_14 = max(atr_14, last_close * 1e-4)

    # Trend regime from SMA-20 vs SMA-50
    closes = ordered["close"].astype(float)
    sma20 = float(closes.rolling(20, min_periods=1).mean().iloc[-1])
    sma50 = float(closes.rolling(50, min_periods=1).mean().iloc[-1])
    if last_close > sma20 > sma50 * 1.002:
        trend: Literal["UPTREND", "DOWNTREND", "RANGE"] = "UPTREND"
    elif last_close < sma20 < sma50 * 0.998:
        trend = "DOWNTREND"
    else:
        trend = "RANGE"

    pivot_highs, pivot_lows = confirmed_pivots(ordered, left=left, right=right)
    cluster_tol = max(0.75 * atr_14, last_close * 0.005)

    # Support comes primarily from confirmed pivot lows below close (or breached resistance below);
    # resistance comes primarily from confirmed pivot highs above close.
    sup_candidates = [p for p in pivot_lows if p[1] <= last_close * 1.005]
    res_candidates = [p for p in pivot_highs if p[1] >= last_close * 0.995]

    sup_zones = _cluster_pivots(sup_candidates, "support", cluster_tol, len(ordered))
    res_zones = _cluster_pivots(res_candidates, "resistance", cluster_tol, len(ordered))

    sup_below = [z for z in sup_zones if z.center <= last_close]
    res_above = [z for z in res_zones if z.center >= last_close]
    nearest_sup = max((z.center for z in sup_below), default=None)
    nearest_res = min((z.center for z in res_above), default=None)

    sup_dist = round((last_close - nearest_sup) / last_close * 100.0, 3) if nearest_sup is not None else None
    res_dist = round((nearest_res - last_close) / last_close * 100.0, 3) if nearest_res is not None else None

    zones_sorted = sorted(sup_zones + res_zones, key=lambda z: z.strength, reverse=True)[:10]
    ts_val = pd.Timestamp(last_row["ts_utc"]).to_pydatetime()
    sess_val = pd.Timestamp(last_row["session_date"]).date()

    return LevelSet(
        ticker=ticker,
        exchange=exchange,
        session_date=sess_val,
        asof_utc=ts_val,
        last_close=round(last_close, 4),
        atr_14=round(atr_14, 4),
        trend_regime=trend,
        nearest_support=nearest_sup,
        nearest_resistance=nearest_res,
        support_distance_pct=sup_dist,
        resistance_distance_pct=res_dist,
        zones=zones_sorted,
    )


def compute_position_signal(
    levels: LevelSet,
    sentiment_score: float | None = None,
    sentiment_missing: bool = True,
) -> PositionSignal:
    """Derive causal directional stance (LONG_BIAS / SHORT_BIAS / FLAT) without inventing sentiment."""
    sup_d = levels.support_distance_pct
    res_d = levels.resistance_distance_pct
    near_sup = sup_d is not None and sup_d <= 2.5
    near_res = res_d is not None and res_d <= 2.5

    sent = None if (sentiment_missing or sentiment_score is None) else float(sentiment_score)

    if levels.trend_regime == "UPTREND" and not near_res and (sent is None or sent >= -0.15):
        stance: Literal["LONG_BIAS", "SHORT_BIAS", "FLAT"] = "LONG_BIAS"
        reason = "UPTREND with headroom below resistance" + (f" and non-bearish sentiment ({sent:+.2f})" if sent is not None else " (sentiment omitted/missing)")
    elif levels.trend_regime == "DOWNTREND" and not near_sup and (sent is None or sent <= 0.15):
        stance = "SHORT_BIAS"
        reason = "DOWNTREND without immediate support" + (f" and non-bullish sentiment ({sent:+.2f})" if sent is not None else " (sentiment omitted/missing)")
    elif near_sup and (sent is not None and sent >= 0.25):
        stance = "LONG_BIAS"
        reason = f"Near support ({sup_d:.2f}%) with positive sentiment ({sent:+.2f})"
    elif near_res and (sent is not None and sent <= -0.25):
        stance = "SHORT_BIAS"
        reason = f"Near resistance ({res_d:.2f}%) with negative sentiment ({sent:+.2f})"
    else:
        stance = "FLAT"
        reason = f"Trend={levels.trend_regime}; waiting for clearer risk/reward vs S/R"

    return PositionSignal(
        ticker=levels.ticker,
        exchange=levels.exchange,
        session_date=levels.session_date,
        asof_utc=levels.asof_utc,
        stance=stance,
        trend_regime=levels.trend_regime,
        rationale=reason,
    )
