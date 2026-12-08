"""Causal technical indicators and leakage-safe as-of feature matrix builder (Sections 7.4, 7.6)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from hsp.core.errors import LeakageError
from hsp.levels.sr_levels import compute_atr, compute_level_set
from hsp.storage.duckdb_store import DuckDBStore
from hsp.universe.registry import UniverseRegistry


def _compute_rsi(closes: pd.Series, period: int = 14) -> pd.Series:
    delta = closes.astype(float).diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.where(avg_loss > 0.0, 100.0).where(avg_gain.notna(), np.nan)


def compute_ticker_technicals(bars: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal price & volume features for one ticker sorted by session_date."""
    if bars.empty:
        return pd.DataFrame()

    df = bars.sort_values("session_date").drop_duplicates(subset=["session_date"], keep="last").reset_index(drop=True)
    close = df["close"].astype(float)
    vol = df["volume"].astype(float)
    log_close = np.log(close)

    out = pd.DataFrame(
        {
            "exchange": df["exchange"].astype(str),
            "ticker": df["ticker"].astype(str),
            "session_date": pd.to_datetime(df["session_date"]).dt.date,
            "asof_utc": pd.to_datetime(df["ts_utc"], utc=True),
            "close": close,
            "logret_1d": log_close.diff(1),
            "logret_2d": log_close.diff(2),
            "logret_5d": log_close.diff(5),
            "logret_20d": log_close.diff(20),
        }
    )

    ret1 = out["logret_1d"]
    out["realized_vol_5d"] = ret1.rolling(5, min_periods=5).std(ddof=1)
    out["realized_vol_20d"] = ret1.rolling(20, min_periods=10).std(ddof=1)
    out["vol_ratio_5_20"] = out["realized_vol_5d"] / out["realized_vol_20d"].replace(0.0, np.nan)
    out["rsi_14"] = _compute_rsi(close, period=14)

    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    signal = macd.ewm(span=9, adjust=False).mean()
    out["macd"] = macd / close
    out["macd_signal"] = signal / close
    out["macd_hist"] = (macd - signal) / close

    atr14 = compute_atr(df, period=14)
    out["atr_14"] = atr14
    out["atr_pct"] = atr14 / close

    log_vol = np.log1p(vol.clip(lower=0.0))
    vol_mean = log_vol.rolling(20, min_periods=10).mean()
    vol_std = log_vol.rolling(20, min_periods=10).std(ddof=1).replace(0.0, np.nan)
    out["volume_z_20"] = (log_vol - vol_mean) / vol_std

    sma20 = close.rolling(20, min_periods=5).mean()
    sma50 = close.rolling(50, min_periods=10).mean()
    out["close_to_sma20"] = (close / sma20) - 1.0
    out["close_to_sma50"] = (close / sma50) - 1.0

    sess_ts = pd.to_datetime(out["session_date"])
    out["day_of_week"] = sess_ts.dt.day_of_week.astype(int)
    # Next-session target (NaN on latest session; NEVER used inside feature matrix X)
    out["target_next_logret"] = log_close.shift(-1) - log_close
    out["target_next_close"] = close.shift(-1)
    return out


def _attach_causal_sr_distances(tech_df: pd.DataFrame, bars_df: pd.DataFrame, max_tail_rows: int = 30) -> pd.DataFrame:
    """Attach causal S/R zone distances and trend regime over recent tail rows cleanly."""
    if tech_df.empty:
        return tech_df
    out = tech_df.copy()
    out["support_distance_pct"] = np.nan
    out["resistance_distance_pct"] = np.nan
    out["trend_regime_num"] = np.nan

    for ticker, grp in bars_df.groupby("ticker"):
        ordered = grp.sort_values("session_date").drop_duplicates(subset=["session_date"], keep="last").reset_index(drop=True)
        ex = str(ordered["exchange"].iloc[-1])
        start_idx = max(14, len(ordered) - max_tail_rows)
        for idx in range(start_idx, len(ordered)):
            sub_bars = ordered.iloc[: idx + 1]
            lvl = compute_level_set(sub_bars, ticker=str(ticker), exchange=ex)  # type: ignore[arg-type]
            mask = (out["ticker"] == ticker) & (out["session_date"] == lvl.session_date)
            if lvl.support_distance_pct is not None:
                out.loc[mask, "support_distance_pct"] = lvl.support_distance_pct
            if lvl.resistance_distance_pct is not None:
                out.loc[mask, "resistance_distance_pct"] = lvl.resistance_distance_pct
            regime_val = {"UPTREND": 1.0, "RANGE": 0.0, "DOWNTREND": -1.0}[lvl.trend_regime]
            out.loc[mask, "trend_regime_num"] = regime_val
    return out


def build_asof_feature_matrix(
    store: DuckDBStore,
    registry: UniverseRegistry,
    cutoff_utc: datetime | None = None,
    sr_tail_rows: int = 30,
    export_parquet: bool = True,
) -> pd.DataFrame:
    """Build leakage-safe wide feature matrix across all 10 tickers & stored sentiment buckets.

    Guarantees truncation invariance: any price bar or sentiment bucket with `asof_utc > cutoff_utc`
    is dropped BEFORE indicator/lag computation. Missing sentiment stays NaN + explicit *_missing flags.
    """
    if cutoff_utc is not None and cutoff_utc.tzinfo is None:
        raise LeakageError("cutoff_utc must be timezone-aware UTC.")

    cur = store.conn.cursor()
    try:
        bars_df = cur.execute(
            """
            SELECT exchange, ticker, asset_name, bar_interval, ts_utc, session_date,
                   open, high, low, close, adj_close, volume, source, data_origin
            FROM price_bars
            WHERE bar_interval = '1d'
            ORDER BY ticker, session_date
            """
        ).df()
        buckets_df = cur.execute("SELECT * FROM sentiment_buckets").df()
    finally:
        cur.close()

    if bars_df.empty:
        return pd.DataFrame()

    bars_df["ts_utc"] = pd.to_datetime(bars_df["ts_utc"], utc=True)
    if cutoff_utc is not None:
        bars_df = bars_df[bars_df["ts_utc"] <= cutoff_utc].copy()
    if bars_df.empty:
        return pd.DataFrame()

    # Keep primary bar per (ticker, session_date)
    bars_df["prio"] = bars_df["source"].apply(lambda s: 0 if s == "apify_historical_prices" else 1)
    bars_df = (
        bars_df.sort_values(["ticker", "session_date", "prio"])
        .drop_duplicates(subset=["ticker", "session_date"], keep="first")
        .drop(columns=["prio"])
        .reset_index(drop=True)
    )

    frames = []
    valid_tickers = {a.ticker for a in registry.all_assets()}
    for ticker, grp in bars_df.groupby("ticker"):
        if str(ticker) not in valid_tickers:
            continue
        frames.append(compute_ticker_technicals(grp))

    feat = pd.concat(frames, ignore_index=True)
    # Cross-sectional equal-weight exchange 1d return strictly at matching session_date
    ex_ret = feat.groupby(["exchange", "session_date"])["logret_1d"].transform("mean")
    feat["exchange_eq_ret_1d"] = ex_ret
    feat["excess_ret_1d"] = feat["logret_1d"] - feat["exchange_eq_ret_1d"]

    # Attach causal Support/Resistance distances on recent tail
    feat = _attach_causal_sr_distances(feat, bars_df, max_tail_rows=sr_tail_rows)

    # Strictly causal attachment of sentiment buckets (never imputing 0.0 for missing days)
    feat["retail_s_shrunk"] = np.nan
    feat["retail_s_weighted"] = np.nan
    feat["retail_n_eff"] = np.nan
    feat["retail_n_posts"] = 0
    feat["retail_bullishness"] = np.nan
    feat["retail_disagreement"] = np.nan
    feat["retail_mention_z"] = np.nan
    feat["retail_sentiment_missing"] = True

    feat["inst_tg_s_shrunk"] = np.nan
    feat["inst_tg_n_posts"] = 0
    feat["inst_tg_missing"] = True

    feat["news_s_shrunk"] = np.nan
    feat["news_n_posts"] = 0
    feat["news_sentiment_missing"] = True

    if not buckets_df.empty:
        buckets_df["asof_utc"] = pd.to_datetime(buckets_df["asof_utc"], utc=True)
        buckets_df["session_date"] = pd.to_datetime(buckets_df["session_date"]).dt.date
        if cutoff_utc is not None:
            buckets_df = buckets_df[buckets_df["asof_utc"] <= cutoff_utc].copy()

        # Verify no bucket violates bar asof_utc
        bar_asof_map = feat.set_index(["ticker", "session_date"])["asof_utc"].to_dict()
        for _, brow in buckets_df.iterrows():
            key = (str(brow["ticker"]), brow["session_date"])
            if key not in bar_asof_map:
                continue
            if brow["asof_utc"] > bar_asof_map[key]:
                raise LeakageError(
                    f"Sentiment bucket leakage for {key}: bucket asof {brow['asof_utc']} > bar close {bar_asof_map[key]}"
                )
            mask = (feat["ticker"] == str(brow["ticker"])) & (feat["session_date"] == brow["session_date"])
            src = str(brow["source"])
            if src == "ALL_RETAIL":
                feat.loc[mask, "retail_s_shrunk"] = float(brow["s_shrunk"]) if pd.notna(brow["s_shrunk"]) else np.nan
                feat.loc[mask, "retail_s_weighted"] = float(brow["s_weighted"]) if pd.notna(brow["s_weighted"]) else np.nan
                feat.loc[mask, "retail_n_eff"] = float(brow["n_eff"]) if pd.notna(brow["n_eff"]) else np.nan
                feat.loc[mask, "retail_n_posts"] = int(brow["n_posts"] or 0)
                feat.loc[mask, "retail_bullishness"] = float(brow["bullishness"]) if pd.notna(brow["bullishness"]) else np.nan
                feat.loc[mask, "retail_disagreement"] = float(brow["disagreement"]) if pd.notna(brow["disagreement"]) else np.nan
                feat.loc[mask, "retail_mention_z"] = float(brow["mention_z"]) if pd.notna(brow["mention_z"]) else np.nan
                feat.loc[mask, "retail_sentiment_missing"] = int(brow["n_posts"] or 0) == 0
            elif src == "telegram_research_news":
                feat.loc[mask, "inst_tg_s_shrunk"] = float(brow["s_shrunk"]) if pd.notna(brow["s_shrunk"]) else np.nan
                feat.loc[mask, "inst_tg_n_posts"] = int(brow["n_posts"] or 0)
                feat.loc[mask, "inst_tg_missing"] = int(brow["n_posts"] or 0) == 0
            elif src == "exa_news":
                feat.loc[mask, "news_s_shrunk"] = float(brow["s_shrunk"]) if pd.notna(brow["s_shrunk"]) else np.nan
                feat.loc[mask, "news_n_posts"] = int(brow["n_posts"] or 0)
                feat.loc[mask, "news_sentiment_missing"] = int(brow["n_posts"] or 0) == 0

    feat = feat.sort_values(["ticker", "session_date"]).reset_index(drop=True)
    if export_parquet and not feat.empty:
        for ex, grp in feat.groupby("exchange"):
            out_dir = store.processed_dir / "features" / f"exchange={ex}"
            out_dir.mkdir(parents=True, exist_ok=True)
            out_file = str(out_dir / "data.parquet").replace("\\", "/").replace("'", "''")
            cur = store.conn.cursor()
            try:
                cur.register("_tmp_feat", grp)
                cur.execute(f"COPY (SELECT * FROM _tmp_feat) TO '{out_file}' (FORMAT PARQUET)")
                cur.unregister("_tmp_feat")
            finally:
                cur.close()
    return feat
