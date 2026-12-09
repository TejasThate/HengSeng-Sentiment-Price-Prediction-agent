"""Two-stage forecasting pipeline: 5y Price Core + 10d Bayesian Sentiment Overlay + Conformal Ledger."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, field_validator
from scipy import stats
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from hsp.core.errors import ConfigError
from hsp.core.time_utils import get_calendar, get_session_close_utc, now_utc
from hsp.eval.metrics import conformal_coverage_check, diebold_mariano_hln, evaluate_forecast_series
from hsp.storage.duckdb_store import DuckDBStore
from hsp.storage.models import DataOrigin, _require_tz_aware
from hsp.universe.registry import UniverseRegistry

CORE_FEATURE_COLS = [
    "is_hkex",
    "logret_1d",
    "logret_2d",
    "logret_5d",
    "logret_20d",
    "logret_60d",
    "realized_vol_5d",
    "realized_vol_20d",
    "vol_ratio_5_20",
    "rsi_14",
    "macd",
    "macd_signal",
    "macd_hist",
    "atr_pct",
    "volume_z_20",
    "close_to_sma20",
    "close_to_sma50",
    "clv",
    "intraday_ret",
    "overnight_gap",
    "upper_wick",
    "lower_wick",
    "bb_z20",
    "range_pos_60",
    "dist_hi20",
    "dist_lo20",
    "signed_vz",
    "r1_vol_adj",
    "r5_vol_adj",
    "mr_gap_5_20",
    "exchange_eq_ret_1d",
    "excess_ret_1d",
    "exchange_eq_ret_5d",
    "excess_ret_5d",
    "day_of_week",
]

SOCIAL_OVERLAY_COLS = [
    "retail_s_shrunk",
    "retail_ewma_3d",
    "retail_s_mom_1d",
    "retail_bullishness",
    "retail_disagreement",
    "retail_mention_z",
    "retail_mention_growth",
    "retail_pos_net",
    "retail_news_div",
]

NEWS_OVERLAY_COLS = [
    "inst_tg_s_shrunk",
    "news_s_shrunk",
]


class PredictionRecord(BaseModel):
    """Canonical n+1 prediction row matching DuckDB `predictions` schema (Section 8.2)."""

    pred_id: str
    exchange: Literal["HKEX", "KRX"]
    ticker: str
    asof_utc: datetime
    target_session: date
    last_close: float
    pred_logret: float
    pred_price: float
    lo_80: float
    hi_80: float
    lo_90: float
    hi_90: float
    p_up: float
    model_id: str
    feature_hash: str
    status: Literal["OK", "INSUFFICIENT_DATA"]
    realised_close: float | None = None
    realised_logret: float | None = None
    scored_at_utc: datetime | None = None
    data_origin: DataOrigin = DataOrigin.REAL

    @field_validator("asof_utc", "scored_at_utc")
    @classmethod
    def check_utc(cls, v: datetime | None, info) -> datetime | None:
        return _require_tz_aware(v, info.field_name)


class RealizedCheckRecord(BaseModel):
    """Append-only live n+1 forecast check referencing prediction_ledger entry_hash (never mutates forecast)."""

    check_id: str
    pred_id: str
    pred_entry_hash: str
    exchange: Literal["HKEX", "KRX"]
    ticker: str
    target_session: date
    last_close: float
    pred_price: float
    pred_logret: float
    lo_80: float
    hi_80: float
    lo_90: float
    hi_90: float
    realised_close: float | None = None
    realised_logret: float | None = None
    price_error: float | None = None
    abs_pct_error: float | None = None
    logret_error: float | None = None
    direction_hit: bool | None = None
    in_80_band: bool | None = None
    in_90_band: bool | None = None
    check_status: Literal["FINAL_SCORED", "PENDING"]
    pending_reason: str | None = None
    bar_fetched_at_utc: datetime | None = None
    checked_at_utc: datetime

    @field_validator("bar_fetched_at_utc", "checked_at_utc")
    @classmethod
    def check_utc_ts(cls, v: datetime | None, info) -> datetime | None:
        return _require_tz_aware(v, info.field_name)


def purged_walk_forward_splits(
    session_dates: pd.Series,
    *,
    min_train_dates: int = 252,
    test_window_dates: int = 21,
    embargo_dates: int = 1,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Chronological expanding purged walk-forward splitter across unique trading dates (López de Prado)."""
    unique_dates = sorted(pd.to_datetime(session_dates).dt.date.unique().tolist())
    if len(unique_dates) <= min_train_dates + embargo_dates:
        return []

    date_arr = pd.to_datetime(session_dates).dt.date.to_numpy()
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    train_end_idx = min_train_dates
    while train_end_idx + embargo_dates < len(unique_dates):
        train_cutoff_date = unique_dates[train_end_idx - 1]
        test_start_idx = train_end_idx + embargo_dates
        test_end_idx = min(len(unique_dates), test_start_idx + test_window_dates)
        test_dates = set(unique_dates[test_start_idx:test_end_idx])

        tr_mask = date_arr <= train_cutoff_date
        te_mask = np.isin(date_arr, list(test_dates))
        if np.any(tr_mask) and np.any(te_mask):
            splits.append((np.where(tr_mask)[0], np.where(te_mask)[0]))
        train_end_idx = test_end_idx

    return splits


class _WinsorizedEstimator:
    """In-fold target-winsorizing wrapper limiting tail earnings-shock distortion cleanly."""

    def __init__(self, base: Pipeline, clip_q: float = 0.02) -> None:
        self.base = base
        self.clip_q = clip_q

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_WinsorizedEstimator":
        y_arr = np.asarray(y, dtype=float)
        if len(y_arr) >= 20 and self.clip_q > 0:
            lo, hi = np.quantile(y_arr, [self.clip_q, 1.0 - self.clip_q])
            y_arr = np.clip(y_arr, lo, hi)
        self.base.fit(X, y_arr)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.base.predict(X)


class _CoreEnsembleV2:
    """Out-of-sample validated blend of regularized tree and linear models (0.45 RF + 0.30 ET + 0.25 Ridge)."""

    def __init__(self) -> None:
        ests = _build_core_estimators()
        self.rf = ests["PriceCore_RandomForest"]
        self.et = ests["PriceCore_ExtraTrees"]
        self.rg = ests["PriceCore_Ridge"]

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "_CoreEnsembleV2":
        self.rf.fit(X, y)
        self.et.fit(X, y)
        self.rg.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return 0.45 * self.rf.predict(X) + 0.30 * self.et.predict(X) + 0.25 * self.rg.predict(X)


def _build_core_estimators() -> dict[str, Any]:
    return {
        "PriceCore_Ridge": _WinsorizedEstimator(
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("est", Ridge(alpha=10000.0)),
                ]
            ),
            clip_q=0.02,
        ),
        "PriceCore_ElasticNet": _WinsorizedEstimator(
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler()),
                    ("est", ElasticNet(alpha=0.002, l1_ratio=0.15, max_iter=3000, random_state=42)),
                ]
            ),
            clip_q=0.02,
        ),
        "PriceCore_RandomForest": _WinsorizedEstimator(
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "est",
                        RandomForestRegressor(
                            n_estimators=60, max_depth=3, min_samples_leaf=60, random_state=42, n_jobs=1
                        ),
                    ),
                ]
            ),
            clip_q=0.02,
        ),
        "PriceCore_ExtraTrees": _WinsorizedEstimator(
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "est",
                        ExtraTreesRegressor(
                            n_estimators=60, max_depth=3, min_samples_leaf=60, random_state=42, n_jobs=1
                        ),
                    ),
                ]
            ),
            clip_q=0.02,
        ),
        "PriceCore_HistGB": _WinsorizedEstimator(
            Pipeline(
                [
                    ("imp", SimpleImputer(strategy="median")),
                    (
                        "est",
                        HistGradientBoostingRegressor(
                            max_depth=2,
                            min_samples_leaf=60,
                            max_iter=35,
                            l2_regularization=50.0,
                            learning_rate=0.02,
                            random_state=42,
                        ),
                    ),
                ]
            ),
            clip_q=0.02,
        ),
    }


def _baseline_predictions(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict[str, np.ndarray]:
    """Produce mandatory naive baselines strictly fit on train_df."""
    n_te = len(test_df)
    mean_by_tk = train_df.groupby("ticker")["target_next_logret"].mean().to_dict()
    global_mean = float(train_df["target_next_logret"].mean()) if len(train_df) else 0.0
    ewma_by_tk = (
        train_df.sort_values("session_date")
        .groupby("ticker")["target_next_logret"]
        .apply(lambda s: float(s.ewm(span=20, min_periods=1).mean().iloc[-1]))
        .to_dict()
    )

    ar1_slopes: dict[str, tuple[float, float]] = {}
    for tk, grp in train_df.groupby("ticker"):
        sub = grp.dropna(subset=["logret_1d", "target_next_logret"])
        if len(sub) >= 30 and float(sub["logret_1d"].std()) > 1e-8:
            slope, intercept, _, _, _ = stats.linregress(sub["logret_1d"].to_numpy(), sub["target_next_logret"].to_numpy())
            ar1_slopes[str(tk)] = (float(intercept), float(np.clip(slope, -0.5, 0.5)))
        else:
            ar1_slopes[str(tk)] = (global_mean, 0.0)

    hist_pred = np.array([mean_by_tk.get(tk, global_mean) for tk in test_df["ticker"]], dtype=float)
    ewma_pred = np.array([ewma_by_tk.get(tk, global_mean) for tk in test_df["ticker"]], dtype=float)
    ar1_pred = np.empty(n_te, dtype=float)
    for i, (_, r) in enumerate(test_df.iterrows()):
        b0, b1 = ar1_slopes.get(str(r["ticker"]), (global_mean, 0.0))
        x1 = float(r["logret_1d"]) if pd.notna(r["logret_1d"]) else 0.0
        ar1_pred[i] = b0 + b1 * x1

    return {
        "ZeroReturn": np.zeros(n_te, dtype=float),
        "HistoricalMean": hist_pred,
        "EWMADrift": ewma_pred,
        "AR1": ar1_pred,
    }


def _compute_conformal_quantiles(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scales: np.ndarray,
    *,
    window: int = 252,
) -> tuple[float, float, float]:
    """Rolling split-conformal scaled residual quantiles (q_80, q_90, cov_80) and empirical coverage."""
    if len(y_true) < 10:
        return 1.2816, 1.6449, 0.8
    s_win = np.maximum(scales[-window:], 0.005)
    res = np.abs(y_true[-window:] - y_pred[-window:]) / s_win
    n = len(res)
    q80 = float(np.quantile(res, min(1.0, math.ceil((n + 1) * 0.80) / n)))
    q90 = float(np.quantile(res, min(1.0, math.ceil((n + 1) * 0.90) / n)))
    cov80 = conformal_coverage_check(y_true[-window:], y_pred[-window:] - q80 * s_win, y_pred[-window:] + q80 * s_win)
    return round(q80, 4), round(q90, 4), cov80


def run_purged_walk_forward(
    feat_df: pd.DataFrame,
    *,
    min_train_dates: int = 252,
    test_window_dates: int = 21,
    embargo_dates: int = 1,
) -> dict[str, Any]:
    """Run purged walk-forward comparison of baselines vs Price Core models across 5y panel."""
    supervised = feat_df.dropna(subset=["target_next_logret", "logret_20d", "realized_vol_20d"]).sort_values(
        ["session_date", "ticker"]
    ).reset_index(drop=True)

    splits = purged_walk_forward_splits(
        supervised["session_date"],
        min_train_dates=min_train_dates,
        test_window_dates=test_window_dates,
        embargo_dates=embargo_dates,
    )
    if not splits:
        return {"status": "INSUFFICIENT_DATA", "n_folds": 0, "scorecard": []}

    model_names = ["ZeroReturn", "HistoricalMean", "EWMADrift", "AR1"] + list(_build_core_estimators().keys()) + ["PriceCore_Ensemble_v2"]
    oos_preds: dict[str, list[float]] = {m: [] for m in model_names}
    oos_true: list[float] = []
    oos_close: list[float] = []
    oos_scales: list[float] = []
    oos_dates: list[date] = []
    oos_tickers: list[str] = []

    X_all = supervised[CORE_FEATURE_COLS].copy()
    y_all = supervised["target_next_logret"].to_numpy(dtype=float)

    for tr_idx, te_idx in splits:
        tr_df = supervised.iloc[tr_idx]
        te_df = supervised.iloc[te_idx]
        X_tr = X_all.iloc[tr_idx]
        y_tr = y_all[tr_idx]
        X_te = X_all.iloc[te_idx]

        base = _baseline_predictions(tr_df, te_df)
        for m, arr in base.items():
            oos_preds[m].extend(arr.tolist())

        estimators = _build_core_estimators()
        fold_preds: dict[str, np.ndarray] = {}
        for m, est in estimators.items():
            est.fit(X_tr, y_tr)
            p_arr = est.predict(X_te)
            fold_preds[m] = p_arr
            oos_preds[m].extend(p_arr.tolist())

        ens_arr = (
            0.45 * fold_preds["PriceCore_RandomForest"]
            + 0.30 * fold_preds["PriceCore_ExtraTrees"]
            + 0.25 * fold_preds["PriceCore_Ridge"]
        )
        oos_preds["PriceCore_Ensemble_v2"].extend(ens_arr.tolist())

        oos_true.extend(te_df["target_next_logret"].tolist())
        oos_close.extend(te_df["close"].tolist())
        sc_arr = np.maximum(
            np.where(
                te_df["atr_pct"].notna(),
                te_df["atr_pct"].to_numpy(dtype=float) * 0.7,
                te_df["realized_vol_20d"].fillna(0.02).to_numpy(dtype=float),
            ),
            0.005,
        )
        oos_scales.extend(sc_arr.tolist())
        oos_dates.extend(te_df["session_date"].tolist())
        oos_tickers.extend(te_df["ticker"].tolist())

    yt = np.asarray(oos_true, dtype=float)
    lc = np.asarray(oos_close, dtype=float)
    sc = np.asarray(oos_scales, dtype=float)

    scorecard: list[dict[str, Any]] = []
    for m in model_names:
        yp = np.asarray(oos_preds[m], dtype=float)
        metrics = evaluate_forecast_series(yt, yp, last_close=lc)
        metrics["model"] = m
        dm_ar1 = diebold_mariano_hln(yt, yp, np.asarray(oos_preds["AR1"], dtype=float), h=1)
        metrics["dm_vs_ar1"] = dm_ar1["dm_stat"]
        metrics["dm_vs_ar1_p"] = dm_ar1["p_value"]
        scorecard.append(metrics)

    q80, q90, emp_cov80 = _compute_conformal_quantiles(yt, np.asarray(oos_preds["PriceCore_Ensemble_v2"]), sc)
    cov90 = conformal_coverage_check(
        yt[-252:],
        np.asarray(oos_preds["PriceCore_Ensemble_v2"])[-252:] - q90 * sc[-252:],
        np.asarray(oos_preds["PriceCore_Ensemble_v2"])[-252:] + q90 * sc[-252:],
    )

    return {
        "status": "OK",
        "n_folds": len(splits),
        "n_trials_logged": len(model_names),
        "oos_obs": len(yt),
        "conformal": {
            "q80": q80,
            "q90": q90,
            "empirical_cov80_last252": emp_cov80,
            "empirical_cov90_last252": cov90,
        },
        "scorecard": sorted(scorecard, key=lambda r: r["rmse_logret"]),
        "oos_frame": pd.DataFrame(
            {
                "session_date": oos_dates,
                "ticker": oos_tickers,
                "y_true": yt,
                "scale": sc,
                **{f"pred_{m}": oos_preds[m] for m in model_names},
            }
        ),
    }


def _fit_residual_overlay(
    train_df: pd.DataFrame,
    overlay_cols: list[str],
    missing_col: str | None = None,
) -> Pipeline | None:
    sub = train_df if missing_col is None else train_df[~train_df[missing_col]]
    valid_cols = [c for c in overlay_cols if c in sub.columns and sub[c].notna().any()]
    if len(sub) < 5 or not valid_cols:
        return None
    pipe = Pipeline(
        [
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("est", Ridge(alpha=80.0)),
        ]
    )
    pipe.fit(sub[valid_cols], sub["residual"].to_numpy(dtype=float))
    return pipe


def evaluate_sentiment_ablation(feat_df: pd.DataFrame, wf_result: dict[str, Any]) -> dict[str, Any]:
    """Compare Price-Only Core vs +Social, +News, and +Both across realized sentiment sessions.

    Never fills missing social/news days with fake neutral sentiment: when a stream is missing
    for a row, that stream's residual overlay contribution is masked strictly to 0.0.
    """
    supervised = feat_df.dropna(subset=["target_next_logret"]).copy()
    has_sent = (~supervised["retail_sentiment_missing"]) | (~supervised["news_sentiment_missing"]) | (~supervised["inst_tg_missing"])
    sent_rows = supervised[has_sent].sort_values(["session_date", "ticker"]).reset_index(drop=True)

    if len(sent_rows) < 6 or len(sent_rows["session_date"].unique()) < 2:
        return {
            "status": "INSUFFICIENT_REALIZED_SESSIONS",
            "n_sentiment_obs": int(len(sent_rows)),
            "n_sentiment_sessions": int(sent_rows["session_date"].nunique()) if not sent_rows.empty else 0,
            "ablation": [],
        }

    # Build causal price-core predictions on the sentiment window using strictly earlier history
    min_sent_date = sent_rows["session_date"].min()
    hist_train = supervised[supervised["session_date"] < min_sent_date].dropna(subset=["logret_20d", "realized_vol_20d"])
    if len(hist_train) < 100:
        return {"status": "INSUFFICIENT_HISTORY", "ablation": []}

    core_pipe = _CoreEnsembleV2()
    core_pipe.fit(hist_train[CORE_FEATURE_COLS], hist_train["target_next_logret"].to_numpy(dtype=float))

    sent_rows["core_pred"] = core_pipe.predict(sent_rows[CORE_FEATURE_COLS])
    sent_rows["residual"] = sent_rows["target_next_logret"] - sent_rows["core_pred"]

    # Expanding date-by-date leave-future-out evaluation across realized sentiment sessions
    dates = sorted(sent_rows["session_date"].unique().tolist())
    variants = ["PriceOnly", "PlusSocial", "PlusNews", "PlusBoth"]
    preds: dict[str, list[float]] = {v: [] for v in variants}
    y_eval: list[float] = []
    close_eval: list[float] = []

    for i in range(1, len(dates)):
        tr_sub = sent_rows[sent_rows["session_date"] < dates[i]]
        te_sub = sent_rows[sent_rows["session_date"] == dates[i]]
        if len(tr_sub) < 3:
            continue

        soc_pipe = _fit_residual_overlay(tr_sub, SOCIAL_OVERLAY_COLS, "retail_sentiment_missing")
        news_pipe = _fit_residual_overlay(tr_sub, NEWS_OVERLAY_COLS, None)
        both_cols = [c for c in SOCIAL_OVERLAY_COLS + NEWS_OVERLAY_COLS if c in tr_sub.columns]

        core_te = te_sub["core_pred"].to_numpy(dtype=float)
        soc_delta = np.zeros(len(te_sub), dtype=float)
        if soc_pipe is not None:
            valid_soc = [c for c in SOCIAL_OVERLAY_COLS if c in tr_sub.columns and (~tr_sub["retail_sentiment_missing"]).any()]
            avail = ~te_sub["retail_sentiment_missing"].to_numpy()
            if valid_soc and np.any(avail):
                soc_delta[avail] = np.clip(soc_pipe.predict(te_sub.loc[avail, valid_soc]), -0.02, 0.02)

        news_delta = np.zeros(len(te_sub), dtype=float)
        if news_pipe is not None:
            valid_news = [c for c in NEWS_OVERLAY_COLS if c in tr_sub.columns and tr_sub[c].notna().any()]
            avail_n = (~te_sub["news_sentiment_missing"].to_numpy()) | (~te_sub["inst_tg_missing"].to_numpy())
            if valid_news and np.any(avail_n):
                news_delta[avail_n] = np.clip(news_pipe.predict(te_sub.loc[avail_n, valid_news]), -0.02, 0.02)

        preds["PriceOnly"].extend(core_te.tolist())
        preds["PlusSocial"].extend((core_te + soc_delta).tolist())
        preds["PlusNews"].extend((core_te + news_delta).tolist())
        preds["PlusBoth"].extend((core_te + 0.5 * (soc_delta + news_delta)).tolist())
        y_eval.extend(te_sub["target_next_logret"].tolist())
        close_eval.extend(te_sub["close"].tolist())

    if not y_eval:
        return {"status": "INSUFFICIENT_REALIZED_SESSIONS", "ablation": []}

    yt = np.asarray(y_eval, dtype=float)
    lc = np.asarray(close_eval, dtype=float)
    ablation = []
    for v in variants:
        yp = np.asarray(preds[v], dtype=float)
        m = evaluate_forecast_series(yt, yp, last_close=lc)
        m["variant"] = v
        dm = diebold_mariano_hln(yt, yp, np.asarray(preds["PriceOnly"], dtype=float), h=1)
        m["dm_vs_price_only"] = dm["dm_stat"]
        m["dm_vs_price_only_p"] = dm["p_value"]
        ablation.append(m)

    return {
        "status": "OK",
        "n_sentiment_obs": int(len(yt)),
        "n_sentiment_sessions": len(dates) - 1,
        "ablation": ablation,
    }


def _next_session_date(cal_code: str, sess_date: date) -> date:
    cal = get_calendar(cal_code)
    nxt = cal.next_session(pd.Timestamp(sess_date))
    return nxt.date()


def _append_hash_chained_ledger(ledger_path: Path, records: list[Any]) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    prev_hash = "0" * 64
    if ledger_path.exists():
        lines = [l for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if lines:
            prev_hash = str(json.loads(lines[-1])["entry_hash"])

    with ledger_path.open("a", encoding="utf-8") as f:
        for rec in records:
            payload = rec.model_dump(mode="json")
            payload["prev_hash"] = prev_hash
            canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False)
            entry_hash = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
            payload["entry_hash"] = entry_hash
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
            prev_hash = entry_hash


def verify_ledger_chain(ledger_path: Path) -> tuple[bool, int]:
    """Verify SHA-256 hash chain integrity across all rows of prediction_ledger.jsonl."""
    if not ledger_path.exists():
        return True, 0
    lines = [l for l in ledger_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    expected_prev = "0" * 64
    for line in lines:
        obj = json.loads(line)
        recorded_hash = obj.pop("entry_hash", None)
        if obj.get("prev_hash") != expected_prev:
            return False, 0
        canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False)
        recomputed = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        if recomputed != recorded_hash:
            return False, 0
        expected_prev = str(recorded_hash)
    return True, len(lines)


def predict_next_session(
    store: DuckDBStore,
    registry: UniverseRegistry,
    feat_df: pd.DataFrame,
    wf_result: dict[str, Any],
    *,
    ledger_path: Path,
    allow_mock: bool = False,
) -> list[PredictionRecord]:
    """Train final frozen PriceCore + Conformal bands cleanly and output n+1 forecasts."""
    if feat_df.empty:
        return []

    # Check data provenance rule (Section 8.3)
    cur = store.conn.cursor()
    try:
        origins = cur.execute("SELECT DISTINCT data_origin FROM price_bars").fetchall()
        origin_set = {str(r[0]) for r in origins}
        if not allow_mock and origin_set.intersection({"mock", "synthetic"}):
            raise ConfigError("Refusing predictions on mock/synthetic data unless --allow-mock is passed.")
        has_real_social = cur.execute("SELECT COUNT(*) FROM social_posts WHERE data_origin='real'").fetchone()[0] > 0
        bar_origin = DataOrigin.REAL if has_real_social else DataOrigin.HISTORICAL
    finally:
        cur.close()

    train_df = feat_df.dropna(subset=["target_next_logret", "logret_20d", "realized_vol_20d"])
    core_pipe = _CoreEnsembleV2()
    core_pipe.fit(train_df[CORE_FEATURE_COLS], train_df["target_next_logret"].to_numpy(dtype=float))

    # Fit optional regularized sentiment & news overlays strictly on non-missing observations ONLY
    soc_df = train_df[~train_df["retail_sentiment_missing"]].copy()
    if not soc_df.empty:
        soc_df["residual"] = soc_df["target_next_logret"] - core_pipe.predict(soc_df[CORE_FEATURE_COLS])
    soc_overlay = _fit_residual_overlay(soc_df, SOCIAL_OVERLAY_COLS, None) if len(soc_df) >= 8 else None

    news_df = train_df[(~train_df["news_sentiment_missing"]) | (~train_df["inst_tg_missing"])].copy()
    if not news_df.empty:
        news_df["residual"] = news_df["target_next_logret"] - core_pipe.predict(news_df[CORE_FEATURE_COLS])
    news_overlay = _fit_residual_overlay(news_df, NEWS_OVERLAY_COLS, None) if len(news_df) >= 8 else None

    q80 = float(wf_result.get("conformal", {}).get("q80", 1.2816))
    q90 = float(wf_result.get("conformal", {}).get("q90", 1.6449))
    feat_hash = hashlib.sha1("|".join(CORE_FEATURE_COLS + SOCIAL_OVERLAY_COLS + NEWS_OVERLAY_COLS).encode("utf-8")).hexdigest()[:12]

    records: list[PredictionRecord] = []
    for asset in registry.all_assets():
        t_rows = feat_df[feat_df["ticker"] == asset.ticker].sort_values("session_date")
        if len(t_rows) < 30:
            last_row = t_rows.iloc[-1] if not t_rows.empty else None
            sess_d = last_row["session_date"] if last_row is not None else now_utc().date()
            asof_dt = (
                pd.Timestamp(last_row["asof_utc"]).to_pydatetime()
                if last_row is not None
                else now_utc()
            )
            if asof_dt.tzinfo is None:
                asof_dt = asof_dt.replace(tzinfo=UTC)
            records.append(
                PredictionRecord(
                    pred_id=hashlib.sha1(f"{asset.ticker}|{sess_d}|INSUFF".encode()).hexdigest()[:20],
                    exchange=asset.exchange,
                    ticker=asset.ticker,
                    asof_utc=asof_dt,
                    target_session=_next_session_date(asset.calendar_code, sess_d),
                    last_close=float(last_row["close"]) if last_row is not None else 0.0,
                    pred_logret=0.0,
                    pred_price=float(last_row["close"]) if last_row is not None else 0.0,
                    lo_80=0.0,
                    hi_80=0.0,
                    lo_90=0.0,
                    hi_90=0.0,
                    p_up=0.5,
                    model_id="Hybrid_PriceCore_Conformal_v1",
                    feature_hash=feat_hash,
                    status="INSUFFICIENT_DATA",
                    data_origin=bar_origin,
                )
            )
            continue

        latest = t_rows.iloc[-1:]
        last_close = float(latest["close"].iloc[0])
        sess_d = pd.Timestamp(latest["session_date"].iloc[0]).date()
        asof_dt = pd.Timestamp(latest["asof_utc"].iloc[0]).to_pydatetime()
        if asof_dt.tzinfo is None:
            asof_dt = asof_dt.replace(tzinfo=UTC)
        target_d = _next_session_date(asset.calendar_code, sess_d)

        pred_lr = float(core_pipe.predict(latest[CORE_FEATURE_COLS])[0])
        soc_delta = 0.0
        if soc_overlay is not None and not bool(latest["retail_sentiment_missing"].iloc[0]):
            valid_soc = [c for c in SOCIAL_OVERLAY_COLS if c in latest.columns and soc_df[c].notna().any()]
            if valid_soc:
                soc_delta = float(np.clip(soc_overlay.predict(latest[valid_soc])[0], -0.02, 0.02))
        news_delta = 0.0
        if news_overlay is not None and (not bool(latest["news_sentiment_missing"].iloc[0]) or not bool(latest["inst_tg_missing"].iloc[0])):
            valid_news = [c for c in NEWS_OVERLAY_COLS if c in latest.columns and news_df[c].notna().any()]
            if valid_news:
                news_delta = float(np.clip(news_overlay.predict(latest[valid_news])[0], -0.02, 0.02))
        if not bool(latest["retail_sentiment_missing"].iloc[0]) and news_delta != 0.0:
            pred_lr += 0.65 * soc_delta + 0.35 * news_delta
        else:
            pred_lr += soc_delta + 0.5 * news_delta

        atr_pct = float(latest["atr_pct"].iloc[0]) if pd.notna(latest["atr_pct"].iloc[0]) else 0.02
        rvol = float(latest["realized_vol_20d"].iloc[0]) if pd.notna(latest["realized_vol_20d"].iloc[0]) else 0.02
        scale = max(atr_pct * 0.7, rvol, 0.005)
        sigma = max(rvol, atr_pct * 0.65, 0.008)

        pred_price = last_close * math.exp(pred_lr)
        lo_80 = last_close * math.exp(pred_lr - q80 * scale)
        hi_80 = last_close * math.exp(pred_lr + q80 * scale)
        lo_90 = last_close * math.exp(pred_lr - q90 * scale)
        hi_90 = last_close * math.exp(pred_lr + q90 * scale)
        p_up = float(stats.norm.cdf(pred_lr / sigma))

        records.append(
            PredictionRecord(
                pred_id=hashlib.sha1(f"{asset.ticker}|{sess_d}|Hybrid_v2".encode()).hexdigest()[:20],
                exchange=asset.exchange,
                ticker=asset.ticker,
                asof_utc=asof_dt,
                target_session=target_d,
                last_close=round(last_close, 4),
                pred_logret=round(pred_lr, 6),
                pred_price=round(pred_price, 4),
                lo_80=round(lo_80, 4),
                hi_80=round(hi_80, 4),
                lo_90=round(lo_90, 4),
                hi_90=round(hi_90, 4),
                p_up=round(p_up, 4),
                model_id="Hybrid_Ensemble_v2_Conformal",
                feature_hash=feat_hash,
                status="OK",
                data_origin=bar_origin,
            )
        )

    # Persist into DuckDB `predictions` and append to tamper-evident SHA-256 ledger
    cur = store.conn.cursor()
    try:
        pred_df = pd.DataFrame([r.model_dump(mode="python") for r in records])
        pred_df["data_origin"] = [r.data_origin.value for r in records]
        cur.register("_tmp_preds", pred_df)
        cur.execute("INSERT OR REPLACE INTO predictions SELECT * FROM _tmp_preds")
        cur.unregister("_tmp_preds")
    finally:
        cur.close()

    _append_hash_chained_ledger(ledger_path, records)
    return records


def is_bar_finalized(
    exchange: str,
    session_date: date,
    bar_fetched_at_utc: datetime | None,
    *,
    data_origin: str = "real",
    now_dt: datetime | None = None,
    settle_buffer_minutes: int = 20,
) -> tuple[bool, str]:
    """Return `(True, 'FINAL')` only when exchange session & closing auction have settled."""
    ref_now = now_dt.astimezone(UTC) if now_dt is not None else now_utc()
    cal_code = "XHKG" if exchange == "HKEX" else "XKRX"
    try:
        close_utc = get_session_close_utc(session_date, cal_code)
    except ValueError:
        # Synthetic weekend-adjacent fixtures or non-calendar dates fall back to 08:00 UTC
        close_utc = datetime(session_date.year, session_date.month, session_date.day, 8, 0, tzinfo=UTC)

    buffer = timedelta(minutes=settle_buffer_minutes) if str(data_origin) == "real" else timedelta(0)
    cutoff = close_utc + buffer

    if ref_now < cutoff:
        return False, f"SESSION_NOT_FINALIZED_YET (close_cutoff={cutoff.strftime('%Y-%m-%d %H:%MZ')})"

    if str(data_origin) == "real":
        if bar_fetched_at_utc is None:
            return False, "MISSING_FETCH_TIMESTAMP"
        fetched_utc = bar_fetched_at_utc.replace(tzinfo=UTC) if bar_fetched_at_utc.tzinfo is None else bar_fetched_at_utc.astimezone(UTC)
        if fetched_utc < cutoff:
            return False, f"INTRADAY_PARTIAL_BAR (fetched={fetched_utc.strftime('%H:%MZ')} < cutoff={cutoff.strftime('%H:%MZ')})"

    return True, "FINAL"


def _load_prediction_hash_map(ledger_path: Path | None) -> dict[str, str]:
    if ledger_path is None or not ledger_path.exists():
        return {}
    out: dict[str, str] = {}
    for line in ledger_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            obj = json.loads(line)
            if obj.get("pred_id") and obj.get("entry_hash"):
                out[str(obj["pred_id"])] = str(obj["entry_hash"])
        except Exception:
            continue
    return out


def score_realized_predictions(
    store: DuckDBStore,
    *,
    ledger_path: Path | None = None,
    checks_path: Path | None = None,
    now_dt: datetime | None = None,
) -> pd.DataFrame:
    """Score finalized target_session closes into DuckDB & append-only `realized_checks.jsonl`.

    Original `prediction_ledger.jsonl` rows are NEVER mutated. Any ticker whose session bar
    has not closed + settled (or was fetched intraday before settlement) is marked PENDING.
    """
    cur = store.conn.cursor()
    try:
        preds = cur.execute("SELECT * FROM predictions ORDER BY target_session DESC, exchange, ticker").df()
        if preds.empty:
            return preds
        bars = cur.execute(
            """
            SELECT ticker, session_date, close, fetched_at_utc, data_origin, source
            FROM price_bars
            WHERE bar_interval='1d'
            ORDER BY ticker, session_date, CASE WHEN source='apify_historical_prices' THEN 0 ELSE 1 END
            """
        ).df()
        bar_map: dict[tuple[str, date], tuple[float, datetime | None, str]] = {}
        for _, br in bars.iterrows():
            key = (str(br["ticker"]), pd.Timestamp(br["session_date"]).date())
            if key not in bar_map:
                ft = pd.Timestamp(br["fetched_at_utc"]).to_pydatetime() if pd.notna(br["fetched_at_utc"]) else None
                if ft is not None and ft.tzinfo is None:
                    ft = ft.replace(tzinfo=UTC)
                bar_map[key] = (float(br["close"]), ft, str(br.get("data_origin") or "real"))

        pred_hashes = _load_prediction_hash_map(ledger_path)
        existing_checks: set[tuple[str, str]] = set()
        if checks_path is not None and checks_path.exists():
            for line in checks_path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    cobj = json.loads(line)
                    existing_checks.add((str(cobj.get("pred_id")), str(cobj.get("check_status"))))
                except Exception:
                    continue

        now_ts = now_dt.astimezone(UTC) if now_dt is not None else now_utc()
        updates = []
        check_records: list[RealizedCheckRecord] = []

        for _, r in preds.iterrows():
            pid = str(r["pred_id"])
            tk = str(r["ticker"])
            ex = str(r["exchange"])
            target_d = pd.Timestamp(r["target_session"]).date()
            last_c = float(r["last_close"])
            pred_c = float(r["pred_price"])
            pred_lr = float(r["pred_logret"])
            lo_80 = float(r["lo_80"])
            hi_80 = float(r["hi_80"])
            lo_90 = float(r["lo_90"])
            hi_90 = float(r["hi_90"])
            pred_origin = str(r.get("data_origin") or "real")
            pred_hash = pred_hashes.get(pid, "UNRECORDED")

            key = (tk, target_d)
            if key not in bar_map or last_c <= 0:
                reason = "NO_BAR_YET"
                fin_ok = False
                bar_ft = None
                real_c = None
            else:
                real_c, bar_ft, bar_origin = bar_map[key]
                eff_origin = "real" if pred_origin == "real" and bar_origin == "real" else bar_origin
                fin_ok, reason = is_bar_finalized(
                    ex, target_d, bar_ft, data_origin=eff_origin, now_dt=now_ts
                )

            if fin_ok and real_c is not None:
                real_lr = round(math.log(real_c / last_c), 6)
                px_err = round(real_c - pred_c, 4)
                abs_pct_err = round(abs(real_c - pred_c) / real_c * 100.0, 4) if real_c > 0 else None
                lr_err = round(real_lr - pred_lr, 6)
                dir_hit = bool((pred_lr >= 0 and real_lr >= 0) or (pred_lr < 0 and real_lr < 0))
                in80 = bool(lo_80 <= real_c <= hi_80)
                in90 = bool(lo_90 <= real_c <= hi_90)
                status: Literal["FINAL_SCORED", "PENDING"] = "FINAL_SCORED"
                pending_rsn = None
                updates.append((real_c, real_lr, now_ts, pid))
            else:
                real_c = None
                real_lr = None
                px_err = None
                abs_pct_err = None
                lr_err = None
                dir_hit = None
                in80 = None
                in90 = None
                status = "PENDING"
                pending_rsn = reason

            chk_id = hashlib.sha1(f"{pid}|{status}|{target_d}".encode("utf-8")).hexdigest()[:20]
            check_records.append(
                RealizedCheckRecord(
                    check_id=chk_id,
                    pred_id=pid,
                    pred_entry_hash=pred_hash,
                    exchange=ex,  # type: ignore[arg-type]
                    ticker=tk,
                    target_session=target_d,
                    last_close=round(last_c, 4),
                    pred_price=round(pred_c, 4),
                    pred_logret=round(pred_lr, 6),
                    lo_80=round(lo_80, 4),
                    hi_80=round(hi_80, 4),
                    lo_90=round(lo_90, 4),
                    hi_90=round(hi_90, 4),
                    realised_close=round(real_c, 4) if real_c is not None else None,
                    realised_logret=real_lr,
                    price_error=px_err,
                    abs_pct_error=abs_pct_err,
                    logret_error=lr_err,
                    direction_hit=dir_hit,
                    in_80_band=in80,
                    in_90_band=in90,
                    check_status=status,
                    pending_reason=pending_rsn,
                    bar_fetched_at_utc=bar_ft,
                    checked_at_utc=now_ts,
                )
            )

        if updates:
            cur.executemany(
                "UPDATE predictions SET realised_close = ?, realised_logret = ?, scored_at_utc = ? WHERE pred_id = ?",
                updates,
            )

        if check_records:
            chk_df = pd.DataFrame([c.model_dump(mode="python") for c in check_records])
            pids = [(c.pred_id,) for c in check_records]
            cur.executemany("DELETE FROM realized_checks WHERE pred_id = ?", pids)
            cur.register("_tmp_checks", chk_df)
            cur.execute("INSERT OR REPLACE INTO realized_checks SELECT * FROM _tmp_checks")
            cur.unregister("_tmp_checks")

        if checks_path is not None and check_records:
            to_append = [c for c in check_records if (c.pred_id, c.check_status) not in existing_checks]
            if to_append:
                _append_hash_chained_ledger(checks_path, to_append)

        return cur.execute(
            """
            SELECT * FROM realized_checks
            QUALIFY ROW_NUMBER() OVER (
                PARTITION BY pred_id
                ORDER BY CASE WHEN check_status = 'FINAL_SCORED' THEN 0 ELSE 1 END, checked_at_utc DESC
            ) = 1
            ORDER BY target_session DESC, exchange, ticker
            """
        ).df()
    finally:
        cur.close()
