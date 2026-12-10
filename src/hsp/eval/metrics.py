"""Rigorous financial out-of-sample evaluation: R2_OS, DM-HLN, Binomial, and Bootstrap."""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats


def r2_oos(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_bench: np.ndarray | None = None,
) -> float:
    """Campbell & Thompson (2008) out-of-sample R^2 vs benchmark (default 0.0 zero-return)."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    yb = np.zeros_like(yt) if y_bench is None else np.asarray(y_bench, dtype=float)
    num = float(np.sum((yt - yp) ** 2))
    den = float(np.sum((yt - yb) ** 2))
    if den <= 1e-18:
        return 0.0
    return round(1.0 - (num / den), 6)


def directional_accuracy_and_binom(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, int]:
    """Compute sign-match rate on non-zero moves and one-sided Binomial p-value vs 0.5."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mask = np.abs(yt) > 1e-12
    yt_m = yt[mask]
    yp_m = yp[mask]
    n = len(yt_m)
    if n == 0:
        return 0.0, 1.0, 0
    hits = int(np.sum(np.sign(yt_m) == np.sign(yp_m)))
    acc = hits / n
    pval = float(stats.binomtest(hits, n=n, p=0.5, alternative="greater").pvalue)
    return round(acc, 4), round(pval, 6), n


def diebold_mariano_hln(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_bench: np.ndarray,
    h: int = 1,
    loss: str = "mse",
) -> dict[str, float]:
    """Diebold-Mariano (1995) test with Harvey-Leybourne-Newbold (1997) finite-sample adjustment."""
    yt = np.asarray(y_true, dtype=float)
    pm = np.asarray(pred_model, dtype=float)
    pb = np.asarray(pred_bench, dtype=float)
    n = len(yt)
    if n < 5:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_loss_diff": 0.0, "n": float(n)}

    if loss == "mae":
        d = np.abs(yt - pb) - np.abs(yt - pm)
    else:
        d = (yt - pb) ** 2 - (yt - pm) ** 2  # Positive means model beats benchmark

    d_mean = float(np.mean(d))
    gamma0 = float(np.var(d, ddof=0))
    hac = gamma0
    for lag in range(1, min(h, n - 1)):
        cov = float(np.mean((d[lag:] - d_mean) * (d[:-lag] - d_mean)))
        hac += 2.0 * (1.0 - lag / h) * cov

    if hac <= 1e-18:
        return {"dm_stat": 0.0, "p_value": 1.0, "mean_loss_diff": round(d_mean, 8), "n": float(n)}

    dm_raw = d_mean / math.sqrt(hac / n)
    hln_factor = math.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n)
    dm_hln = dm_raw * hln_factor
    p_val = float(2.0 * stats.t.sf(abs(dm_hln), df=max(1, n - 1)))
    return {
        "dm_stat": round(dm_hln, 4),
        "p_value": round(p_val, 6),
        "mean_loss_diff": round(d_mean, 10),
        "n": float(n),
    }


def block_bootstrap_ci(
    values: np.ndarray,
    *,
    n_boot: int = 500,
    block_len: int = 5,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float]:
    """Moving-block bootstrap confidence interval for serially dependent error series."""
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0
    if n <= block_len:
        m = float(np.mean(arr))
        return round(m, 8), round(m, 8)

    rng = np.random.default_rng(seed)
    max_start = n - block_len
    n_blocks = int(math.ceil(n / block_len))
    means = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        starts = rng.integers(0, max_start + 1, size=n_blocks)
        sample = np.concatenate([arr[s : s + block_len] for s in starts])[:n]
        means[b] = float(np.mean(sample))

    lo = float(np.quantile(means, alpha / 2.0))
    hi = float(np.quantile(means, 1.0 - alpha / 2.0))
    return round(lo, 8), round(hi, 8)


def conformal_coverage_check(
    y_true: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
) -> float:
    """Empirical coverage fraction P(lo <= y_true <= hi)."""
    yt = np.asarray(y_true, dtype=float)
    lo_a = np.asarray(lo, dtype=float)
    hi_a = np.asarray(hi, dtype=float)
    if len(yt) == 0:
        return 0.0
    return round(float(np.mean((yt >= lo_a) & (yt <= hi_a))), 4)


def benjamini_hochberg_fdr(p_values: Sequence[float]) -> list[float]:
    """Compute Benjamini-Hochberg FDR adjusted q-values across multiple hypotheses."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(float(p) for p in p_values), key=lambda x: x[1])
    adj = [1.0] * m
    prev_min = 1.0
    for rank_rev in range(m, 0, -1):
        orig_idx, raw_p = indexed[rank_rev - 1]
        val = min(prev_min, raw_p * m / rank_rev)
        val = max(0.0, min(1.0, val))
        adj[orig_idx] = round(val, 6)
        prev_min = val
    return adj


def date_clustered_directional_test(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    session_dates: Sequence[Any],
    *,
    block_len: int = 5,
    n_boot: int = 400,
    seed: int = 42,
) -> dict[str, float]:
    """Compute date-clustered directional accuracy, HAC t-test vs 0.5, and moving-block bootstrap 95% CI."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    sd = pd.Series(pd.to_datetime(list(session_dates)).date)
    mask = np.abs(yt) > 1e-12
    if not np.any(mask):
        return {"dir_clustered_p": 1.0, "dir_ci95_lo": 0.0, "dir_ci95_hi": 0.0, "n_dates": 0}

    df = pd.DataFrame({"d": sd.loc[mask].values, "hit": (np.sign(yt[mask]) == np.sign(yp[mask])).astype(float)})
    daily_hits = df.groupby("d", sort=True)["hit"].mean().to_numpy(dtype=float)
    nd = len(daily_hits)
    if nd < 3:
        m = float(np.mean(daily_hits))
        return {"dir_clustered_p": 1.0, "dir_ci95_lo": round(m, 4), "dir_ci95_hi": round(m, 4), "n_dates": nd}

    diff = daily_hits - 0.5
    d_mean = float(np.mean(diff))
    var0 = float(np.var(diff, ddof=1))
    # Newey-West lag-1 adjustment over daily average hit rates
    cov1 = float(np.mean((diff[1:] - d_mean) * (diff[:-1] - d_mean))) if nd >= 4 else 0.0
    hac = max(1e-12, var0 + cov1)
    t_stat = d_mean / math.sqrt(hac / nd)
    p_val = float(stats.t.sf(t_stat, df=max(1, nd - 1)))
    lo, hi = block_bootstrap_ci(daily_hits, n_boot=n_boot, block_len=min(block_len, max(1, nd // 2)), seed=seed)
    return {
        "dir_clustered_p": round(p_val, 6),
        "dir_ci95_lo": round(max(0.0, lo), 4),
        "dir_ci95_hi": round(min(1.0, hi), 4),
        "n_dates": int(nd),
    }


def date_clustered_dm_hln(
    y_true: np.ndarray,
    pred_model: np.ndarray,
    pred_bench: np.ndarray,
    session_dates: Sequence[Any],
    *,
    h: int = 1,
    loss: str = "mse",
) -> dict[str, float]:
    """Date-clustered Diebold-Mariano-HLN test averaging cross-sectional loss diffs per date first."""
    yt = np.asarray(y_true, dtype=float)
    pm = np.asarray(pred_model, dtype=float)
    pb = np.asarray(pred_bench, dtype=float)
    if loss == "mae":
        d = np.abs(yt - pb) - np.abs(yt - pm)
    else:
        d = (yt - pb) ** 2 - (yt - pm) ** 2

    df = pd.DataFrame({"d": pd.to_datetime(list(session_dates)).date, "loss_diff": d})
    daily = df.groupby("d", sort=True)["loss_diff"].mean().to_numpy(dtype=float)
    n = len(daily)
    if n < 5:
        return {"dm_stat": 0.0, "p_value": 1.0, "n_dates": float(n)}
    d_mean = float(np.mean(daily))
    hac = float(np.var(daily, ddof=0))
    for lag in range(1, min(h, n - 1)):
        cov = float(np.mean((daily[lag:] - d_mean) * (daily[:-lag] - d_mean)))
        hac += 2.0 * (1.0 - lag / h) * cov
    if hac <= 1e-18:
        return {"dm_stat": 0.0, "p_value": 1.0, "n_dates": float(n)}
    dm_raw = d_mean / math.sqrt(hac / n)
    hln_factor = math.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n)
    dm_hln = dm_raw * hln_factor
    p_val = float(2.0 * stats.t.sf(abs(dm_hln), df=max(1, n - 1)))
    return {"dm_stat": round(dm_hln, 4), "p_value": round(p_val, 6), "n_dates": float(n)}


def evaluate_forecast_series(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    last_close: np.ndarray | None = None,
    session_dates: Sequence[Any] | None = None,
) -> dict[str, Any]:
    """Compute return & price-space metrics plus date-clustered panel uncertainty checks."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    rmse = float(np.sqrt(np.mean(err**2))) if len(err) else 0.0
    mae = float(np.mean(np.abs(err))) if len(err) else 0.0
    signed_bias_lr = float(np.mean(yp - yt)) if len(err) else 0.0
    r2_zero = r2_oos(yt, yp)
    dir_acc, binom_p, n_nonzero = directional_accuracy_and_binom(yt, yp)
    dm_zero = diebold_mariano_hln(yt, yp, np.zeros_like(yt), h=1, loss="mse")
    ci_lo, ci_hi = block_bootstrap_ci(err**2, n_boot=400, block_len=5, seed=42)

    out: dict[str, Any] = {
        "n_obs": int(len(yt)),
        "rmse_logret": round(rmse, 6),
        "mae_logret": round(mae, 6),
        "signed_bias_logret": round(signed_bias_lr, 6),
        "r2_oos_vs_zero": r2_zero,
        "directional_acc": dir_acc,
        "binom_p_val": binom_p,
        "n_dir_obs": n_nonzero,
        "dm_vs_zero": dm_zero["dm_stat"],
        "dm_p_val": dm_zero["p_value"],
        "mse_ci95_lo": ci_lo,
        "mse_ci95_hi": ci_hi,
    }

    if session_dates is not None and len(session_dates) == len(yt):
        dc_dir = date_clustered_directional_test(yt, yp, session_dates)
        dc_dm = date_clustered_dm_hln(yt, yp, np.zeros_like(yt), session_dates, h=1)
        out.update(
            {
                "dir_clustered_p_val": dc_dir["dir_clustered_p"],
                "dir_ci95_lo": dc_dir["dir_ci95_lo"],
                "dir_ci95_hi": dc_dir["dir_ci95_hi"],
                "n_unique_dates": dc_dir["n_dates"],
                "dm_clustered_vs_zero": dc_dm["dm_stat"],
                "dm_clustered_p_val": dc_dm["p_value"],
            }
        )

    if last_close is not None and len(last_close) == len(yt):
        lc = np.asarray(last_close, dtype=float)
        real_p = lc * np.exp(yt)
        pred_p = lc * np.exp(yp)
        px_diff = pred_p - real_p
        out["mape_pct"] = round(float(np.mean(np.abs(px_diff) / np.maximum(real_p, 1e-8)) * 100.0), 4)
        out["price_mae"] = round(float(np.mean(np.abs(px_diff))), 4)
        out["price_rmse"] = round(float(np.sqrt(np.mean(px_diff**2))), 4)
        out["price_signed_bias"] = round(float(np.mean(px_diff)), 4)

    return out


def compute_sliced_diagnostics(
    oos_df: pd.DataFrame,
    *,
    pred_col: str,
    q80_map: dict[str, float] | None = None,
    q90_map: dict[str, float] | None = None,
    default_q80: float = 1.2816,
    default_q90: float = 1.6449,
) -> dict[str, dict[str, dict[str, Any]]]:
    """Slice OOS return/price accuracy & interval coverage by ticker, exchange, vol regime, and year."""
    if oos_df.empty or pred_col not in oos_df.columns:
        return {}

    work = oos_df.copy()
    work["sess_dt"] = pd.to_datetime(work["session_date"])
    work["year"] = work["sess_dt"].dt.year.astype(str)

    if "realized_vol_20d" in work.columns and work["realized_vol_20d"].notna().sum() >= 30:
        try:
            work["vol_regime"] = pd.qcut(work["realized_vol_20d"].rank(method="first"), q=3, labels=["low_vol", "mid_vol", "high_vol"]).astype(str)
        except Exception:
            work["vol_regime"] = "all_vol"
    else:
        work["vol_regime"] = "all_vol"

    def _slice_stats(grp: pd.DataFrame) -> dict[str, Any]:
        yt = grp["y_true"].to_numpy(dtype=float)
        yp = grp[pred_col].to_numpy(dtype=float)
        lc = grp["last_close"].to_numpy(dtype=float) if "last_close" in grp.columns else None
        m = evaluate_forecast_series(yt, yp, last_close=lc, session_dates=grp["session_date"].tolist())
        if "scale" in grp.columns and q80_map is not None and q90_map is not None:
            sc = grp["scale"].to_numpy(dtype=float)
            q8 = np.array([q80_map.get(str(tk), default_q80) for tk in grp["ticker"]], dtype=float)
            q9 = np.array([q90_map.get(str(tk), default_q90) for tk in grp["ticker"]], dtype=float)
            m["cov80"] = conformal_coverage_check(yt, yp - q8 * sc, yp + q8 * sc)
            m["cov90"] = conformal_coverage_check(yt, yp - q9 * sc, yp + q9 * sc)
            m["mean_width80_pct"] = round(float(np.mean(2.0 * q8 * sc * 100.0)), 3)
        return m

    slices: dict[str, dict[str, dict[str, Any]]] = {
        "by_ticker": {},
        "by_exchange": {},
        "by_volatility_regime": {},
        "by_year": {},
    }
    for tk, grp in work.groupby("ticker"):
        slices["by_ticker"][str(tk)] = _slice_stats(grp)
    if "exchange" in work.columns:
        for ex, grp in work.groupby("exchange"):
            slices["by_exchange"][str(ex)] = _slice_stats(grp)
    for vr, grp in work.groupby("vol_regime"):
        slices["by_volatility_regime"][str(vr)] = _slice_stats(grp)
    for yr, grp in work.groupby("year"):
        slices["by_year"][str(yr)] = _slice_stats(grp)
    return slices
