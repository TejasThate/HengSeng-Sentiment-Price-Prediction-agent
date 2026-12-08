"""Rigorous financial out-of-sample evaluation: R2_OS, DM-HLN, Binomial, and Bootstrap."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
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


def evaluate_forecast_series(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    last_close: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute standardized return & price-space metrics against zero-return benchmark."""
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    err = yt - yp
    rmse = float(np.sqrt(np.mean(err**2))) if len(err) else 0.0
    mae = float(np.mean(np.abs(err))) if len(err) else 0.0
    r2_zero = r2_oos(yt, yp)
    dir_acc, binom_p, n_nonzero = directional_accuracy_and_binom(yt, yp)
    dm_zero = diebold_mariano_hln(yt, yp, np.zeros_like(yt), h=1, loss="mse")
    ci_lo, ci_hi = block_bootstrap_ci(err**2, n_boot=400, block_len=5, seed=42)

    out: dict[str, Any] = {
        "n_obs": int(len(yt)),
        "rmse_logret": round(rmse, 6),
        "mae_logret": round(mae, 6),
        "r2_oos_vs_zero": r2_zero,
        "directional_acc": dir_acc,
        "binom_p_val": binom_p,
        "n_dir_obs": n_nonzero,
        "dm_vs_zero": dm_zero["dm_stat"],
        "dm_p_val": dm_zero["p_value"],
        "mse_ci95_lo": ci_lo,
        "mse_ci95_hi": ci_hi,
    }

    if last_close is not None and len(last_close) == len(yt):
        lc = np.asarray(last_close, dtype=float)
        real_p = lc * np.exp(yt)
        pred_p = lc * np.exp(yp)
        mape = float(np.mean(np.abs(real_p - pred_p) / np.maximum(real_p, 1e-8)) * 100.0)
        out["mape_pct"] = round(mape, 4)

    return out
