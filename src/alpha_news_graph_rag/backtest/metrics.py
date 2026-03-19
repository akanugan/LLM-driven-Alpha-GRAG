from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def sharpe_ratio(daily_returns: pd.Series, risk_free_rate_annual: float = 0.0, trading_days: int = 252) -> float:
    r = daily_returns.dropna()
    if len(r) < 2:
        return float("nan")
    rf_daily = (risk_free_rate_annual / trading_days) if trading_days > 0 else 0.0
    excess = r - rf_daily
    std = excess.std(ddof=1)
    if std == 0 or np.isnan(std):
        return float("nan")
    return float((excess.mean() / std) * np.sqrt(trading_days))


def max_drawdown(equity: pd.Series) -> float:
    eq = equity.dropna()
    if eq.empty:
        return float("nan")
    running_max = eq.cummax()
    drawdown = (eq / running_max) - 1.0
    return float(drawdown.min())


def ic_over_time(
    alpha_row: pd.DataFrame,
    forward_returns_row: pd.DataFrame,
) -> float:
    """
    Spearman correlation between alpha cross-section and forward returns cross-section.
    Expects a (ticker -> value) row-like Series or DataFrame with one row.
    """
    # Convert to arrays aligned on tickers.
    a = alpha_row.values.flatten()
    r = forward_returns_row.values.flatten()
    # Drop NaNs
    mask = np.isfinite(a) & np.isfinite(r)
    if mask.sum() < 5:
        return float("nan")
    a_m = a[mask]
    r_m = r[mask]
    # If either vector is constant, Spearman is undefined.
    if np.all(a_m == a_m[0]) or np.all(r_m == r_m[0]):
        return float("nan")
    rho, _ = spearmanr(a_m, r_m)
    return float(rho)


def hit_rate(alpha: pd.DataFrame, forward_returns: pd.DataFrame) -> float:
    """
    Hit rate = fraction of ticker-day observations where sign(alpha) matches sign(forward return).
    """
    a = alpha.values.flatten()
    r = forward_returns.values.flatten()
    mask = np.isfinite(a) & np.isfinite(r)
    a = a[mask]
    r = r[mask]
    if len(a) == 0:
        return float("nan")
    return float(np.mean(np.sign(a) == np.sign(r)))

