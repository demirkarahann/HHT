"""
Portfolio Performance Summary Metrics for Multi-Day HHT Trend-Alignment Strategies.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


TRADING_DAYS_PER_YEAR = 252


def compute_performance_stats(
    daily_simple_returns: pd.Series,
    weights_df: pd.DataFrame | None = None,
    name: str = "Strategy",
    rf_daily: pd.Series | float = 0.0,
) -> dict:
    """Compute annualized portfolio return, excess risk-adjusted Sharpe/Sortino, drawdown, and turnover metrics."""
    r = daily_simple_returns.dropna()
    n = len(r)
    if n == 0:
        return {"strategy": name}

    equity = (1.0 + r).cumprod()
    total_return = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (TRADING_DAYS_PER_YEAR / n) - 1.0) if equity.iloc[-1] > 0 else -1.0

    rf_al = rf_daily.reindex(r.index).fillna(0.0) if isinstance(rf_daily, pd.Series) else float(rf_daily)
    excess = r - rf_al
    ann_vol = float(r.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    ex_vol = float(excess.std(ddof=1) * np.sqrt(TRADING_DAYS_PER_YEAR))
    ex_mean_ann = float(excess.mean() * TRADING_DAYS_PER_YEAR)
    sharpe = ex_mean_ann / ex_vol if ex_vol > 1e-10 else 0.0

    downside = excess[excess < 0]
    down_vol = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(TRADING_DAYS_PER_YEAR)) if len(downside) > 0 else 0.0
    sortino = ex_mean_ann / down_vol if down_vol > 1e-10 else 0.0

    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    max_dd = float(drawdown.min())
    calmar = cagr / abs(max_dd) if abs(max_dd) > 1e-10 else 0.0

    active_days = r[np.abs(r) > 1e-10]
    win_rate = float((active_days > 0).mean() * 100.0) if len(active_days) > 0 else 0.0
    gross_gains = float(r[r > 0].sum())
    gross_losses = float(abs(r[r < 0].sum()))
    profit_factor = gross_gains / gross_losses if gross_losses > 1e-10 else np.nan

    avg_gross_exposure = 100.0
    avg_daily_turnover = 0.0
    if weights_df is not None:
        avg_gross_exposure = float(weights_df.abs().sum(axis=1).mean() * 100.0)
        w_prev = weights_df.shift(1).fillna(0.0)
        avg_daily_turnover = float((weights_df - w_prev).abs().sum(axis=1).mean() * 100.0)

    return {
        "strategy": name,
        "total_return_pct": total_return * 100.0,
        "cagr_pct": cagr * 100.0,
        "ann_vol_pct": ann_vol * 100.0,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown_pct": max_dd * 100.0,
        "calmar": calmar,
        "active_win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "avg_exposure_pct": avg_gross_exposure,
        "avg_daily_turnover_pct": avg_daily_turnover,
    }
