"""
Cash-aware risk-filter study: does the HHT trend filter beat a plain 200-day moving average?

Every timing strategy here is long-only and partly in cash. Earlier backtests assumed cash
earned 0%, which badly understates timing strategies in Turkey (policy rate 8.5%-50% over
2021-2026). This study:

  1. Pays interest on the uninvested fraction of the portfolio:
       - TRY investor: CBRT one-week repo rate (TLREF / money-market proxy, gross of fund fees)
       - USD investor: US 13-week T-bill yield (^IRX)
  2. Benchmarks HHT Direct Phase [H=20] against the classic 200-day simple moving average
     filter, using the *same* signal prices (USD-deflated), the *same* dynamic quarterly
     Top-N liquidity universe, the *same* 20-day tranche execution, and the *same* 10 bps cost.
  3. Reports Sharpe on returns in excess of the local cash rate, and tests the daily return
     difference (HHT - SMA) with Newey-West HAC standard errors.

Signals at row t use prices up to the previous close only (strictly causal).
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401  (sets MPLCONFIGDIR)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.trend_models import newey_west_alpha_test

TEST_DAYS = 1250
H = 20
COST_BPS = 10.0
SMA_WINDOW = 200
N_GRID = [5, 10, 20, 41]
REBALANCE_EVERY = 63


# ----------------------------------------------------------------------------- data

def load_inputs() -> dict:
    adj_try = pd.read_csv(ROOT / "data/bist100/expanded_adj_close.csv", index_col=0, parse_dates=True)
    turnover = pd.read_csv(ROOT / "data/bist100/expanded_turnover_try.csv", index_col=0, parse_dates=True)
    fx = pd.read_csv(ROOT / "data/bist100/usdtry.csv", index_col=0, parse_dates=True).iloc[:, 0]
    adj_usd = adj_try.div(fx, axis=0)
    idx = adj_try.index
    test_start = len(idx) - TEST_DAYS
    test_dates = idx[test_start:]

    # Cached causal HHT Direct Phase scores (USD-deflated) from 03_run_expanded_breadth.py
    d = np.load(ROOT / "data/bist100/expanded_usd_direct_scores.npz")
    hht20 = pd.DataFrame(d["hht20"], index=test_dates, columns=list(d["cols"]))

    # Causal SMA-200 score on USD-deflated log prices: use data through the previous close
    logp = np.log(adj_usd)
    sma_full = logp - logp.rolling(SMA_WINDOW, min_periods=SMA_WINDOW).mean()
    sma = sma_full.shift(1).iloc[test_start:]

    # Cash rates -> daily simple returns on the test calendar
    cbrt = pd.read_csv(ROOT / "data/rates/cbrt_policy_rate.csv", parse_dates=["effective_date"])
    cbrt_s = cbrt.set_index("effective_date")["policy_rate_pct"]
    try_rate = cbrt_s.reindex(idx.union(cbrt_s.index)).ffill().reindex(idx)
    tb = pd.read_csv(ROOT / "data/rates/us_tbill_13w.csv", index_col=0, parse_dates=True).iloc[:, 0]
    usd_rate = tb.reindex(idx.union(tb.index)).ffill().reindex(idx).bfill()
    # Rate set at the previous close accrues over day t
    cash_try = ((1 + try_rate.shift(1) / 100.0) ** (1 / 252) - 1).iloc[test_start:]
    cash_usd = ((1 + usd_rate.shift(1) / 100.0) ** (1 / 252) - 1).iloc[test_start:]

    return {
        "ret_try": adj_try.pct_change().iloc[test_start:],
        "ret_usd": adj_usd.pct_change().iloc[test_start:],
        "fx_ret": (fx / fx.shift(1) - 1).iloc[test_start:],
        "turnover": turnover,
        "hht20": hht20,
        "sma": sma,
        "cash_try": cash_try,
        "cash_usd": cash_usd,
        "test_start": test_start,
        "test_dates": test_dates,
        "stocks": [c for c in adj_try.columns if c != "XU100.IS"],
    }


# ----------------------------------------------------------------------------- portfolio construction

def dynamic_universe(turnover: pd.DataFrame, stocks: list[str], test_start: int, T: int, n: int) -> list[list[str]]:
    """Top-n by trailing 252d TRY turnover, re-ranked every quarter using only past data."""
    members, current = [], []
    for t in range(T):
        if t % REBALANCE_EVERY == 0:
            g = test_start + t
            hist = turnover[stocks].iloc[max(0, g - 252):g].mean(axis=0)
            current = hist.sort_values(ascending=False).iloc[:n].index.tolist()
        members.append(current)
    return members


def build_raw_weights(
    scores: pd.DataFrame,
    members: list[list[str]],
    stocks: list[str],
    mode: str,
) -> pd.DataFrame:
    """
    mode:
      "buy_hold"     - equal weight in every member stock, always invested
      "index_filter" - equal weight in all members when XU100 score > 0, else 100% cash
      "aligned"      - member stock held only when XU100 score > 0 AND stock score > 0
    """
    T = len(members)
    w = pd.DataFrame(0.0, index=scores.index, columns=stocks)
    col = {s: i for i, s in enumerate(stocks)}
    W = w.values
    idx_s = scores["XU100.IS"].values if mode != "buy_hold" else None
    s_vals = scores[stocks].values if mode == "aligned" else None
    for t in range(T):
        m = members[t]
        sw = 1.0 / len(m)
        if mode == "buy_hold":
            for s in m:
                W[t, col[s]] = sw
        elif mode == "index_filter":
            if idx_s[t] > 0:
                for s in m:
                    W[t, col[s]] = sw
        elif mode == "aligned":
            if idx_s[t] > 0:
                for s in m:
                    if s_vals[t, col[s]] > 0:
                        W[t, col[s]] = sw
    return pd.DataFrame(W, index=scores.index, columns=stocks)


def run_portfolio(raw_w: pd.DataFrame, horizon: int, data: dict) -> dict:
    """Overlapping `horizon`-day tranches; uninvested capital earns local cash rate."""
    w = raw_w.rolling(horizon, min_periods=1).mean() if horizon > 1 else raw_w
    turnover = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1)
    cost = turnover * COST_BPS / 1e4
    cash_w = (1.0 - w.sum(axis=1)).clip(lower=0.0)

    r_try = (w * data["ret_try"][w.columns]).sum(axis=1) + cash_w * data["cash_try"] - cost
    r_usd = (w * data["ret_usd"][w.columns]).sum(axis=1) + cash_w * data["cash_usd"] - cost
    # TRY investor's wealth (TRY cash) translated into USD
    r_try_in_usd = (1 + r_try) / (1 + data["fx_ret"]) - 1
    return {
        "TRY": r_try,
        "USD": r_usd,
        "TRY-cash in USD": r_try_in_usd,
        "exposure": w.sum(axis=1).mean(),
        "turnover": turnover.mean(),
    }


# ----------------------------------------------------------------------------- statistics

def perf(r: pd.Series, rf: pd.Series) -> dict:
    r = r.dropna()
    rf = rf.reindex(r.index).fillna(0.0)
    eq = (1 + r).cumprod()
    n = len(r)
    cagr = eq.iloc[-1] ** (252 / n) - 1
    ex = r - rf
    sharpe = ex.mean() / ex.std(ddof=1) * np.sqrt(252) if ex.std() > 0 else 0.0
    mdd = (eq / eq.cummax() - 1).min()
    return {
        "cagr_pct": cagr * 100,
        "vol_pct": r.std(ddof=1) * np.sqrt(252) * 100,
        "excess_sharpe": sharpe,
        "max_dd_pct": mdd * 100,
        "calmar": cagr / abs(mdd) if mdd < 0 else np.nan,
        "total_return_pct": (eq.iloc[-1] - 1) * 100,
    }


def hac_diff_test(a: pd.Series, b: pd.Series, lags: int) -> tuple[float, float, float]:
    """Newey-West (Bartlett) t-test on mean daily return difference a - b.
    Returns (annualized mean difference %, HAC t-stat, two-sided p)."""
    diff = (a - b).dropna().values
    n = len(diff)
    u = diff - diff.mean()
    lrv = float(u @ u) / n
    for lag in range(1, lags + 1):
        lrv += 2.0 * (1.0 - lag / (lags + 1.0)) * float(u[lag:] @ u[:-lag]) / n
    t = diff.mean() / np.sqrt(max(lrv, 1e-18) / n)
    p = 2.0 * (1.0 - stats.t.cdf(abs(t), df=n - 1))
    return diff.mean() * 252 * 100, t, p


# ----------------------------------------------------------------------------- main

def main() -> None:
    data = load_inputs()
    stocks, T = data["stocks"], TEST_DAYS
    rf_map = {"TRY": data["cash_try"], "USD": data["cash_usd"], "TRY-cash in USD": data["cash_usd"]}

    # Fully causal SMA requires 200 days of history before each signal; verify no NaNs leak in
    assert not data["sma"].isna().any().any(), "SMA warm-up overlaps test window"

    rows, diff_rows, curves = [], [], {}

    # Universe-independent references
    cash_only = {"TRY": data["cash_try"], "USD": data["cash_usd"],
                 "TRY-cash in USD": (1 + data["cash_try"]) / (1 + data["fx_ret"]) - 1}
    bist = {"TRY": data["ret_try"]["XU100.IS"], "USD": data["ret_usd"]["XU100.IS"],
            "TRY-cash in USD": data["ret_usd"]["XU100.IS"]}
    for view in rf_map:
        rows.append({"view": view, "top_n": 0, "strategy": "100% Cash", "exposure_pct": 0.0,
                     "turnover_pct": 0.0, **perf(cash_only[view], rf_map[view])})
        rows.append({"view": view, "top_n": 0, "strategy": "BIST 100 Buy & Hold", "exposure_pct": 100.0,
                     "turnover_pct": 0.0, **perf(bist[view], rf_map[view])})

    specs = [
        ("Top-N Buy & Hold", data["hht20"], "buy_hold", 1),
        ("HHT Index Filter [H=20]", data["hht20"], "index_filter", H),
        ("SMA-200 Index Filter [H=20]", data["sma"], "index_filter", H),
        ("SMA-200 Index Filter (daily)", data["sma"], "index_filter", 1),
        ("HHT Aligned [H=20]", data["hht20"], "aligned", H),
        ("SMA-200 Aligned [H=20]", data["sma"], "aligned", H),
    ]

    for n in N_GRID:
        members = dynamic_universe(data["turnover"], stocks, data["test_start"], T, n)
        results = {}
        for name, scores, mode, h in specs:
            raw = build_raw_weights(scores, members, stocks, mode)
            results[name] = run_portfolio(raw, h, data)
            for view in rf_map:
                rows.append({
                    "view": view, "top_n": n, "strategy": name,
                    "exposure_pct": results[name]["exposure"] * 100,
                    "turnover_pct": results[name]["turnover"] * 100,
                    **perf(results[name][view], rf_map[view]),
                })
            if n == 10:
                curves[name] = results[name]

        for view in rf_map:
            for a, b in [
                ("HHT Aligned [H=20]", "SMA-200 Aligned [H=20]"),
                ("HHT Index Filter [H=20]", "SMA-200 Index Filter [H=20]"),
                ("HHT Aligned [H=20]", "Top-N Buy & Hold"),
            ]:
                d_ann, t, p = hac_diff_test(results[a][view], results[b][view], lags=H)
                diff_rows.append({"view": view, "top_n": n, "comparison": f"{a} minus {b}",
                                  "ann_return_diff_pct": d_ann, "hac_t": t, "p_two_sided": p})

    perf_df = pd.DataFrame(rows)
    diff_df = pd.DataFrame(diff_rows)
    out = ROOT / "results" / "bist100" / "tables"
    fig_out = ROOT / "results" / "bist100" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig_out.mkdir(parents=True, exist_ok=True)
    perf_df.to_csv(out / "cash_aware_filter_stats.csv", index=False)
    diff_df.to_csv(out / "cash_aware_filter_diff_tests.csv", index=False)

    # ------------------------------------------------------------------ figure
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.6))
    order = ["HHT Aligned [H=20]", "SMA-200 Aligned [H=20]", "HHT Index Filter [H=20]",
             "SMA-200 Index Filter [H=20]", "Top-N Buy & Hold"]
    colors = ["#1a365d", "#c05621", "#2b6cb0", "#dd6b20", "#a0aec0"]
    for ax, view in zip(axes, ["TRY", "USD", "TRY-cash in USD"]):
        for name, c in zip(order, colors):
            eq = (1 + curves[name][view]).cumprod()
            ls = "--" if "SMA" in name else ("-" if "HHT" in name else ":")
            ax.plot(eq.index, eq.values, color=c, ls=ls, lw=1.6, label=f"{name} ({eq.iloc[-1]:.2f}x)")
        eq_c = (1 + cash_only[view]).cumprod()
        ax.plot(eq_c.index, eq_c.values, color="#2f855a", lw=1.2, label=f"100% Cash ({eq_c.iloc[-1]:.2f}x)")
        eq_b = (1 + bist[view]).cumprod()
        ax.plot(eq_b.index, eq_b.values, color="black", lw=1.0, ls="--", label=f"BIST 100 B&H ({eq_b.iloc[-1]:.2f}x)")
        if view == "TRY":
            ax.set_yscale("log")
        ax.set_title(f"Dynamic Top-10, {view} (cash earns interest)", fontweight="bold")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(fig_out / "fig9_cash_aware_hht_vs_sma.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------ console summary
    pd.set_option("display.width", 220)
    show = ["strategy", "cagr_pct", "vol_pct", "excess_sharpe", "max_dd_pct", "calmar", "exposure_pct"]
    for view in rf_map:
        print(f"\n=== {view} view | Dynamic Top-10 | cash earns interest | net of 10 bps ===")
        sub = perf_df[(perf_df.view == view) & (perf_df.top_n.isin([0, 10]))]
        print(sub[show].to_string(index=False, float_format=lambda v: f"{v:8.2f}"))
    print("\n=== HAC tests on daily return differences (lags = 20) ===")
    print(diff_df.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))


if __name__ == "__main__":
    main()
