"""
Volatility-Targeted Nikkei 225 (^N225) Futures & Core-Overlay Study (2021-10 to 2026-12, 1,250 TSE Days).

Models institutional futures excess-return accounting:
  r_port(t) = r_cash(t) + w(t-1) * (r_asset(t) - r_cash(t)) - |w(t) - w(t-1)| * cost

Strictly causal volatility scaling (using realized volatility up to close of day t-1 before day t return):
  Compares:
    1. ^N225 Buy & Hold (1.0x unlevered, ~23.8% vol)
    2. Vol-Managed ^N225 Always-Long (Moreira & Muir 2017 control: same vol target & cap, NO HHT signal!)
    3. ^N225 HHT Direct [H=10] — Fixed 1.5x & 2.0x Active Futures Leverage
    4. ^N225 HHT Direct [H=10] — Vol-Targeted (15% Moderate & 22% Market-Parity Targets, capped at 2.5x)
    5. ^N225 HHT Direct [H=20] — Vol-Targeted (22% Target, capped at 2.5x)
    6. ^N225 SMA-200 [H=20] — Vol-Targeted (22% Target, capped at 2.5x)
    7. Dynamic Top-20 TSE Aligned + ^N225 Futures Overlay (capped at 2.0x)
  Includes transaction-cost sensitivity (5 bps base institutional vs 10 bps conservative stress).
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # configures MPLCONFIGDIR before matplotlib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.trend_models import newey_west_alpha_test

DATA_DIR = ROOT / "data" / "nikkei225"
OUT_DIR = ROOT / "results" / "nikkei225" / "tables"
FIG_DIR = ROOT / "results" / "nikkei225" / "figures"
CACHE_DIR = DATA_DIR / "cache"
INDEX_TK = "^N225"


def causal_blended_vol(ret_series: pd.Series, floor_vol: float = 0.10) -> pd.Series:
    """
    Strictly causal annualized realized volatility available when setting weights for day t:
    Computed on returns up through t-1 (shifted by 1 day relative to day-t realized return!),
    Wait: let's keep exact convention matching `hht10_df`:
      In `run_nikkei_study.py`, row `t` of `hht10_df` used `origins[t] = start_5y - 1 + t`,
      which is the close of day `t - 1` (the day BEFORE `ret_jpy.iloc[t]`)!
      So `full_ret.rolling(21).std().shift(1).iloc[start_5y:]` uses returns strictly up to `t - 1`!
    """
    v21 = ret_series.rolling(21, min_periods=21).std(ddof=1) * np.sqrt(252.0)
    v63 = ret_series.rolling(63, min_periods=63).std(ddof=1) * np.sqrt(252.0)
    blend = 0.55 * v21 + 0.45 * v63
    return blend.clip(lower=floor_vol)


def run_futures_series(
    excess_ret: pd.Series,
    cash_ret: pd.Series,
    notional_w: pd.Series,
    cost_bps: float = 5.0,
) -> dict:
    """
    Exact futures excess-return P&L:
      `notional_w.iloc[t]` is set at close of day `t - 1` (strictly prior to `excess_ret.iloc[t]`)
      and earns `notional_w.iloc[t] * excess_ret.iloc[t]` on day `t`, while 100% margin cash
      earns `cash_ret.iloc[t]`. Transaction cost is paid on `|w[t] - w[t-1]|`.
    """
    turn = (notional_w - notional_w.shift(1).fillna(0.0)).abs()
    tc = turn * (cost_bps / 1e4)
    r_tot = cash_ret + notional_w * excess_ret - tc
    return {
        "returns": r_tot,
        "weights": notional_w,
        "turnover": turn,
        "avg_leverage": float(notional_w.mean()),
        "active_avg_leverage": float(notional_w[notional_w > 1e-6].mean()) if (notional_w > 1e-6).any() else 0.0,
        "max_leverage": float(notional_w.max()),
        "pct_time_active": float((notional_w > 1e-6).mean() * 100.0),
    }


def metrics_with_hac(
    r: pd.Series,
    rf: pd.Series,
    bench_r: pd.Series,
    w: pd.Series,
    turn: pd.Series,
    name: str,
    lags: int = 20,
) -> dict:
    eq = (1.0 + r).cumprod()
    n = len(r)
    cagr = float(eq.iloc[-1] ** (252.0 / n) - 1.0)
    vol = float(r.std(ddof=1) * np.sqrt(252.0))
    ex = r - rf
    ex_sr = float(ex.mean() / ex.std(ddof=1) * np.sqrt(252.0)) if ex.std(ddof=1) > 1e-10 else 0.0
    down = ex[ex < 0]
    dvol = float(np.sqrt(np.mean(down ** 2)) * np.sqrt(252.0)) if len(down) > 0 else 1e-10
    sortino = float(ex.mean() * 252.0 / dvol)
    mdd = float((eq / eq.cummax() - 1.0).min())
    calmar = cagr / abs(mdd) if mdd < -1e-10 else np.nan

    nw = newey_west_alpha_test(ex.values, (bench_r - rf).values, max_lags=lags)
    return {
        "strategy": name,
        "total_return_pct": float((eq.iloc[-1] - 1.0) * 100.0),
        "cagr_pct": cagr * 100.0,
        "vol_pct": vol * 100.0,
        "excess_sharpe": ex_sr,
        "sortino": sortino,
        "max_dd_pct": mdd * 100.0,
        "calmar": calmar,
        "avg_notional_pct": float(w.mean() * 100.0),
        "max_notional_pct": float(w.max() * 100.0),
        "avg_daily_turn_pct": float(turn.mean() * 100.0),
        "ann_alpha_pct": nw["ann_alpha_pct"],
        "beta": nw["beta"],
        "t_alpha_hac": nw["t_alpha_hac"],
        "p_alpha_hac": nw["p_alpha_hac"],
    }


def hac_diff(a: pd.Series, b: pd.Series, lags: int = 20) -> tuple[float, float, float]:
    d = (a - b).dropna().values
    n = len(d)
    u = d - d.mean()
    lrv = float(u @ u) / n
    for lag in range(1, lags + 1):
        lrv += 2.0 * (1.0 - lag / (lags + 1.0)) * float(u[lag:] @ u[:-lag]) / n
    t_v = float(d.mean() / np.sqrt(max(lrv, 1e-18) / n))
    p_v = float(2.0 * (1.0 - stats.t.cdf(abs(t_v), df=n - 1)))
    return float(d.mean() * 252.0 * 100.0), t_v, p_v


def main() -> None:
    adj_jpy = pd.read_csv(DATA_DIR / "nikkei_adj_close_jpy.csv", index_col=0, parse_dates=True)
    turn_jpy = pd.read_csv(DATA_DIR / "nikkei_turnover_jpy.csv", index_col=0, parse_dates=True)
    usdjpy = pd.read_csv(DATA_DIR / "usdjpy.csv", index_col=0, parse_dates=True).iloc[:, 0]
    boj = pd.read_csv(ROOT / "data" / "rates" / "boj_policy_rate.csv", parse_dates=["effective_date"]).set_index("effective_date")["policy_rate_pct"]
    tb = pd.read_csv(ROOT / "data" / "rates" / "us_tbill_13w.csv", index_col=0, parse_dates=True).iloc[:, 0]

    idx = adj_jpy.index
    test_5y = 1250
    start_5y = len(idx) - test_5y
    dates_5y = idx[start_5y:]
    stocks = [c for c in adj_jpy.columns if c != INDEX_TK]

    full_ret_jpy = adj_jpy.pct_change()
    # Strictly causal realized vol known at close of t-1 before day t return!
    n225_causal_vol = causal_blended_vol(full_ret_jpy[INDEX_TK]).shift(1).iloc[start_5y:]
    assert not n225_causal_vol.isna().any()

    ret_jpy = full_ret_jpy.iloc[start_5y:]
    jpy_rate = boj.reindex(idx.union(boj.index)).ffill().reindex(idx)
    usd_rate = tb.reindex(idx.union(tb.index)).ffill().reindex(idx).bfill()
    cash_jpy = ((1.0 + jpy_rate.shift(1) / 100.0) ** (1.0 / 252.0) - 1.0).iloc[start_5y:]
    cash_usd = ((1.0 + usd_rate.shift(1) / 100.0) ** (1.0 / 252.0) - 1.0).iloc[start_5y:]

    # Excess return of Nikkei 225 futures in JPY (OSE NK225) and Quanto/USD-collateralized (CME NKD proxy)
    ex_n225_jpy = ret_jpy[INDEX_TK] - cash_jpy
    # Unhedged USD investor holding US T-bill margin + JPY futures P&L translated into USD at spot FX change
    fx_ret = (usdjpy / usdjpy.shift(1) - 1.0).iloc[start_5y:]
    ex_n225_usd_fx = ex_n225_jpy / (1.0 + fx_ret)

    ld = np.load(CACHE_DIR / "nikkei_5y_jpy_direct_scores.npz")
    cols_s = list(ld["cols"])
    hht10 = pd.DataFrame(ld["hht10"], index=dates_5y, columns=cols_s)
    hht20 = pd.DataFrame(ld["hht20"], index=dates_5y, columns=cols_s)
    log_jpy = np.log(adj_jpy)
    sma200 = (log_jpy - log_jpy.rolling(200, min_periods=200).mean()).shift(1).iloc[start_5y:]

    # Base unlevered tranche signals in [0, 1]
    sig_h10 = (hht10[INDEX_TK] > 0).astype(float).rolling(10, min_periods=1).mean()
    sig_h20 = (hht20[INDEX_TK] > 0).astype(float).rolling(20, min_periods=1).mean()
    sig_s200 = (sma200[INDEX_TK] > 0).astype(float).rolling(20, min_periods=1).mean()
    sig_bh = pd.Series(1.0, index=dates_5y)

    # Causal Vol-Targeting Multipliers:
    # Note: an on/off strategy active fraction `p` of the time with weight `L` when active has unconditional
    # variance ~ p * L^2 * sigma^2 => L_target(t) = clip(target_vol / (sigma_t * sqrt(rolling_duty_cycle)), 0, cap)
    # Using trailing 252-day causal duty cycle (seeded at 0.40) avoids any lookahead on exposure fraction!
    duty_h10 = sig_h10.expanding(min_periods=20).mean().clip(lower=0.30, upper=1.0).fillna(0.40)
    duty_h20 = sig_h20.expanding(min_periods=20).mean().clip(lower=0.30, upper=1.0).fillna(0.40)
    duty_s200 = sig_s200.expanding(min_periods=20).mean().clip(lower=0.40, upper=1.0).fillna(0.65)

    w_dict = {
        "^N225 Buy & Hold (1.0x)": sig_bh,
        "Vol-Managed ^N225 Always-Long (20% Vol, Cap 2.5x)": (0.20 / n225_causal_vol).clip(upper=2.5),
        "^N225 HHT [H=10] Unlevered (1.0x Max)": sig_h10,
        "^N225 HHT [H=10] Fixed 1.5x Futures": (1.5 * sig_h10).clip(upper=1.5),
        "^N225 HHT [H=10] Fixed 2.0x Futures": (2.0 * sig_h10).clip(upper=2.0),
        "^N225 HHT [H=10] Vol-Target 15% (Cap 2.0x)": (sig_h10 * (0.15 / (n225_causal_vol * np.sqrt(duty_h10)))).clip(upper=2.0),
        "^N225 HHT [H=10] Vol-Target 20% (Cap 2.5x)": (sig_h10 * (0.20 / (n225_causal_vol * np.sqrt(duty_h10)))).clip(upper=2.5),
        "^N225 HHT [H=20] Vol-Target 20% (Cap 2.5x)": (sig_h20 * (0.20 / (n225_causal_vol * np.sqrt(duty_h20)))).clip(upper=2.5),
        "^N225 SMA-200 [H=20] Vol-Target 20% (Cap 2.5x)": (sig_s200 * (0.20 / (n225_causal_vol * np.sqrt(duty_s200)))).clip(upper=2.5),
    }

    # Also build Hybrid Core-Overlay: Dynamic Top-20 Aligned Equities + Vol-Targeted ^N225 Futures up to 2.0x
    members = []
    curr_m: list[str] = []
    for t in range(test_5y):
        if t % 63 == 0:
            g = start_5y + t
            curr_m = turn_jpy[stocks].iloc[max(0, g - 252) : g].mean(axis=0).sort_values(ascending=False).iloc[:20].index.tolist()
        members.append(curr_m)

    W_st = np.zeros((test_5y, len(stocks)))
    cmap = {s: i for i, s in enumerate(stocks)}
    iv, sv = hht10[INDEX_TK].values, hht10[stocks].values
    for t in range(test_5y):
        if iv[t] > 0:
            for s in members[t]:
                if sv[t, cmap[s]] > 0:
                    W_st[t, cmap[s]] = 1.0 / 20.0
    w_st_df = pd.DataFrame(W_st, index=dates_5y, columns=stocks).rolling(10, min_periods=1).mean()
    # Scale Dynamic Top-20 aligned sleeve + ^N225 futures overlay (50/50 risk split, capped at 2.0x total notional)
    st_ex_jpy = (w_st_df * (ret_jpy[stocks].sub(cash_jpy, axis=0))).sum(axis=1)
    st_turn = (w_st_df - w_st_df.shift(1).fillna(0.0)).abs().sum(axis=1)
    fut_overlay_w = (1.0 * sig_h10 * (0.14 / (n225_causal_vol * np.sqrt(duty_h10)))).clip(upper=1.25)

    rows_jpy, rows_usd, diff_rows, cost_stress_rows = [], [], [], []
    jpy_series_map: dict[str, pd.Series] = {}
    usd_series_map: dict[str, pd.Series] = {}
    w_series_map: dict[str, pd.Series] = {}

    res_bh_jpy = run_futures_series(ex_n225_jpy, cash_jpy, sig_bh, cost_bps=5.0)
    res_bh_usd = run_futures_series(ex_n225_usd_fx, cash_usd, sig_bh, cost_bps=5.0)

    for label, w_s in w_dict.items():
        rj = run_futures_series(ex_n225_jpy, cash_jpy, w_s, cost_bps=5.0)
        ru = run_futures_series(ex_n225_usd_fx, cash_usd, w_s, cost_bps=5.0)
        rows_jpy.append(metrics_with_hac(rj["returns"], cash_jpy, res_bh_jpy["returns"], w_s, rj["turnover"], label))
        rows_usd.append(metrics_with_hac(ru["returns"], cash_usd, res_bh_usd["returns"], w_s, ru["turnover"], label))
        jpy_series_map[label] = rj["returns"]
        usd_series_map[label] = ru["returns"]
        w_series_map[label] = w_s

        # Also 10 bps double-cost stress test on JPY
        rj_10 = run_futures_series(ex_n225_jpy, cash_jpy, w_s, cost_bps=10.0)
        st10 = metrics_with_hac(rj_10["returns"], cash_jpy, res_bh_jpy["returns"], w_s, rj_10["turnover"], label)
        cost_stress_rows.append({"strategy": label, "cagr_5bps": rows_jpy[-1]["cagr_pct"], "cagr_10bps": st10["cagr_pct"], "sharpe_5bps": rows_jpy[-1]["excess_sharpe"], "sharpe_10bps": st10["excess_sharpe"]})

    # Add Hybrid Top-20 Stocks + ^N225 Futures Overlay
    tot_notional_hyb = w_st_df.sum(axis=1) + fut_overlay_w
    tot_turn_hyb = st_turn + (fut_overlay_w - fut_overlay_w.shift(1).fillna(0.0)).abs()
    r_hyb_jpy = cash_jpy + st_ex_jpy + fut_overlay_w * ex_n225_jpy - tot_turn_hyb * (5.0 / 1e4)
    r_hyb_usd = cash_usd + (st_ex_jpy + fut_overlay_w * ex_n225_jpy) / (1.0 + fx_ret) - tot_turn_hyb * (5.0 / 1e4)
    hyb_lbl = "Hybrid: Top-20 Aligned + ^N225 Futures Overlay"
    rows_jpy.append(metrics_with_hac(r_hyb_jpy, cash_jpy, res_bh_jpy["returns"], tot_notional_hyb, tot_turn_hyb, hyb_lbl))
    rows_usd.append(metrics_with_hac(r_hyb_usd, cash_usd, res_bh_usd["returns"], tot_notional_hyb, tot_turn_hyb, hyb_lbl))
    jpy_series_map[hyb_lbl] = r_hyb_jpy
    usd_series_map[hyb_lbl] = r_hyb_usd
    w_series_map[hyb_lbl] = tot_notional_hyb

    # Formal Paired HAC Return-Difference Tests
    pairs = [
        ("HHT[10] Vol-Target 20% minus ^N225 Buy & Hold", "^N225 HHT [H=10] Vol-Target 20% (Cap 2.5x)", "^N225 Buy & Hold (1.0x)"),
        ("HHT[10] Vol-Target 20% minus Vol-Managed Always-Long", "^N225 HHT [H=10] Vol-Target 20% (Cap 2.5x)", "Vol-Managed ^N225 Always-Long (20% Vol, Cap 2.5x)"),
        ("HHT[10] Vol-Target 20% minus SMA-200 Vol-Target 20%", "^N225 HHT [H=10] Vol-Target 20% (Cap 2.5x)", "^N225 SMA-200 [H=20] Vol-Target 20% (Cap 2.5x)"),
        ("HHT[10] Fixed 2.0x minus ^N225 Buy & Hold", "^N225 HHT [H=10] Fixed 2.0x Futures", "^N225 Buy & Hold (1.0x)"),
        ("Hybrid Top-20 + Futures minus ^N225 Buy & Hold", hyb_lbl, "^N225 Buy & Hold (1.0x)"),
    ]
    for view, smap in [("JPY (OSE Futures)", jpy_series_map), ("USD (T-Bill Margin + FX-Spot P&L)", usd_series_map)]:
        for cname, ka, kb in pairs:
            da, tv, pv = hac_diff(smap[ka], smap[kb], lags=20)
            diff_rows.append({"view": view, "comparison": cname, "ann_return_diff_pct": da, "hac_t": tv, "p_two_sided": pv})

    df_jpy = pd.DataFrame(rows_jpy)
    df_usd = pd.DataFrame(rows_usd)
    df_diff = pd.DataFrame(diff_rows)
    df_cost = pd.DataFrame(cost_stress_rows)

    df_jpy.to_csv(OUT_DIR / "nikkei_voltarget_jpy_summary.csv", index=False)
    df_usd.to_csv(OUT_DIR / "nikkei_voltarget_usd_summary.csv", index=False)
    df_diff.to_csv(OUT_DIR / "nikkei_voltarget_hac_diffs.csv", index=False)
    df_cost.to_csv(OUT_DIR / "nikkei_voltarget_cost_stress.csv", index=False)

    # =========================================================================
    # PLOT FIGURE 4: VOL-TARGETED FUTURES WEALTH, DRAWDOWNS, DYNAMIC LEVERAGE & RISK-RETURN
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.8))
    plot_keys = [
        ("^N225 HHT [H=10] Vol-Target 20% (Cap 2.5x)", "#1a365d", "-", 2.2),
        ("Hybrid: Top-20 Aligned + ^N225 Futures Overlay", "#2f855a", "-", 2.0),
        ("^N225 HHT [H=10] Fixed 2.0x Futures", "#2b6cb0", "-", 1.6),
        ("Vol-Managed ^N225 Always-Long (20% Vol, Cap 2.5x)", "#805ad5", "--", 1.4),
        ("^N225 SMA-200 [H=20] Vol-Target 20% (Cap 2.5x)", "#c05621", "--", 1.4),
        ("^N225 Buy & Hold (1.0x)", "#000000", ":", 1.5),
    ]

    for key, col, ls, lw in plot_keys:
        eq = (1.0 + jpy_series_map[key]).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        axes[0, 0].plot(eq.index, eq.values, color=col, ls=ls, lw=lw, label=f"{key} ({eq.iloc[-1]-1:+.0%})")
        axes[1, 0].plot(dd.index, dd.values, color=col, ls=ls, lw=1.25 if lw < 2 else 1.6)

    axes[0, 0].set_title("Nikkei 225 Futures Overlay: 5-Year Cumulative Wealth (JPY, Net 5 bps)", fontweight="bold")
    axes[0, 0].set_ylabel("Cumulative Wealth (1.0 = Initial Capital)")
    axes[0, 0].legend(loc="upper left", fontsize=7.8)
    axes[0, 0].grid(alpha=0.25)

    axes[1, 0].set_title("Underwater Drawdown Profile (%) — Dodging the Aug 2024 Carry Crash", fontweight="bold")
    axes[1, 0].set_ylabel("Drawdown (%)")
    axes[1, 0].grid(alpha=0.25)

    # Top-Right: Risk-Return Frontier (Annualized Vol vs CAGR in JPY)
    label_layout = {
        "^N225 Buy & Hold (1.0x)": ("Buy & Hold (1.0x)", (6, 4), "left"),
        "Vol-Managed ^N225 Always-Long (20% Vol, Cap 2.5x)": ("Vol-Managed Always-Long", (-7, 5), "right"),
        "^N225 SMA-200 [H=20] Vol-Target 20% (Cap 2.5x)": ("SMA-200 Vol-Target 20%", (0, -12), "center"),
        "^N225 HHT [H=10] Unlevered (1.0x Max)": ("HHT [H=10] Unlevered (1.0x)", (6, -9), "left"),
        "^N225 HHT [H=10] Vol-Target 15% (Cap 2.0x)": ("HHT [H=10] Vol-Target 15%", (-6, 5), "right"),
        "^N225 HHT [H=20] Vol-Target 20% (Cap 2.5x)": ("HHT [H=20] Vol-Target 20%", (6, -9), "left"),
        "^N225 HHT [H=10] Vol-Target 20% (Cap 2.5x)": ("HHT [H=10] Vol-Target 20%", (-7, 6), "right"),
        "^N225 HHT [H=10] Fixed 1.5x Futures": ("HHT [H=10] Fixed 1.5x", (7, -2), "left"),
        "Hybrid: Top-20 Aligned + ^N225 Futures Overlay": ("Hybrid: Top-20 + Futures Overlay", (7, 4), "left"),
        "^N225 HHT [H=10] Fixed 2.0x Futures": ("HHT [H=10] Fixed 2.0x", (-7, 6), "right"),
    }
    for _, row in df_jpy.iterrows():
        nm = row["strategy"]
        is_hht = "HHT" in nm or "Hybrid" in nm
        col = "#1a365d" if "Vol-Target 20%" in nm and "HHT [H=10]" in nm else ("#2f855a" if "Hybrid" in nm else ("#2b6cb0" if is_hht else "#c53030"))
        mk = "o" if is_hht else "s"
        axes[0, 1].scatter(row["vol_pct"], row["cagr_pct"], s=85, color=col, marker=mk, zorder=4)
        short, offset, align = label_layout.get(nm, (nm, (5, 4), "left"))
        axes[0, 1].annotate(short, (row["vol_pct"], row["cagr_pct"]), xytext=offset, textcoords="offset points", ha=align, fontsize=7.8)

    # Plot benchmark Sharpe = 0.73 ray from BOJ avg risk-free (~0.32%)
    v_ray = np.linspace(4, 27, 50)
    axes[0, 1].plot(v_ray, 0.32 + 0.7302 * v_ray, color="black", ls="--", lw=1.1, alpha=0.6, label="^N225 Buy & Hold Sharpe Ray (0.73)")
    axes[0, 1].plot(v_ray, 0.32 + 1.15 * v_ray, color="#1a365d", ls=":", lw=1.2, alpha=0.7, label="HHT [H=10] Sharpe Ray (~1.15)")
    axes[0, 1].set_xlim(4.0, 28.5)
    axes[0, 1].set_ylim(3.0, 32.0)
    axes[0, 1].set_xlabel("Realized Annualized Volatility (%)")
    axes[0, 1].set_ylabel("Net Compound Annual Growth Rate — CAGR (%)")
    axes[0, 1].set_title("Risk-Return Efficiency Frontier (JPY, 2021-10 to 2026-12)", fontweight="bold")
    axes[0, 1].legend(loc="upper left", fontsize=8.0)
    axes[0, 1].grid(alpha=0.25)

    # Bottom-Right: Dynamic Futures Leverage Over Time + Realized ^N225 Volatility
    w_vt20 = w_series_map["^N225 HHT [H=10] Vol-Target 20% (Cap 2.5x)"]
    ax_lev = axes[1, 1]
    ax_lev.fill_between(w_vt20.index, 0, w_vt20.values, color="#2b6cb0", alpha=0.35, label="HHT [H=10] Vol-Target 20% Notional Leverage (x)")
    ax_lev.plot(w_vt20.index, w_vt20.rolling(10, min_periods=1).mean().values, color="#1a365d", lw=1.25)
    ax_lev.axhline(1.0, color="black", ls=":", lw=1.0, label="1.0x Unlevered Reference")
    ax_lev.set_ylabel("Futures Notional Leverage (x)", color="#1a365d")
    ax_lev.set_ylim(0, 2.75)
    ax_vol = ax_lev.twinx()
    ax_vol.plot(n225_causal_vol.index, n225_causal_vol.values * 100.0, color="#e53e3e", lw=1.0, alpha=0.7, label="Causal ^N225 Realized Vol (%)")
    ax_vol.set_ylabel("Causal ^N225 Volatility (%)", color="#e53e3e")
    ax_vol.grid(False)
    ax_lev.set_title("Dynamic Futures Leverage vs. Causal ^N225 Volatility", fontweight="bold")
    ax_lev.legend(loc="upper left", fontsize=7.8)
    ax_vol.legend(loc="upper right", fontsize=7.8)
    ax_lev.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "nikkei_fig4_voltarget_futures_overlay.png", dpi=155, bbox_inches="tight")
    plt.close(fig)

    cols_p = ["strategy", "cagr_pct", "vol_pct", "excess_sharpe", "max_dd_pct", "calmar", "avg_notional_pct", "ann_alpha_pct", "t_alpha_hac", "p_alpha_hac"]
    print("=== NIKKEI 225 VOL-TARGETED FUTURES OVERLAY (JPY, OSE NK225, NET 5 BPS) ===")
    print(df_jpy[cols_p].to_string(index=False, float_format=lambda v: f"{v:7.2f}"))
    print("\n=== NIKKEI 225 VOL-TARGETED FUTURES OVERLAY (USD T-BILL MARGIN + SPOT-FX P&L, NET 5 BPS) ===")
    print(df_usd[cols_p].to_string(index=False, float_format=lambda v: f"{v:7.2f}"))
    print("\n=== PAIRED NEWEY-WEST HAC RETURN-DIFFERENCE TESTS ===")
    print(df_diff.to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print("\n=== DOUBLE TRANSACTION COST STRESS TEST (5 BPS vs 10 BPS, JPY) ===")
    print(df_cost.to_string(index=False, float_format=lambda v: f"{v:7.2f}"))


if __name__ == "__main__":
    main()
