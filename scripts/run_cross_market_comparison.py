"""
Generate Unified 4-Market Synthesis Tables & Flagship Comparison Figure across:
  1. Turkey  — BIST 100 (XU100.IS + 41 Liquid BIST Stocks, Real USD)
  2. Japan   — Nikkei 225 (^N225 + 32 Liquid TSE Stocks, JPY & OSE Futures)
  3. USA     — S&P 500 (^GSPC + 32 Liquid NYSE/NASDAQ Stocks, USD & CME ES Futures)
  4. Germany — DAX 40 (^GDAXI + 32 Liquid Frankfurt XETRA Stocks, EUR & Eurex FDAX Futures)
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src.market_study import cash_perf_summary, hac_mean_diff_test, non_overlapping_pt_z
from src.trend_models import newey_west_alpha_test


def _compute_bist_unified_metrics() -> dict:
    """Compute exact apples-to-apples standalone XU100.IS & 41-stock non-overlapping timing in Real USD."""
    adj_try = pd.read_csv(ROOT / "data" / "bist100" / "expanded_adj_close.csv", index_col=0, parse_dates=True)
    usdtry = pd.read_csv(ROOT / "data" / "bist100" / "usdtry.csv", index_col=0, parse_dates=True).iloc[:, 0]
    tb = pd.read_csv(ROOT / "data" / "rates" / "us_tbill_13w.csv", index_col=0, parse_dates=True).iloc[:, 0]

    idx = adj_try.index
    fx = usdtry.reindex(idx).ffill().bfill()
    adj_usd = adj_try.div(fx, axis=0)
    log_usd = np.log(adj_usd)

    ld = np.load(ROOT / "data" / "bist100" / "expanded_usd_direct_scores.npz")
    cols = list(ld["cols"])
    test_5y = ld["hht10"].shape[0]
    start_5y = len(idx) - test_5y
    dates_5y = idx[start_5y:]

    hht10 = pd.DataFrame(ld["hht10"], index=dates_5y, columns=cols)
    hht20 = pd.DataFrame(ld["hht20"], index=dates_5y, columns=cols)
    pln10 = pd.DataFrame(ld["pln10"], index=dates_5y, columns=cols)
    pln20 = pd.DataFrame(ld["pln20"], index=dates_5y, columns=cols)

    stocks = [c for c in cols if c != "XU100.IS"]
    origs = np.arange(start_5y - 1, len(idx) - 1)
    v10, v20 = test_5y - 10, test_5y - 20
    z10_h, z20_h, z20_p = [], [], []
    for tk in stocks:
        arr = log_usd[tk].values
        f10 = np.array([arr[min(len(arr) - 1, o + 10)] - arr[o] for o in origs])[:v10]
        f20 = np.array([arr[min(len(arr) - 1, o + 20)] - arr[o] for o in origs])[:v20]
        z10_h.append(non_overlapping_pt_z(f10, hht10[tk].values[:v10], 10)[1])
        z20_h.append(non_overlapping_pt_z(f20, hht20[tk].values[:v20], 20)[1])
        z20_p.append(non_overlapping_pt_z(f20, pln20[tk].values[:v20], 20)[1])

    z10_h = np.array(z10_h)
    z20_h = np.array(z20_h)
    z20_p = np.array(z20_p)
    t_pt10, p_pt10 = stats.ttest_1samp(z10_h, 0.0)
    t_pt20, p_pt20 = stats.ttest_1samp(z20_h, 0.0)
    t_vsp, p_vsp = stats.ttest_rel(z20_h, z20_p)

    # Standalone XU100.IS (Real USD, 10 bps BIST cost, 13w US T-bill cash)
    tb_al = tb.reindex(idx.union(tb.index)).ffill().reindex(idx).bfill()
    cash_usd = ((1.0 + tb_al.shift(1).bfill() / 100.0) ** (1.0 / 252.0) - 1.0).iloc[start_5y:]
    ret_idx_usd = adj_usd["XU100.IS"].pct_change().iloc[start_5y:]

    w_h10 = (hht10["XU100.IS"] > 0).astype(float).rolling(10, min_periods=1).mean()
    turn_h10 = (w_h10 - w_h10.shift(1).fillna(0.0)).abs()
    r_h10 = w_h10 * ret_idx_usd + (1.0 - w_h10) * cash_usd - turn_h10 * (10.0 / 1e4)

    r_bh = ret_idx_usd.copy()
    r_bh.iloc[0] -= 10.0 / 1e4
    w_stat = float(w_h10.mean())
    r_stat = w_stat * ret_idx_usd + (1.0 - w_stat) * cash_usd

    sma200_s = (log_usd["XU100.IS"] - log_usd["XU100.IS"].rolling(200, min_periods=200).mean()).shift(1).iloc[start_5y:]
    w_s200 = (sma200_s > 0).astype(float).rolling(20, min_periods=1).mean()
    r_s200 = w_s200 * ret_idx_usd + (1.0 - w_s200) * cash_usd - (w_s200 - w_s200.shift(1).fillna(0.0)).abs() * (10.0 / 1e4)

    st_bh = cash_perf_summary(r_bh, cash_usd)
    st_h10 = cash_perf_summary(r_h10, cash_usd)
    st_s200 = cash_perf_summary(r_s200, cash_usd)
    nw = newey_west_alpha_test((r_h10 - cash_usd).values, (r_bh - cash_usd).values, max_lags=20)
    da_st, t_st, p_st = hac_mean_diff_test(r_h10, r_stat, lags=20)

    return {
        "market": "Turkey (BIST 100)",
        "index_ticker": "XU100.IS",
        "ccy": "USD (Real)",
        "n_stocks": len(stocks),
        "cost_bps": 10.0,
        "pt_z_h10_mean": float(z10_h.mean()),
        "pt_z_h10_t": float(t_pt10),
        "pt_z_h10_p": float(p_pt10),
        "pt_z_h20_mean": float(z20_h.mean()),
        "pt_z_h20_t": float(t_pt20),
        "pt_z_h20_p": float(p_pt20),
        "plain_z_h20_mean": float(z20_p.mean()),
        "hht_vs_plain_h20_t": float(t_vsp),
        "hht_vs_plain_h20_p": float(p_vsp),
        "idx_bh_cagr_pct": st_bh["cagr_pct"],
        "idx_bh_sharpe": st_bh["excess_sharpe"],
        "idx_bh_maxdd_pct": st_bh["max_dd_pct"],
        "idx_sma200_sharpe": st_s200["excess_sharpe"],
        "idx_hht10_cagr_pct": st_h10["cagr_pct"],
        "idx_hht10_vol_pct": st_h10["vol_pct"],
        "idx_hht10_sharpe": st_h10["excess_sharpe"],
        "idx_hht10_maxdd_pct": st_h10["max_dd_pct"],
        "idx_hht10_alpha_pct": nw["ann_alpha_pct"],
        "idx_hht10_alpha_t": nw["t_alpha_hac"],
        "idx_hht10_alpha_p": nw["p_alpha_hac"],
        "diff_vs_static_mix_pct": da_st,
        "diff_vs_static_mix_t": t_st,
        "diff_vs_static_mix_p": p_st,
        "r_h10": r_h10,
        "r_bh": r_bh,
    }


def _load_developed_market_metrics(slug: str, label: str, idx_tk: str, ccy: str) -> tuple[dict, pd.DataFrame]:
    tdir = ROOT / "results" / slug / "tables"
    prefix = "nikkei" if slug == "nikkei225" else slug

    pt = pd.read_csv(tdir / f"{prefix}_5y_nonoverlap_timing.csv")
    s5 = pd.read_csv(tdir / f"{prefix}_5y_cash_aware_summary.csv")
    d5 = pd.read_csv(tdir / f"{prefix}_5y_hac_diff_tests.csv")
    fut_file = tdir / ("nikkei_voltarget_jpy_summary.csv" if slug == "nikkei225" else f"{slug}_voltarget_futures_summary.csv")
    fut = pd.read_csv(fut_file)

    st_pt = pt[pt["ticker"] != idx_tk]
    z10 = st_pt["hht_nonoverlap_z_h10"].values
    z20 = st_pt["hht_nonoverlap_z_h20"].values
    p20 = st_pt["plain_nonoverlap_z_h20"].values
    t10, pv10 = stats.ttest_1samp(z10, 0.0)
    t20, pv20 = stats.ttest_1samp(z20, 0.0)
    tvp, pvvp = stats.ttest_rel(z20, p20)

    s_idx = s5[(s5["view"] == ccy) & (s5["top_n"] == 1)]
    r_bh = s_idx[s_idx["strategy"].str.contains("Buy & Hold")].iloc[0]
    r_h10 = s_idx[s_idx["strategy"].str.contains(r"HHT Direct \[H=10\]")].iloc[0]
    r_s200 = s_idx[s_idx["strategy"].str.contains(r"SMA-200 \[H=20\]")].iloc[0]

    # Ensure exact H=10 Static Mix paired diff across all 4 markets (Nikkei CSV had HHT[20]; compute exact HHT[10] for Nikkei)
    d_sub = d5[(d5["view"] == ccy) & (d5["top_n"] == 1) & (d5["comparison"].str.contains(r"HHT\[10\] minus Static Mix"))]
    if len(d_sub) > 0:
        da_st = float(d_sub["ann_diff_pct"].iloc[0])
        t_st = float(d_sub["hac_t"].iloc[0])
        p_st = float(d_sub["p_two_sided"].iloc[0])
    else:
        adj_n = pd.read_csv(ROOT / "data" / "nikkei225" / "nikkei_adj_close_jpy.csv", index_col=0, parse_dates=True)
        boj = pd.read_csv(ROOT / "data" / "rates" / "boj_policy_rate.csv", parse_dates=["effective_date"]).set_index("effective_date")["policy_rate_pct"]
        ld_n = np.load(ROOT / "data" / "nikkei225" / "cache" / "nikkei_5y_jpy_direct_scores.npz")
        t5 = ld_n["hht10"].shape[0]
        s5_i = len(adj_n) - t5
        idx_n = adj_n.index
        rf_n = ((1.0 + boj.reindex(idx_n.union(boj.index)).ffill().reindex(idx_n).shift(1).bfill() / 100.0) ** (1.0 / 252.0) - 1.0).iloc[s5_i:]
        ret_n = adj_n["^N225"].pct_change().iloc[s5_i:]
        h10_n = pd.Series(ld_n["hht10"][:, list(ld_n["cols"]).index("^N225")], index=idx_n[s5_i:])
        w_n = (h10_n > 0).astype(float).rolling(10, min_periods=1).mean()
        r_h10_n = w_n * ret_n + (1.0 - w_n) * rf_n - (w_n - w_n.shift(1).fillna(0.0)).abs() * (5.0 / 1e4)
        wm = float(w_n.mean())
        r_st_n = wm * ret_n + (1.0 - wm) * rf_n
        da_st, t_st, p_st = hac_mean_diff_test(r_h10_n, r_st_n, lags=20)

    alpha_col = "ann_alpha_vs_n225_pct" if "ann_alpha_vs_n225_pct" in r_h10.index else "ann_alpha_vs_idx_pct"

    row = {
        "market": label,
        "index_ticker": idx_tk,
        "ccy": ccy,
        "n_stocks": len(st_pt),
        "cost_bps": 5.0,
        "pt_z_h10_mean": float(z10.mean()),
        "pt_z_h10_t": float(t10),
        "pt_z_h10_p": float(pv10),
        "pt_z_h20_mean": float(z20.mean()),
        "pt_z_h20_t": float(t20),
        "pt_z_h20_p": float(pv20),
        "plain_z_h20_mean": float(p20.mean()),
        "hht_vs_plain_h20_t": float(tvp),
        "hht_vs_plain_h20_p": float(pvvp),
        "idx_bh_cagr_pct": float(r_bh["cagr_pct"]),
        "idx_bh_sharpe": float(r_bh["excess_sharpe"]),
        "idx_bh_maxdd_pct": float(r_bh["max_dd_pct"]),
        "idx_sma200_sharpe": float(r_s200["excess_sharpe"]),
        "idx_hht10_cagr_pct": float(r_h10["cagr_pct"]),
        "idx_hht10_vol_pct": float(r_h10["vol_pct"]),
        "idx_hht10_sharpe": float(r_h10["excess_sharpe"]),
        "idx_hht10_maxdd_pct": float(r_h10["max_dd_pct"]),
        "idx_hht10_alpha_pct": float(r_h10[alpha_col]),
        "idx_hht10_alpha_t": float(r_h10["t_alpha_hac"]),
        "idx_hht10_alpha_p": float(r_h10["p_alpha_hac"]),
        "diff_vs_static_mix_pct": da_st,
        "diff_vs_static_mix_t": t_st,
        "diff_vs_static_mix_p": p_st,
    }
    return row, fut


def main() -> None:
    out_dir = ROOT / "results" / "cross_market"
    out_dir.mkdir(parents=True, exist_ok=True)

    bist = _compute_bist_unified_metrics()
    bist_clean = {k: v for k, v in bist.items() if not k.startswith("r_")}
    nik_row, nik_fut = _load_developed_market_metrics("nikkei225", "Japan (Nikkei 225)", "^N225", "JPY")
    sp_row, sp_fut = _load_developed_market_metrics("sp500", "USA (S&P 500)", "^GSPC", "USD")
    dax_row, dax_fut = _load_developed_market_metrics("dax40", "Germany (DAX 40)", "^GDAXI", "EUR")

    master_df = pd.DataFrame([bist_clean, nik_row, sp_row, dax_row])
    master_df.to_csv(out_dir / "cross_market_4way_summary.csv", index=False)

    # Futures comparison across the 3 developed liquid index futures markets (OSE NK225, CME ES, Eurex FDAX)
    fut_rows = []
    for m_lbl, fdf in [("Japan (OSE NK225, JPY)", nik_fut), ("USA (CME ES, USD)", sp_fut), ("Germany (Eurex FDAX, EUR)", dax_fut)]:
        for pat, s_short in [
            ("Buy & Hold", "Buy & Hold (1.0x)"),
            ("Vol-Managed", "Vol-Managed Always-Long (20% Vol)"),
            ("SMA-200", "SMA-200 Vol-Target 20%"),
            (r"HHT \[H=10\] Unlevered", "HHT [H=10] Unlevered (1.0x)"),
            (r"HHT \[H=10\] Vol-Target 20%", "HHT [H=10] Vol-Target 20%"),
            (r"HHT \[H=10\] Fixed 2.0x", "HHT [H=10] Fixed 2.0x"),
            ("Hybrid:", "Hybrid: Top-20 Aligned + Futures"),
        ]:
            r = fdf[fdf["strategy"].str.contains(pat)].iloc[0]
            fut_rows.append({
                "market": m_lbl,
                "strategy": s_short,
                "total_return_pct": float(r["total_return_pct"]),
                "cagr_pct": float(r["cagr_pct"]),
                "vol_pct": float(r["vol_pct"]),
                "excess_sharpe": float(r["excess_sharpe"]),
                "max_dd_pct": float(r["max_dd_pct"]),
                "calmar": float(r["calmar"]),
                "avg_notional_pct": float(r["avg_notional_pct"]),
                "ann_alpha_pct": float(r["ann_alpha_pct"]),
                "t_alpha_hac": float(r["t_alpha_hac"]),
                "p_alpha_hac": float(r["p_alpha_hac"]),
            })
    fut_comp_df = pd.DataFrame(fut_rows)
    fut_comp_df.to_csv(out_dir / "cross_market_futures_summary.csv", index=False)

    # =========================================================================
    # PLOT MASTER 4-EXCHANGE SYNTHESIS FIGURE
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(16.2, 10.6))
    markets_short = ["BIST 100\n(Turkey, USD)", "Nikkei 225\n(Japan, JPY)", "S&P 500\n(USA, USD)", "DAX 40\n(Germany, EUR)"]
    x = np.arange(4)

    # Panel A (Top-Left): Cross-Sectional Non-Overlapping Timing z-Score (HHT vs Plain Momentum, H=20d)
    w = 0.34
    axes[0, 0].bar(x - w / 2, master_df["pt_z_h20_mean"], width=w, color="#1a365d", label="HHT Direct Phase [H=20d]")
    axes[0, 0].bar(x + w / 2, master_df["plain_z_h20_mean"], width=w, color="#c53030", alpha=0.85, label="Plain 20d Momentum")
    axes[0, 0].axhline(0.0, color="black", lw=1.0)
    for i, r in master_df.iterrows():
        sig = "***" if r["pt_z_h20_p"] < 0.001 else ("**" if r["pt_z_h20_p"] < 0.01 else ("*" if r["pt_z_h20_p"] < 0.05 else "ns"))
        y_v = r["pt_z_h20_mean"]
        axes[0, 0].text(i - w / 2, y_v + (0.03 if y_v >= 0 else -0.06), f"t={r['pt_z_h20_t']:+.2f} ({sig})", ha="center", fontsize=8.0, fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(markets_short)
    axes[0, 0].set_ylabel("Mean Non-Overlapping PT z-Stat Across Stocks")
    axes[0, 0].set_title("A. Cross-Sectional Timing Skill (H=20d): HHT vs. Plain Momentum", fontweight="bold")
    axes[0, 0].legend(loc="upper left", fontsize=8.5)
    axes[0, 0].grid(alpha=0.25)

    # Panel B (Top-Right): Standalone Index Excess Sharpe Ratio (Buy & Hold vs SMA-200 vs HHT [H=10])
    w3 = 0.25
    axes[0, 1].bar(x - w3, master_df["idx_bh_sharpe"], width=w3, color="#4a5568", label="Index Buy & Hold (1.0x)")
    axes[0, 1].bar(x, master_df["idx_sma200_sharpe"], width=w3, color="#dd6b20", label="Index SMA-200 [H=20]")
    axes[0, 1].bar(x + w3, master_df["idx_hht10_sharpe"], width=w3, color="#1a365d", label="Index HHT Direct [H=10]")
    for i, r in master_df.iterrows():
        axes[0, 1].text(i + w3, r["idx_hht10_sharpe"] + 0.03, f"{r['idx_hht10_sharpe']:.2f}", ha="center", fontsize=8.2, fontweight="bold", color="#1a365d")
        axes[0, 1].text(i - w3, r["idx_bh_sharpe"] + 0.03, f"{r['idx_bh_sharpe']:.2f}", ha="center", fontsize=8.0, color="#2d3748")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(markets_short)
    axes[0, 1].set_ylim(0, max(1.45, float(master_df["idx_hht10_sharpe"].max()) + 0.22))
    axes[0, 1].set_ylabel("Annualized Excess Sharpe Ratio (Net of Fees & Cash Rate)")
    axes[0, 1].set_title("B. Standalone Index Risk-Adjusted Efficiency (Zero Stock-Selection Bias)", fontweight="bold")
    axes[0, 1].legend(loc="upper left", fontsize=8.5)
    axes[0, 1].grid(alpha=0.25)

    # Panel C (Bottom-Left): Futures Leverage CAGR Comparison Across Developed Futures (Japan, USA, Germany)
    fx_x = np.arange(3)
    f_mkts = ["Japan (OSE NK225, JPY)", "USA (CME ES, USD)", "Germany (Eurex FDAX, EUR)"]
    f_lbls = ["Japan (OSE NK225)", "USA (CME E-mini S&P)", "Germany (Eurex FDAX)"]
    wf = 0.19
    series_cfg = [
        ("Buy & Hold (1.0x)", "#4a5568"),
        ("Vol-Managed Always-Long (20% Vol)", "#c53030"),
        ("HHT [H=10] Vol-Target 20%", "#1a365d"),
        ("HHT [H=10] Fixed 2.0x", "#2b6cb0"),
    ]
    for s_i, (s_nm, col) in enumerate(series_cfg):
        vals = [float(fut_comp_df[(fut_comp_df["market"] == m) & (fut_comp_df["strategy"] == s_nm)]["cagr_pct"].iloc[0]) for m in f_mkts]
        axes[1, 0].bar(fx_x + (s_i - 1.5) * wf, vals, width=wf, color=col, label=s_nm)
    axes[1, 0].set_xticks(fx_x)
    axes[1, 0].set_xticklabels(f_lbls)
    axes[1, 0].set_ylabel("Net Annualized CAGR (%, Local Currency, Net 5 bps)")
    axes[1, 0].set_title("C. Developed Index Futures: Net CAGR (HHT vs. Vol-Managed & Buy & Hold)", fontweight="bold")
    axes[1, 0].legend(loc="upper left", fontsize=8.0)
    axes[1, 0].grid(alpha=0.25)

    # Panel D (Bottom-Right): CAPM Alpha HAC t-Stat & Static-Mix Paired HAC t-Stat Across All 4 Exchanges
    axes[1, 1].bar(x - w / 2, master_df["idx_hht10_alpha_t"], width=w, color="#1a365d", label="CAPM Excess Alpha HAC t-Stat (vs Index)")
    axes[1, 1].bar(x + w / 2, master_df["diff_vs_static_mix_t"], width=w, color="#2f855a", label="Paired Diff vs. Exposure-Matched Static Mix (HAC t)")
    axes[1, 1].axhline(1.96, color="#c53030", ls="--", lw=1.3, label="t = +1.96 (p = 0.05 Two-Sided Threshold)")
    axes[1, 1].axhline(0.0, color="black", lw=0.9)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(markets_short)
    axes[1, 1].set_ylabel("Newey-West HAC t-Statistic (5 Years, 1,250 Days)")
    axes[1, 1].set_title("D. Global Statistical Significance Verdict Across All 4 Exchanges", fontweight="bold")
    axes[1, 1].legend(loc="upper left", fontsize=8.0)
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "cross_market_synthesis_figure.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("=== 4-MARKET GLOBAL HHT SYNTHESIS TABLE (MULTI-DAY H=10 & H=20) ===")
    cols_show = [
        "market", "pt_z_h10_mean", "pt_z_h20_mean", "pt_z_h20_p", "plain_z_h20_mean",
        "idx_bh_cagr_pct", "idx_bh_sharpe", "idx_hht10_cagr_pct", "idx_hht10_sharpe",
        "idx_hht10_alpha_t", "diff_vs_static_mix_t",
    ]
    print(master_df[cols_show].to_string(index=False, float_format=lambda v: f"{v:7.3f}"))


if __name__ == "__main__":
    main()
