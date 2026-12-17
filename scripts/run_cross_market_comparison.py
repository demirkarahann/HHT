"""
Generate Unified 3-Market Synthesis Tables & Flagship Comparison Figure across:
  1. USA     — S&P 500 (^GSPC + 32 Liquid NYSE/NASDAQ Stocks, USD & CME ES Futures)
  2. Japan   — Nikkei 225 (^N225 + 32 Liquid TSE Stocks, JPY & OSE Futures)
  3. Germany — DAX 40 (^GDAXI + 32 Liquid Frankfurt XETRA Stocks, EUR & Eurex FDAX Futures)
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
import numpy as np
import pandas as pd

from src.market_study import hac_mean_diff_test


def _load_developed_market_metrics(slug: str, label: str, idx_tk: str, ccy: str) -> tuple[dict, pd.DataFrame]:
    from scipy import stats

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

    # Ensure exact H=10 Static Mix paired diff across all 3 markets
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
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = ROOT / "results" / "cross_market"
    out_dir.mkdir(parents=True, exist_ok=True)

    sp_row, sp_fut = _load_developed_market_metrics("sp500", "USA (S&P 500)", "^GSPC", "USD")
    nik_row, nik_fut = _load_developed_market_metrics("nikkei225", "Japan (Nikkei 225)", "^N225", "JPY")
    dax_row, dax_fut = _load_developed_market_metrics("dax40", "Germany (DAX 40)", "^GDAXI", "EUR")

    master_df = pd.DataFrame([sp_row, nik_row, dax_row])
    master_df.to_csv(out_dir / "cross_market_3way_summary.csv", index=False)

    # Futures comparison across the 3 developed liquid index futures markets (CME ES, OSE NK225, Eurex FDAX)
    fut_rows = []
    for m_lbl, fdf in [("USA (CME ES, USD)", sp_fut), ("Japan (OSE NK225, JPY)", nik_fut), ("Germany (Eurex FDAX, EUR)", dax_fut)]:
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
    # PLOT MASTER 3-EXCHANGE SYNTHESIS FIGURE
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.4))
    markets_short = ["S&P 500\n(USA, USD)", "Nikkei 225\n(Japan, JPY)", "DAX 40\n(Germany, EUR)"]
    x = np.arange(3)

    # Panel A (Top-Left): Cross-Sectional Non-Overlapping Timing z-Score (HHT vs Plain Momentum, H=20d)
    w = 0.34
    axes[0, 0].bar(x - w / 2, master_df["pt_z_h20_mean"], width=w, color="#1a365d", label="HHT Direct Phase [H=20d]")
    axes[0, 0].bar(x + w / 2, master_df["plain_z_h20_mean"], width=w, color="#c53030", alpha=0.85, label="Plain 20d Momentum")
    axes[0, 0].axhline(0.0, color="black", lw=1.0)
    for i, r in master_df.iterrows():
        sig = "***" if r["pt_z_h20_p"] < 0.001 else ("**" if r["pt_z_h20_p"] < 0.01 else ("*" if r["pt_z_h20_p"] < 0.05 else "ns"))
        y_v = r["pt_z_h20_mean"]
        axes[0, 0].text(i - w / 2, y_v + (0.025 if y_v >= 0 else -0.055), f"t={r['pt_z_h20_t']:+.2f} ({sig})", ha="center", fontsize=8.2, fontweight="bold")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(markets_short)
    axes[0, 0].set_ylabel("Mean Non-Overlapping PT z-Stat Across Stocks")
    axes[0, 0].set_title("A. Cross-Sectional Timing Skill (H=20d): HHT vs. Plain Momentum", fontweight="bold")
    axes[0, 0].legend(loc="upper right", fontsize=8.5)
    axes[0, 0].grid(alpha=0.25)

    # Panel B (Top-Right): Standalone Index Excess Sharpe Ratio (Buy & Hold vs SMA-200 vs HHT [H=10])
    w3 = 0.25
    axes[0, 1].bar(x - w3, master_df["idx_bh_sharpe"], width=w3, color="#4a5568", label="Index Buy & Hold (1.0x)")
    axes[0, 1].bar(x, master_df["idx_sma200_sharpe"], width=w3, color="#dd6b20", label="Index SMA-200 [H=20]")
    axes[0, 1].bar(x + w3, master_df["idx_hht10_sharpe"], width=w3, color="#1a365d", label="Index HHT Direct [H=10]")
    for i, r in master_df.iterrows():
        axes[0, 1].text(i + w3, r["idx_hht10_sharpe"] + 0.03, f"{r['idx_hht10_sharpe']:.2f}", ha="center", fontsize=8.5, fontweight="bold", color="#1a365d")
        axes[0, 1].text(i - w3, r["idx_bh_sharpe"] + 0.03, f"{r['idx_bh_sharpe']:.2f}", ha="center", fontsize=8.2, color="#2d3748")
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(markets_short)
    axes[0, 1].set_ylim(0, max(1.45, float(master_df["idx_hht10_sharpe"].max()) + 0.22))
    axes[0, 1].set_ylabel("Annualized Excess Sharpe Ratio (Net of Fees & Cash Rate)")
    axes[0, 1].set_title("B. Standalone Index Risk-Adjusted Efficiency (Zero Stock-Selection Bias)", fontweight="bold")
    axes[0, 1].legend(loc="upper right", fontsize=8.5)
    axes[0, 1].grid(alpha=0.25)

    # Panel C (Bottom-Left): Futures Leverage CAGR Comparison Across Developed Futures
    f_mkts = ["USA (CME ES, USD)", "Japan (OSE NK225, JPY)", "Germany (Eurex FDAX, EUR)"]
    f_lbls = ["USA (CME E-mini S&P)", "Japan (OSE NK225)", "Germany (Eurex FDAX)"]
    wf = 0.19
    series_cfg = [
        ("Buy & Hold (1.0x)", "#4a5568"),
        ("Vol-Managed Always-Long (20% Vol)", "#c53030"),
        ("HHT [H=10] Vol-Target 20%", "#1a365d"),
        ("HHT [H=10] Fixed 2.0x", "#2b6cb0"),
    ]
    for s_i, (s_nm, col) in enumerate(series_cfg):
        vals = [float(fut_comp_df[(fut_comp_df["market"] == m) & (fut_comp_df["strategy"] == s_nm)]["cagr_pct"].iloc[0]) for m in f_mkts]
        axes[1, 0].bar(x + (s_i - 1.5) * wf, vals, width=wf, color=col, label=s_nm)
    axes[1, 0].set_xticks(x)
    axes[1, 0].set_xticklabels(f_lbls)
    axes[1, 0].set_ylabel("Net Annualized CAGR (%, Local Currency, Net 5 bps)")
    axes[1, 0].set_title("C. Developed Index Futures: Net CAGR (HHT vs. Vol-Managed & Buy & Hold)", fontweight="bold")
    axes[1, 0].legend(loc="upper right", fontsize=8.0)
    axes[1, 0].grid(alpha=0.25)

    # Panel D (Bottom-Right): CAPM Alpha HAC t-Stat & Static-Mix Paired HAC t-Stat Across All 3 Exchanges
    axes[1, 1].bar(x - w / 2, master_df["idx_hht10_alpha_t"], width=w, color="#1a365d", label="CAPM Excess Alpha HAC t-Stat (vs Index)")
    axes[1, 1].bar(x + w / 2, master_df["diff_vs_static_mix_t"], width=w, color="#2f855a", label="Paired Diff vs. Exposure-Matched Static Mix (HAC t)")
    axes[1, 1].axhline(1.96, color="#c53030", ls="--", lw=1.3, label="t = +1.96 (p = 0.05 Two-Sided Threshold)")
    axes[1, 1].axhline(0.0, color="black", lw=0.9)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(markets_short)
    axes[1, 1].set_ylabel("Newey-West HAC t-Statistic (5 Years, 1,250 Days)")
    axes[1, 1].set_title("D. Global Statistical Significance Verdict Across All 3 Exchanges", fontweight="bold")
    axes[1, 1].legend(loc="upper right", fontsize=8.0)
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_dir / "cross_market_synthesis_figure.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    print("=== 3-MARKET GLOBAL HHT SYNTHESIS TABLE (MULTI-DAY H=10 & H=20) ===")
    cols_show = [
        "market", "pt_z_h10_mean", "pt_z_h20_mean", "pt_z_h20_p", "plain_z_h20_mean",
        "idx_bh_cagr_pct", "idx_bh_sharpe", "idx_hht10_cagr_pct", "idx_hht10_sharpe",
        "idx_hht10_alpha_t", "diff_vs_static_mix_t",
    ]
    print(master_df[cols_show].to_string(index=False, float_format=lambda v: f"{v:7.3f}"))


if __name__ == "__main__":
    main()
