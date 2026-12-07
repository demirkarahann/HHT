"""
Expanded 30-40 Stock BIST 100 Breadth & Statistical Proof Study (2021-12 to 2026-12, 1,250 Days).

Tests whether scaling zero-parameter analytical `HHT Direct Phase` (CEEMD Low-Pass Velocity +
Hilbert Quadrature Phase -c_hat_j on Real USD-Deflated Prices) from Top-5 to Dynamic Rolling
Top-10, Top-15, Top-20, Top-25, Top-30, and Full Universe pushes Newey-West HAC Alpha t-statistics
past the strict academic p < 0.05 (t >= +1.96) threshold.

Benchmarks strictly against:
  - Plain Multi-Day Momentum Aligned (exact same horizon, rebalance tranches, and 10 bps costs)
  - Unaligned Stock-Only HHT Direct Phase
  - Dynamic Rolling Top-N Equal-Weight Buy & Hold
  - BIST 100 (XU100.IS) Buy & Hold
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
import sys
import time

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

from src.hht_runner import extract_multi_ticker_direct_scores
from src.strategy import compute_performance_stats
from src.trend_models import newey_west_alpha_test, pesaran_timmermann_test


def backtest_dynamic_top_n(
    simple_rets_usd: pd.DataFrame,
    turnover_try_full: pd.DataFrame,
    stock_scores: pd.DataFrame,
    index_scores: pd.Series,
    test_start_idx: int,
    top_n: int,
    horizon: int,
    require_index_alignment: bool = True,
    include_index_sleeve: bool = False,
    cost_bps: float = 10.0,
    rebalance_universe_every: int = 63,
) -> dict:
    """
    Backtest Dynamic Rolling Top-N Most Liquid BIST 100 Stocks over the 5-year test window.
    Universe membership is re-ranked every quarter (63 trading days) strictly using trailing
    252-day TRY turnover prior to `t` (zero survivorship/lookahead bias!).
    Uses overlapping H-day cohort weights and deducts 10 bps one-way transaction costs.
    """
    test_dates = simple_rets_usd.index
    T = len(test_dates)
    candidates = [c for c in stock_scores.columns if c != "XU100.IS"]
    n_eff = min(top_n, len(candidates))

    n_sleeves = n_eff + (1 if include_index_sleeve else 0)
    sleeve_w = 1.0 / n_sleeves

    all_cols = (["XU100.IS"] if include_index_sleeve else []) + candidates
    raw_sig = pd.DataFrame(0.0, index=test_dates, columns=all_cols)

    active_universe: list[str] = []
    idx_s = index_scores.values
    s_mat = stock_scores[candidates].values

    for t in range(T):
        if t % rebalance_universe_every == 0:
            global_pos = test_start_idx + t
            # Strictly past 252 trading days [global_pos - 252 : global_pos]
            hist_turn = turnover_try_full[candidates].iloc[max(0, global_pos - 252) : global_pos].mean(axis=0)
            active_universe = hist_turn.sort_values(ascending=False).iloc[:n_eff].index.tolist()

        ip = idx_s[t]
        aligned_pos_count = 0
        for st in active_universe:
            c_idx = candidates.index(st)
            sp = s_mat[t, c_idx]
            cond = (ip > 0.0 and sp > 0.0) if require_index_alignment else (sp > 0.0)
            if cond:
                raw_sig.iat[t, raw_sig.columns.get_loc(st)] = sleeve_w
                aligned_pos_count += 1

        if include_index_sleeve:
            cond_idx = (ip > 0.0 and aligned_pos_count >= (n_eff // 2 + 1)) if require_index_alignment else (ip > 0.0)
            if cond_idx:
                raw_sig.iat[t, 0] = sleeve_w

    weights = raw_sig.rolling(window=horizon, min_periods=1).mean()
    gross_ret = (weights * simple_rets_usd[all_cols]).sum(axis=1)
    turnover = (weights - weights.shift(1).fillna(0.0)).abs().sum(axis=1)
    net_ret = gross_ret - turnover * (cost_bps / 1e4)

    # Also build exact Dynamic Rolling Top-N Equal-Weight Buy & Hold benchmark
    bh_sig = pd.DataFrame(0.0, index=test_dates, columns=candidates)
    curr_u: list[str] = []
    for t in range(T):
        if t % rebalance_universe_every == 0:
            global_pos = test_start_idx + t
            hist_turn = turnover_try_full[candidates].iloc[max(0, global_pos - 252) : global_pos].mean(axis=0)
            curr_u = hist_turn.sort_values(ascending=False).iloc[:n_eff].index.tolist()
        for st in curr_u:
            bh_sig.iat[t, bh_sig.columns.get_loc(st)] = 1.0 / n_eff

    bh_turn = (bh_sig - bh_sig.shift(1).fillna(0.0)).abs().sum(axis=1)
    bh_net = (bh_sig * simple_rets_usd[candidates]).sum(axis=1) - bh_turn * (cost_bps / 1e4)

    return {
        "weights": weights,
        "net_returns": net_ret,
        "gross_returns": gross_ret,
        "turnover": turnover,
        "bh_topn_net_returns": bh_net,
    }


def plot_breadth_scaling_results(
    breadth_df: pd.DataFrame,
    curves_dict: dict[str, pd.Series],
    pt_df: pd.DataFrame,
    out_path: Path,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.5))

    # Panel 1: Cumulative Real USD Wealth across Top-5 vs Top-20 vs Full Universe vs Benchmarks
    colors = ["#1a365d", "#2b6cb0", "#2f855a", "#dd6b20", "#718096", "#e53e3e", "#000000"]
    for i, (lbl, r_s) in enumerate(curves_dict.items()):
        eq = (1.0 + r_s).cumprod()
        ls = "--" if ("Buy & Hold" in lbl or "Plain" in lbl or "Unaligned" in lbl) else "-"
        lw = 2.1 if ("HHT Aligned" in lbl and ("Top-25" in lbl or "All" in lbl)) else 1.35
        axes[0, 0].plot(eq.index, eq.values, label=f"{lbl} ({eq.iloc[-1]-1:+.1%})", color=colors[i % len(colors)], ls=ls, lw=lw)
    axes[0, 0].set_title("5-Year Real USD Wealth: Expanding BIST Breadth (Net of 10 bps)", fontweight="bold")
    axes[0, 0].set_ylabel("Real USD Wealth (1.0 = Start)")
    axes[0, 0].legend(loc="upper left", fontsize=8.0)

    # Panel 2: Newey-West HAC Alpha t-Statistic vs Breadth N (Fundamental Law Scaling!)
    for variant, col, mk in [
        ("HHT Aligned [H=10]", "#1a365d", "o"),
        ("HHT Aligned [H=20]", "#2f855a", "s"),
        ("HHT Unaligned [H=10]", "#dd6b20", "^"),
        ("Plain Momentum Aligned [H=10]", "#718096", "d"),
    ]:
        sub = breadth_df[breadth_df["variant"] == variant].sort_values("top_n")
        axes[0, 1].plot(sub["top_n"], sub["t_alpha_vs_bist_hac"], marker=mk, lw=1.8, color=col, label=variant)
    axes[0, 1].axhline(1.96, color="#c53030", ls="--", lw=1.3, label="p = 0.05 Threshold (t = +1.96)")
    axes[0, 1].axhline(1.645, color="#dd6b20", ls=":", lw=1.1, label="p = 0.10 Threshold (t = +1.65)")
    axes[0, 1].set_xlabel("Number of Liquid BIST 100 Stocks (Dynamic Rolling Top-N)")
    axes[0, 1].set_ylabel("Newey-West HAC Alpha t-Statistic vs BIST 100")
    axes[0, 1].set_title("Does Breadth Push Alpha Past t = 1.96? (Breadth Scaling Curve)", fontweight="bold")
    axes[0, 1].legend(loc="best", fontsize=8.0)

    # Panel 3: Net Real USD Sharpe Ratio vs Breadth N
    for variant, col, mk in [
        ("HHT Aligned [H=10]", "#1a365d", "o"),
        ("HHT Aligned [H=20]", "#2f855a", "s"),
        ("Plain Momentum Aligned [H=10]", "#718096", "d"),
        ("Dynamic Top-N Buy & Hold", "#e53e3e", "x"),
    ]:
        sub = breadth_df[breadth_df["variant"] == variant].sort_values("top_n")
        axes[1, 0].plot(sub["top_n"], sub["sharpe"], marker=mk, lw=1.8, color=col, label=variant)
    axes[1, 0].axhline(float(breadth_df[breadth_df["variant"] == "BIST 100 Buy & Hold"]["sharpe"].iloc[0]), color="black", ls="--", lw=1.2, label="BIST 100 Buy & Hold")
    axes[1, 0].set_xlabel("Number of Liquid BIST 100 Stocks (Dynamic Rolling Top-N)")
    axes[1, 0].set_ylabel("5-Year Net Real USD Sharpe Ratio")
    axes[1, 0].set_title("Real USD Sharpe Ratio Across Universe Sizes", fontweight="bold")
    axes[1, 0].legend(loc="best", fontsize=8.0)

    # Panel 4: Distribution of Single-Stock Pesaran-Timmermann z-scores (H=20 USD: HHT vs Plain)
    bins = np.linspace(-4.5, 5.0, 20)
    axes[1, 1].hist(pt_df["hht_pt_z_h20"], bins=bins, alpha=0.65, color="#2b6cb0", label=f"HHT Direct Phase (Mean z = {pt_df['hht_pt_z_h20'].mean():+.2f})")
    axes[1, 1].hist(pt_df["plain_pt_z_h20"], bins=bins, alpha=0.50, color="#a0aec0", label=f"Plain 20d Momentum (Mean z = {pt_df['plain_pt_z_h20'].mean():+.2f})")
    axes[1, 1].axvline(1.96, color="#c53030", ls="--", lw=1.2, label="z = +1.96 (p < 0.025)")
    axes[1, 1].axvline(0.0, color="black", lw=0.9)
    axes[1, 1].set_xlabel("Pesaran-Timmermann 20-Day Market-Timing z-Statistic (Real USD)")
    axes[1, 1].set_ylabel("Number of BIST 100 Stocks")
    axes[1, 1].set_title(f"Cross-Sectional Timing Skill Across All {len(pt_df)} Stocks (H=20d USD)", fontweight="bold")
    axes[1, 1].legend(loc="upper left", fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    reports_dir = ROOT / "results" / "bist100" / "tables"
    fig_dir = ROOT / "results" / "bist100" / "figures"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    cache_file = ROOT / "data" / "bist100" / "expanded_usd_direct_scores.npz"

    adj_try = pd.read_csv(ROOT / "data" / "bist100" / "expanded_adj_close.csv", index_col=0, parse_dates=True)
    turnover_try = pd.read_csv(ROOT / "data" / "bist100" / "expanded_turnover_try.csv", index_col=0, parse_dates=True)
    usdtry = pd.read_csv(ROOT / "data" / "bist100" / "usdtry.csv", index_col=0, parse_dates=True).iloc[:, 0]

    prices_usd = adj_try.div(usdtry, axis=0)
    log_p_usd = np.log(prices_usd)

    test_days = 1250
    window_size = 300
    test_start_idx = len(prices_usd) - test_days
    test_dates = prices_usd.index[test_start_idx:]
    all_tickers = list(prices_usd.columns)
    stock_tickers = [c for c in all_tickers if c != "XU100.IS"]

    print(f"Expanded Universe: {len(stock_tickers)} BIST 100 stocks + XU100.IS | Test: {test_dates[0].date()} -> {test_dates[-1].date()} ({test_days}d)")

    if cache_file.exists():
        loaded = np.load(cache_file)
        hht10_mat = loaded["hht10"]
        hht20_mat = loaded["hht20"]
        pln10_mat = loaded["pln10"]
        pln20_mat = loaded["pln20"]
        saved_cols = list(loaded["cols"])
        hht10_df = pd.DataFrame(hht10_mat, index=test_dates, columns=saved_cols)
        hht20_df = pd.DataFrame(hht20_mat, index=test_dates, columns=saved_cols)
        pln10_df = pd.DataFrame(pln10_mat, index=test_dates, columns=saved_cols)
        pln20_df = pd.DataFrame(pln20_mat, index=test_dates, columns=saved_cols)
        print("Loaded cached expanded causal HHT & Plain score matrices.")
    else:
        print(f"\n[1/3] Extracting {test_days} strictly causal USD HHT windows for {len(all_tickers)} series...")
        series_map = {tk: log_p_usd[tk].values for tk in all_tickers}
        raw_out = extract_multi_ticker_direct_scores(
            series_map, test_start_idx=test_start_idx, window_size=window_size, n_trials=6, max_workers=4
        )
        hht10_df = pd.DataFrame({tk: raw_out[tk][:, 0] for tk in all_tickers}, index=test_dates)
        hht20_df = pd.DataFrame({tk: raw_out[tk][:, 1] for tk in all_tickers}, index=test_dates)
        pln10_df = pd.DataFrame({tk: raw_out[tk][:, 2] for tk in all_tickers}, index=test_dates)
        pln20_df = pd.DataFrame({tk: raw_out[tk][:, 3] for tk in all_tickers}, index=test_dates)
        np.savez_compressed(
            cache_file,
            hht10=hht10_df.values,
            hht20=hht20_df.values,
            pln10=pln10_df.values,
            pln20=pln20_df.values,
            cols=np.array(all_tickers),
        )

    # 2. Cross-Sectional Pesaran-Timmermann Timing Evaluation Across All Stocks
    print("\n[2/3] Evaluating single-stock Pesaran-Timmermann timing skill & Dynamic Top-N Portfolios...")
    pt_rows = []
    valid_20 = test_days - 20
    valid_10 = test_days - 10
    for tk in stock_tickers:
        arr = log_p_usd[tk].values
        origs = np.arange(test_start_idx - 1, len(arr) - 1)
        fwd10 = np.array([arr[min(len(arr) - 1, o + 10)] - arr[o] for o in origs])[:valid_10]
        fwd20 = np.array([arr[min(len(arr) - 1, o + 20)] - arr[o] for o in origs])[:valid_20]

        h10_hit, h10_exp, h10_z = pesaran_timmermann_test(fwd10, hht10_df[tk].values[:valid_10])
        p10_hit, _, p10_z = pesaran_timmermann_test(fwd10, pln10_df[tk].values[:valid_10])
        h20_hit, h20_exp, h20_z = pesaran_timmermann_test(fwd20, hht20_df[tk].values[:valid_20])
        p20_hit, _, p20_z = pesaran_timmermann_test(fwd20, pln20_df[tk].values[:valid_20])
        pt_rows.append(
            {
                "ticker": tk,
                "hht_hit_h10_pct": h10_hit,
                "hht_pt_z_h10": h10_z,
                "plain_pt_z_h10": p10_z,
                "hht_hit_h20_pct": h20_hit,
                "hht_pt_z_h20": h20_z,
                "plain_pt_z_h20": p20_z,
            }
        )
    pt_df = pd.DataFrame(pt_rows)
    pt_df.to_csv(reports_dir / "expanded_stock_timing_skill.csv", index=False)

    # Cross-sectional t-test of HHT z-scores vs Plain Momentum z-scores across N stocks
    t_cs_20, p_cs_20 = stats.ttest_rel(pt_df["hht_pt_z_h20"], pt_df["plain_pt_z_h20"])
    t_zero_20, p_zero_20 = stats.ttest_1samp(pt_df["hht_pt_z_h20"], 0.0)
    print(
        f"  Cross-sectional H=20d Timing across {len(pt_df)} stocks: "
        f"Mean HHT z = {pt_df['hht_pt_z_h20'].mean():+.2f} (1-sample t={t_zero_20:+.2f}, p={p_zero_20:.4f}) vs "
        f"Mean Plain z = {pt_df['plain_pt_z_h20'].mean():+.2f} (paired diff t={t_cs_20:+.2f}, p={p_cs_20:.4f})"
    )

    # 3. Breadth Scaling Backtests: N in [5, 10, 15, 20, 25, 30, All]
    simple_rets_usd = prices_usd.pct_change().iloc[test_start_idx:]
    bist_bh_usd = simple_rets_usd["XU100.IS"].copy()
    bist_bh_usd.iloc[0] -= 10.0 / 1e4

    n_grid = sorted(list({5, 10, 15, 20, 25, 30, len(stock_tickers)}))
    n_grid = [n for n in n_grid if n <= len(stock_tickers)]

    breadth_rows = []
    curves_to_plot: dict[str, pd.Series] = {}

    for top_n in n_grid:
        # 1. HHT Aligned H=10
        bt_h10 = backtest_dynamic_top_n(
            simple_rets_usd, turnover_try, hht10_df[stock_tickers], hht10_df["XU100.IS"],
            test_start_idx, top_n=top_n, horizon=10, require_index_alignment=True, include_index_sleeve=True
        )
        # 2. HHT Aligned H=20
        bt_h20 = backtest_dynamic_top_n(
            simple_rets_usd, turnover_try, hht20_df[stock_tickers], hht20_df["XU100.IS"],
            test_start_idx, top_n=top_n, horizon=20, require_index_alignment=True, include_index_sleeve=True
        )
        # 3. HHT Unaligned H=10
        bt_un10 = backtest_dynamic_top_n(
            simple_rets_usd, turnover_try, hht10_df[stock_tickers], hht10_df["XU100.IS"],
            test_start_idx, top_n=top_n, horizon=10, require_index_alignment=False, include_index_sleeve=True
        )
        # 4. Plain Momentum Aligned H=10
        bt_pl10 = backtest_dynamic_top_n(
            simple_rets_usd, turnover_try, pln10_df[stock_tickers], pln10_df["XU100.IS"],
            test_start_idx, top_n=top_n, horizon=10, require_index_alignment=True, include_index_sleeve=True
        )
        # 5. Plain Momentum Aligned H=20
        bt_pl20 = backtest_dynamic_top_n(
            simple_rets_usd, turnover_try, pln20_df[stock_tickers], pln20_df["XU100.IS"],
            test_start_idx, top_n=top_n, horizon=20, require_index_alignment=True, include_index_sleeve=True
        )

        for v_name, r_net, w_df, h_lag in [
            ("HHT Aligned [H=10]", bt_h10["net_returns"], bt_h10["weights"], 10),
            ("HHT Aligned [H=20]", bt_h20["net_returns"], bt_h20["weights"], 20),
            ("HHT Unaligned [H=10]", bt_un10["net_returns"], bt_un10["weights"], 10),
            ("Plain Momentum Aligned [H=10]", bt_pl10["net_returns"], bt_pl10["weights"], 10),
            ("Plain Momentum Aligned [H=20]", bt_pl20["net_returns"], bt_pl20["weights"], 20),
            ("Dynamic Top-N Buy & Hold", bt_h10["bh_topn_net_returns"], None, 10),
        ]:
            st = compute_performance_stats(r_net, w_df, name=f"{v_name} (Top-{top_n})")
            nw_bist = newey_west_alpha_test(r_net.values, bist_bh_usd.values, max_lags=h_lag)
            nw_topn = newey_west_alpha_test(r_net.values, bt_h10["bh_topn_net_returns"].values, max_lags=h_lag)
            st["variant"] = v_name
            st["top_n"] = top_n
            st["ann_alpha_vs_bist_pct"] = nw_bist["ann_alpha_pct"]
            st["beta_vs_bist"] = nw_bist["beta"]
            st["t_alpha_vs_bist_hac"] = nw_bist["t_alpha_hac"]
            st["p_alpha_vs_bist_hac"] = nw_bist["p_alpha_hac"]
            st["ann_alpha_vs_topn_bh_pct"] = nw_topn["ann_alpha_pct"]
            st["t_alpha_vs_topn_bh_hac"] = nw_topn["t_alpha_hac"]
            st["p_alpha_vs_topn_bh_hac"] = nw_topn["p_alpha_hac"]
            st["t_mean_hac"] = nw_bist["t_mean_hac"]
            breadth_rows.append(st)

        # Also paired difference test: HHT Aligned vs Plain Momentum Aligned at same Top-N!
        diff_10 = bt_h10["net_returns"].values - bt_pl10["net_returns"].values
        nw_diff10 = newey_west_alpha_test(diff_10, bist_bh_usd.values, max_lags=10)
        diff_20 = bt_h20["net_returns"].values - bt_pl20["net_returns"].values
        nw_diff20 = newey_west_alpha_test(diff_20, bist_bh_usd.values, max_lags=20)
        print(
            f"  Top-{top_n:2d} | HHT[H=10] SR={breadth_rows[-6]['sharpe']:.2f}, Alpha vs BIST={breadth_rows[-6]['ann_alpha_vs_bist_pct']:+5.2f}% "
            f"(t={breadth_rows[-6]['t_alpha_vs_bist_hac']:+.2f}, p={breadth_rows[-6]['p_alpha_vs_bist_hac']:.3f}) | "
            f"HHT vs Plain diff: H10 t={nw_diff10['t_mean_hac']:+.2f} (p={nw_diff10['p_mean_onesided']*2:.3f}), "
            f"H20 t={nw_diff20['t_mean_hac']:+.2f} (p={nw_diff20['p_mean_onesided']*2:.3f})"
        )

        if top_n == 5:
            curves_to_plot["HHT Aligned [H=10] (Top-5)"] = bt_h10["net_returns"]
        if top_n == 25:
            curves_to_plot["HHT Aligned [H=10] (Top-25)"] = bt_h10["net_returns"]
            curves_to_plot["HHT Aligned [H=20] (Top-25)"] = bt_h20["net_returns"]
            curves_to_plot["Plain Momentum Aligned [H=10] (Top-25)"] = bt_pl10["net_returns"]
            curves_to_plot["Dynamic Top-25 Buy & Hold"] = bt_h10["bh_topn_net_returns"]
        if top_n == len(stock_tickers):
            curves_to_plot[f"HHT Aligned [H=10] (All-{top_n})"] = bt_h10["net_returns"]

    bist_st = compute_performance_stats(bist_bh_usd, None, name="BIST 100 Buy & Hold")
    bist_st["variant"] = "BIST 100 Buy & Hold"
    bist_st["top_n"] = 1
    bist_st["ann_alpha_vs_bist_pct"] = 0.0
    bist_st["beta_vs_bist"] = 1.0
    bist_st["t_alpha_vs_bist_hac"] = 0.0
    bist_st["p_alpha_vs_bist_hac"] = 1.0
    bist_st["ann_alpha_vs_topn_bh_pct"] = 0.0
    bist_st["t_alpha_vs_topn_bh_hac"] = 0.0
    bist_st["p_alpha_vs_topn_bh_hac"] = 1.0
    bist_st["t_mean_hac"] = newey_west_alpha_test(bist_bh_usd.values, bist_bh_usd.values, max_lags=10)["t_mean_hac"]
    breadth_rows.append(bist_st)
    curves_to_plot["BIST 100 (XU100.IS) Buy & Hold"] = bist_bh_usd

    breadth_df = pd.DataFrame(breadth_rows)
    breadth_df.to_csv(reports_dir / "expanded_breadth_scaling_stats.csv", index=False)

    print("\n[3/3] Generating Expanded Breadth Scaling & Cross-Sectional Timing Figures...")
    plot_breadth_scaling_results(breadth_df, curves_to_plot, pt_df, fig_dir / "fig8_expanded_breadth_scaling.png")

    print(f"\nExpanded Breadth Study completed in {time.perf_counter() - t0:.1f}s.")


if __name__ == "__main__":
    main()
