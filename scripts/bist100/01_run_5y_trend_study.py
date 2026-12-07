"""
5-Year Out-of-Sample Multi-Day HHT Trend Prediction & Trend-Alignment Study (2021-12 to 2026-12).

Evaluates:
  - Horizons: H = 5 (1-Week), H = 10 (2-Week), and H = 20 (1-Month) trading-day trends
  - Price Denominations:
      1. Nominal TRY Log-Prices: log(P_TRY)
      2. Real USD-Deflated Log-Prices: log(P_TRY / USDTRY) (removes Turkish inflation drift)
  - Trend Predictors (all strictly causal & horizon-purged `u <= test_idx - H`):
      1. HHT Direct Low-Pass + Quadrature Phase (zero-parameter analytical HHT trend, Sec. 2.4-2.5)
      2. Purged HHT Complex-Trend RTE (Least-Squares Boosted Trees on HHT modes 3..6 + low-pass)
      3. Purged HHT Full-Trend RTE (adds instantaneous frequencies f_j and amplitudes a_j)
      4. Purged HHT Complex-Trend LSTM (2-Layer LSTM on HHT trend sequences)
      5. Purged Plain-Trend RTE & Plain-Trend LSTM (fair multi-horizon momentum baselines without HHT)
  - Portfolio Execution:
      - Overlapping H-day tranches (10 bps one-way cost), Long-Only & Long/Short, Aligned vs Unaligned
  - Formal Statistical Edge Suite:
      - Newey-West (1987) HAC t-statistics & p-values on Alpha and Mean Return
      - Pesaran-Timmermann (1992) non-parametric market-timing z-statistics
      - Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio (DSR) across all trials
"""

from __future__ import annotations

import json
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

from src.data_loader import load_saved_bist_data
from src.hht_runner import extract_causal_windows_multiprocess
from src.strategy import compute_performance_stats
from src.trend_models import (
    backtest_overlapping_trend_alignment,
    newey_west_alpha_test,
    pesaran_timmermann_test,
    run_purged_trend_lstm,
    run_purged_trend_rte,
)


def compute_direct_hht_trend_signal(
    causal_bank: dict[str, np.ndarray],
    test_count: int,
    dates: pd.DatetimeIndex,
    horizon: int = 10,
) -> pd.Series:
    """
    Zero-parameter analytical HHT trend predictor (Sections 2.4 & 2.5 of Leung & Zhao, 2021):
       Combines causal low-pass reconstruction velocity Delta x_L^(4) (modes 4..6 + residual)
      with Hilbert quadrature phase sign (-c_hat_3, -c_hat_4), since negative Hilbert transform
      corresponds to a rising IMF wave (page 7 of paper).
    """
    x_wins = causal_bank["x_wins"]
    imfs = causal_bank["imfs"]
    c_hat = causal_bank["c_hat"]
    M, W = x_wins.shape
    start_m = M - test_count

    residual = x_wins[start_m:] - np.sum(imfs[start_m:], axis=1)
    x_low4 = np.sum(imfs[start_m:, 3:, :], axis=1) + residual  # modes 4,5,6 + residual
    dx1 = np.diff(x_wins[start_m:], axis=1)
    vol = np.std(dx1, axis=1) + 1e-6

    k_look = min(horizon, 15)
    low_vel = (x_low4[:, -1] - x_low4[:, -1 - k_look]) / (vol * np.sqrt(k_look))

    # Quadrature phase velocity contribution from medium-scale modes 3 & 4
    ch3_s = np.std(c_hat[start_m:, 2, :], axis=1) + 1e-6
    ch4_s = np.std(c_hat[start_m:, 3, :], axis=1) + 1e-6
    quad_rising = -0.35 * (c_hat[start_m:, 2, -1] / ch3_s) - 0.35 * (c_hat[start_m:, 3, -1] / ch4_s)

    score = low_vel + quad_rising
    return pd.Series(score, index=dates, name=f"HHT_Direct_H{horizon}")


def deflated_sharpe_ratio(
    observed_sr_ann: float,
    all_trial_srs_ann: list[float],
    n_obs: int,
    skew: float = 0.0,
    kurt: float = 3.0,
) -> float:
    """
    Bailey & Lopez de Prado (2014) Deflated Sharpe Ratio probability in [0, 1].
    Tests whether `observed_sr_ann` exceeds the expected maximum Sharpe Ratio under the null
    across `K = len(all_trial_srs_ann)` strategy trials.
    """
    K = max(2, len(all_trial_srs_ann))
    sr_daily = observed_sr_ann / np.sqrt(252.0)
    trials_daily = np.asarray(all_trial_srs_ann, dtype=np.float64) / np.sqrt(252.0)
    std_trials = float(np.std(trials_daily, ddof=1))

    euler_gamma = 0.5772156649
    z1 = stats.norm.ppf(1.0 - 1.0 / K)
    z2 = stats.norm.ppf(1.0 - 1.0 / (K * np.e))
    sr0_daily = std_trials * ((1.0 - euler_gamma) * z1 + euler_gamma * z2)

    denom = np.sqrt(max(1.0 - skew * sr_daily + ((kurt - 1.0) / 4.0) * (sr_daily ** 2), 1e-8) / (n_obs - 1.0))
    z_dsr = (sr_daily - sr0_daily) / denom
    return float(stats.norm.cdf(z_dsr))


def load_or_extract_5y_bank(
    tag: str,
    log_price_arr: np.ndarray,
    first_target_idx: int,
    window_size: int,
    cache_dir: Path,
) -> dict[str, np.ndarray]:
    cache_dir.mkdir(parents=True, exist_ok=True)
    fp = cache_dir / f"{tag}_f{first_target_idx}_w{window_size}.npz"
    if fp.exists():
        d = np.load(fp)
        return {k: d[k] for k in d.files}
    bank = extract_causal_windows_multiprocess(
        log_price_arr,
        first_target_idx=first_target_idx,
        window_size=window_size,
        n_imfs=6,
        n_trials=8,
        noise_ratio=0.15,
    )
    np.savez_compressed(fp, **bank)
    return bank


def build_forward_h_series(log_p: pd.Series, first_target_idx: int, horizon: int) -> pd.Series:
    """
    For each causal window m with decision origin `origin_m = first_target_idx - 1 + m`,
    compute forward H-day log return `log_p[origin_m + H] - log_p[origin_m]`.
    """
    arr = log_p.values
    N = len(arr)
    origins = np.arange(first_target_idx - 1, N - 1)
    out = np.zeros(len(origins), dtype=np.float64)
    for m, orig in enumerate(origins):
        end_i = min(N - 1, orig + horizon)
        out[m] = arr[end_i] - arr[orig]
    return pd.Series(out, index=log_p.index[first_target_idx:])


def plot_trend_study_figures(
    try_curves: dict[str, pd.Series],
    usd_curves: dict[str, pd.Series],
    stats_all: pd.DataFrame,
    out_dir: Path,
) -> None:
    # Figure 6: 5-Year Equity Curves (Nominal TRY top, Real USD bottom)
    fig, axes = plt.subplots(2, 1, figsize=(14.5, 10.5), sharex=True)

    colors = ["#1a365d", "#2b6cb0", "#2f855a", "#dd6b20", "#805ad5", "#718096", "#e53e3e", "#000000"]
    for i, (label, r_s) in enumerate(try_curves.items()):
        eq = (1.0 + r_s).cumprod()
        ls = "--" if ("Buy & Hold" in label or "Plain" in label or "Unaligned" in label) else "-"
        lw = 2.1 if ("HHT" in label and "Aligned" in label and i < 3) else 1.3
        axes[0].plot(eq.index, eq.values, label=f"{label} ({eq.iloc[-1]:.2f}x)", color=colors[i % len(colors)], ls=ls, lw=lw)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Cumulative Wealth (Log Scale, 1.0 = Start)")
    axes[0].set_title("5-Year Out-of-Sample Walk-Forward (2021-12 to 2026-12): Nominal TRY (Net of 10 bps Costs)", fontsize=11.5, fontweight="bold")
    axes[0].legend(loc="upper left", ncol=2, fontsize=8.3)

    for i, (label, r_s) in enumerate(usd_curves.items()):
        eq = (1.0 + r_s).cumprod()
        ls = "--" if ("Buy & Hold" in label or "Plain" in label or "Unaligned" in label) else "-"
        lw = 2.1 if ("HHT" in label and "Aligned" in label and i < 3) else 1.3
        axes[1].plot(eq.index, eq.values, label=f"{label} ({eq.iloc[-1]-1:+.1%})", color=colors[i % len(colors)], ls=ls, lw=lw)
    axes[1].set_ylabel("Real USD Wealth (1.0 = Initial USD)")
    axes[1].set_title("5-Year Out-of-Sample Walk-Forward (2021-12 to 2026-12): Real USD Terms (Cash = USD on Unaligned Days)", fontsize=11.5, fontweight="bold")
    axes[1].legend(loc="upper left", ncol=2, fontsize=8.3)

    fig.tight_layout()
    fig.savefig(out_dir / "fig6_5y_trend_equity_try_and_usd.png", bbox_inches="tight")
    plt.close(fig)

    # Figure 7: Statistical Significance Summary (Newey-West t-stats across Horizons H=5, 10, 20)
    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.8))
    for ax_i, denom in enumerate(["TRY", "USD"]):
        sub = stats_all[(stats_all["denomination"] == denom) & (~stats_all["strategy"].str.contains("Buy & Hold"))].copy()
        sub["short_name"] = sub["strategy"] + " [H=" + sub["horizon"].astype(str) + "]"
        sub = sub.sort_values("t_alpha_vs_bist_hac", ascending=True)
        bar_cols = ["#2f855a" if v >= 1.96 else ("#3182ce" if v > 0 else "#a0aec0") for v in sub["t_alpha_vs_bist_hac"]]
        axes[ax_i].barh(sub["short_name"], sub["t_alpha_vs_bist_hac"], color=bar_cols)
        axes[ax_i].axvline(1.96, color="#c53030", ls="--", lw=1.3, label="p = 0.05 (t = +1.96)")
        axes[ax_i].axvline(0.0, color="black", lw=0.9)
        axes[ax_i].set_xlabel("Newey-West HAC Alpha t-Statistic vs BIST 100")
        axes[ax_i].set_title(f"{denom} Denomination: 5-Year Net Alpha t-Statistics", fontweight="bold")
        axes[ax_i].legend(loc="lower right", fontsize=8.5)
        axes[ax_i].tick_params(axis="y", labelsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig7_trend_statistical_significance.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    t0_all = time.perf_counter()
    reports_dir = ROOT / "results" / "bist100" / "tables"
    fig_dir = ROOT / "results" / "bist100" / "figures"
    cache_dir = ROOT / "data" / "bist100" / "hht_cache_5y"
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    prices_try, log_prices_try, _, meta = load_saved_bist_data(ROOT / "data" / "bist100")
    usdtry = pd.read_csv(ROOT / "data" / "bist100" / "usdtry.csv", index_col=0, parse_dates=True).iloc[:, 0]
    prices_usd = prices_try.div(usdtry, axis=0)
    log_prices_usd = np.log(prices_usd)

    index_ticker = meta["index_ticker"]
    stock_tickers = meta["selected_stocks"]
    all_tickers = meta["all_tickers"]

    test_days = 1250          # 5 full out-of-sample trading years (2021-12 -> 2026-12)
    train_causal_count = 450  # ~1.8 trading years initial rolling causal training window
    window_size = 320         # ~1.3 trading years per CEEMD decomposition window
    N = len(prices_try)
    test_start_idx = N - test_days
    first_target_idx = test_start_idx - train_causal_count

    test_dates = prices_try.index[test_start_idx:]
    print(f"5-Year Trend Study | Out-of-Sample: {test_dates[0].date()} -> {test_dates[-1].date()} ({test_days} trading days)")
    print(f"Initial causal training span: {prices_try.index[first_target_idx].date()} -> {prices_try.index[test_start_idx - 1].date()} ({train_causal_count} windows)")

    # 1. Extract / Load Strictly Causal 5-Year HHT Banks (Nominal TRY & Real USD)
    banks_try: dict[str, dict[str, np.ndarray]] = {}
    banks_usd: dict[str, dict[str, np.ndarray]] = {}

    print("\n[1/3] Extracting 5-year causal CEEMD+HHT banks (Nominal TRY & Real USD)...")
    for idx, tk in enumerate(all_tickers):
        ts = time.perf_counter()
        banks_try[tk] = load_or_extract_5y_bank(f"TRY_{tk.replace('.', '_')}", log_prices_try[tk].values, first_target_idx, window_size, cache_dir)
        banks_usd[tk] = load_or_extract_5y_bank(f"USD_{tk.replace('.', '_')}", log_prices_usd[tk].values, first_target_idx, window_size, cache_dir)
        print(f"  [{idx + 1}/{len(all_tickers)}] {tk:<9} ready in {time.perf_counter() - ts:.1f}s")

    # 2. Evaluate Horizons H = 5, 10, 20 across Both Denominations
    horizons = [5, 10, 20]
    forecast_rows = []
    strategy_rows = []

    simple_ret_try = prices_try.pct_change().iloc[test_start_idx:]
    simple_ret_usd = prices_usd.pct_change().iloc[test_start_idx:]

    try_plot_curves: dict[str, pd.Series] = {}
    usd_plot_curves: dict[str, pd.Series] = {}

    print("\n[2/3] Running strictly purged Multi-Day Trend Models & Overlapping-Tranche Backtests...")
    for denom, log_p_df, simp_ret_df, bank_map in [
        ("TRY", log_prices_try, simple_ret_try, banks_try),
        ("USD", log_prices_usd, simple_ret_usd, banks_usd),
    ]:
        bist_bh = simp_ret_df[index_ticker].copy()
        bist_bh.iloc[0] -= 10.0 / 1e4
        ew5_bh = simp_ret_df[stock_tickers].mean(axis=1).copy()
        ew5_bh.iloc[0] -= 10.0 / 1e4

        for H in horizons:
            t_h0 = time.perf_counter()
            preds_by_model: dict[str, dict[str, pd.Series]] = {
                "HHT_Direct": {},
                "RTE_HHT_Complex": {},
                "RTE_HHT_Full": {},
                "LSTM_HHT_Complex": {},
                "RTE_Plain": {},
                "LSTM_Plain": {},
            }

            for tk_i, tk in enumerate(all_tickers):
                fwd_h = build_forward_h_series(log_p_df[tk], first_target_idx=first_target_idx, horizon=H)
                valid_eval = len(fwd_h.iloc[train_causal_count:]) - H  # non-truncated H-day targets

                # 1. Direct Analytical HHT Low-Pass + Phase
                s_dir = compute_direct_hht_trend_signal(bank_map[tk], test_days, test_dates, horizon=H)
                preds_by_model["HHT_Direct"][tk] = s_dir

                # 2. Purged RTE Models (quarterly walk-forward refit, daily causal inference)
                r_comp = run_purged_trend_rte(bank_map[tk], fwd_h, H, test_days, "hht_complex_trend", train_window=400, retrain_every=63)
                r_full = run_purged_trend_rte(bank_map[tk], fwd_h, H, test_days, "hht_full_trend", train_window=400, retrain_every=63)
                r_plain = run_purged_trend_rte(bank_map[tk], fwd_h, H, test_days, "plain_trend", train_window=400, retrain_every=63)
                preds_by_model["RTE_HHT_Complex"][tk] = r_comp["predictions"]
                preds_by_model["RTE_HHT_Full"][tk] = r_full["predictions"]
                preds_by_model["RTE_Plain"][tk] = r_plain["predictions"]

                # 3. Purged LSTM Models (quarterly walk-forward refit, daily causal inference)
                l_comp = run_purged_trend_lstm(bank_map[tk], fwd_h, H, test_days, "hht_complex_trend", train_window=400, retrain_every=63, seed=42 + tk_i)
                l_plain = run_purged_trend_lstm(bank_map[tk], fwd_h, H, test_days, "plain_trend", train_window=400, retrain_every=63, seed=42 + tk_i)
                preds_by_model["LSTM_HHT_Complex"][tk] = l_comp["predictions"]
                preds_by_model["LSTM_Plain"][tk] = l_plain["predictions"]

                act_arr = fwd_h.iloc[train_causal_count : train_causal_count + valid_eval].values
                for mname, p_series in [
                    ("HHT_Direct", s_dir),
                    ("RTE_HHT_Complex", r_comp["predictions"]),
                    ("RTE_HHT_Full", r_full["predictions"]),
                    ("LSTM_HHT_Complex", l_comp["predictions"]),
                    ("RTE_Plain", r_plain["predictions"]),
                    ("LSTM_Plain", l_plain["predictions"]),
                ]:
                    p_arr = p_series.values[:valid_eval]
                    raw_hit, exp_hit, pt_z = pesaran_timmermann_test(act_arr, p_arr)
                    forecast_rows.append(
                        {
                            "denomination": denom,
                            "horizon": H,
                            "ticker": tk,
                            "model": mname,
                            "raw_hit_pct": raw_hit,
                            "drift_adj_expected_hit_pct": exp_hit,
                            "excess_hit_pct": raw_hit - exp_hit,
                            "pt_z_stat": pt_z,
                        }
                    )

            # Portfolio Backtests for Horizon H
            bt_specs = [
                ("HHT Direct Phase (LO Aligned)", "HHT_Direct", "long_only", True),
                ("HHT Direct Phase (L/S Aligned)", "HHT_Direct", "long_short", True),
                ("HHT Complex RTE (LO Aligned)", "RTE_HHT_Complex", "long_only", True),
                ("HHT Complex RTE (L/S Aligned)", "RTE_HHT_Complex", "long_short", True),
                ("HHT Full RTE (LO Aligned)", "RTE_HHT_Full", "long_only", True),
                ("HHT Complex LSTM (LO Aligned)", "LSTM_HHT_Complex", "long_only", True),
                ("Unaligned HHT Direct (LO)", "HHT_Direct", "long_only", False),
                ("Unaligned HHT RTE (LO)", "RTE_HHT_Complex", "long_only", False),
                ("Plain Trend RTE (LO Aligned)", "RTE_Plain", "long_only", True),
                ("Plain Trend LSTM (LO Aligned)", "LSTM_Plain", "long_only", True),
            ]

            for s_label, m_key, mode, req_al in bt_specs:
                pred_df = pd.DataFrame(preds_by_model[m_key])
                bt = backtest_overlapping_trend_alignment(
                    daily_simple_returns=simp_ret_df,
                    pred_trend_df=pred_df,
                    horizon=H,
                    index_ticker=index_ticker,
                    stock_tickers=stock_tickers,
                    mode=mode,
                    require_index_alignment=req_al,
                    include_index_sleeve=True,
                    cost_bps=10.0,
                )
                perf = compute_performance_stats(bt["net_returns"], bt["weights"], name=s_label)
                gross_perf = compute_performance_stats(bt["gross_returns"], bt["weights"], name=s_label)
                nw_bist = newey_west_alpha_test(bt["net_returns"].values, bist_bh.values, max_lags=H)
                nw_ew5 = newey_west_alpha_test(bt["net_returns"].values, ew5_bh.values, max_lags=H)

                perf["denomination"] = denom
                perf["horizon"] = H
                perf["gross_cagr_pct"] = gross_perf["cagr_pct"]
                perf["gross_sharpe"] = gross_perf["sharpe"]
                perf["ann_alpha_vs_bist_pct"] = nw_bist["ann_alpha_pct"]
                perf["beta_vs_bist"] = nw_bist["beta"]
                perf["t_alpha_vs_bist_hac"] = nw_bist["t_alpha_hac"]
                perf["p_alpha_vs_bist_hac"] = nw_bist["p_alpha_hac"]
                perf["ann_alpha_vs_ew5_pct"] = nw_ew5["ann_alpha_pct"]
                perf["t_alpha_vs_ew5_hac"] = nw_ew5["t_alpha_hac"]
                perf["p_alpha_vs_ew5_hac"] = nw_ew5["p_alpha_hac"]
                perf["t_mean_hac"] = nw_bist["t_mean_hac"]
                strategy_rows.append(perf)

                if H == 10 and s_label in [
                    "HHT Direct Phase (LO Aligned)",
                    "HHT Complex RTE (LO Aligned)",
                    "HHT Full RTE (LO Aligned)",
                    "HHT Complex LSTM (LO Aligned)",
                    "Unaligned HHT RTE (LO)",
                    "Plain Trend RTE (LO Aligned)",
                ]:
                    if denom == "TRY":
                        try_plot_curves[f"{s_label} [H=10]"] = bt["net_returns"]
                    else:
                        usd_plot_curves[f"{s_label} [H=10]"] = bt["net_returns"]

            print(f"  Completed {denom} Horizon H={H:2d}d in {time.perf_counter() - t_h0:.1f}s")

        # Add passive benchmarks once per denomination
        for b_label, b_ret in [("Equal-Weight Top-5 Buy & Hold", ew5_bh), ("BIST 100 (XU100.IS) Buy & Hold", bist_bh)]:
            b_perf = compute_performance_stats(b_ret, None, name=b_label)
            nw_self = newey_west_alpha_test(b_ret.values, bist_bh.values, max_lags=10)
            b_perf["denomination"] = denom
            b_perf["horizon"] = 0
            b_perf["gross_cagr_pct"] = b_perf["cagr_pct"]
            b_perf["gross_sharpe"] = b_perf["sharpe"]
            b_perf["ann_alpha_vs_bist_pct"] = nw_self["ann_alpha_pct"]
            b_perf["beta_vs_bist"] = nw_self["beta"]
            b_perf["t_alpha_vs_bist_hac"] = nw_self["t_alpha_hac"]
            b_perf["p_alpha_vs_bist_hac"] = nw_self["p_alpha_hac"]
            b_perf["ann_alpha_vs_ew5_pct"] = 0.0
            b_perf["t_alpha_vs_ew5_hac"] = 0.0
            b_perf["p_alpha_vs_ew5_hac"] = 1.0
            b_perf["t_mean_hac"] = nw_self["t_mean_hac"]
            strategy_rows.append(b_perf)
            if denom == "TRY":
                try_plot_curves[b_label] = b_ret
            else:
                usd_plot_curves[b_label] = b_ret

    f_df = pd.DataFrame(forecast_rows)
    s_df = pd.DataFrame(strategy_rows)

    # Compute Deflated Sharpe Ratio across all active trials within each denomination
    s_df["deflated_sr_prob"] = np.nan
    for denom in ["TRY", "USD"]:
        mask = (s_df["denomination"] == denom) & (s_df["horizon"] > 0)
        trial_srs = s_df.loc[mask, "sharpe"].tolist()
        for idx in s_df[mask].index:
            s_df.loc[idx, "deflated_sr_prob"] = deflated_sharpe_ratio(
                float(s_df.loc[idx, "sharpe"]), trial_srs, n_obs=test_days
            )

    f_df.to_csv(reports_dir / "trend_5y_forecast_timing.csv", index=False)
    s_df.to_csv(reports_dir / "trend_5y_strategy_stats.csv", index=False)

    print("\n[3/3] Generating 5-Year Trend Equity & Statistical Significance Charts...")
    plot_trend_study_figures(try_plot_curves, usd_plot_curves, s_df, fig_dir)

    for denom in ["TRY", "USD"]:
        print(f"\n=== 5-YEAR OUT-OF-SAMPLE TREND SUMMARY ({denom} DENOMINATION, NET OF 10 BPS) ===")
        sub = s_df[s_df["denomination"] == denom].sort_values("sharpe", ascending=False)
        cols = [
            "horizon",
            "strategy",
            "cagr_pct",
            "ann_vol_pct",
            "sharpe",
            "max_drawdown_pct",
            "ann_alpha_vs_bist_pct",
            "t_alpha_vs_bist_hac",
            "p_alpha_vs_bist_hac",
            "deflated_sr_prob",
        ]
        print(sub[cols].head(14).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print(f"\n5-Year Trend Study completed in {time.perf_counter() - t0_all:.1f}s.")


if __name__ == "__main__":
    main()
