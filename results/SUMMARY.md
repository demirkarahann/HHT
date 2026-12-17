# Results Directory Index (`v.1.1`)

All empirical outputs are organized by study (`live/`, `cross_market/`, `sp500/`, `nikkei225/`, `dax40/`, `gold/`, `diversification/`). Every backtest is **100% out-of-sample, strictly causal (`origin = t - 1`), executed via low-turnover overlapping $1/H$ tranches (`H = 10` & `20` trading days), aligned by cross-calendar decision origin, and net of proportional transaction costs and slippage** (`5 bps` one-way, with `3 bps` and `10 bps` stress tests).

---

## 1. Live Daily Signals (`results/live/`)
- `latest_recommendations.md` — Formatted daily trading sheet featuring **`Option A+`** (`50/50` `SSO` + `EZJ` + `GLD` `VolMgr 15%` Cash-Sweep), **`Option A-SMA`** (`SMA-200` Cash-Sweep), and **`Option A`–`E`**.
- `latest_summary.json` — Structured JSON payload consumed by `scripts/send_daily_alert.py` for Telegram and Email delivery.
- `latest_stock_signals.csv` — Top-20 liquid stock alignment table (written when running without `--index-only`).

## 2. Three-Exchange Synthesis (`results/cross_market/`)
- `cross_market_3way_summary.csv` — Master 3-exchange multi-day comparison (`USA S&P 500`, `Japan Nikkei 225`, `Germany DAX 40`): non-overlapping Pesaran-Timmermann timing (`H=10d` & `H=20d`), standalone index Sharpe/CAGR/MaxDD, Newey-West HAC CAPM alpha, and exposure-matched static-mix difference tests.
- `cross_market_futures_summary.csv` — Side-by-side comparison of index futures strategies (`CME E-mini S&P 500`, `OSE Nikkei 225`, `Eurex FDAX`) across `Buy & Hold (1.0x)`, `Vol-Managed Always-Long`, `SMA-200 Vol-Target`, `HHT Unlevered`, `HHT Vol-Target 20%`, `HHT Fixed 2.0x`, and `Hybrid Top-20 + Futures`.
- `cross_market_synthesis_figure.png` — 4-panel visual comparison across USA, Japan, and Germany.

## 3. United States — S&P 500 (`results/sp500/`)
- **Tables (`tables/`)**: `sp500_5y_nonoverlap_timing.csv`, `sp500_5y_cash_aware_summary.csv`, `sp500_5y_hac_diff_tests.csv`, `sp500_voltarget_futures_summary.csv`, `sp500_voltarget_hac_diffs.csv`, `sp500_voltarget_cost_stress.csv`.
- **Figures (`figures/`)**: `sp500_fig1_ceemd_and_spectrum.png`, `sp500_fig2_5y_wealth_and_audit.png`, `sp500_fig3_voltarget_futures_overlay.png`.

## 4. Japan — Nikkei 225 (`results/nikkei225/`)
- **Tables (`tables/`)**: `nikkei_5y_nonoverlap_timing.csv`, `nikkei_5y_cash_aware_summary.csv`, `nikkei_5y_hac_diff_tests.csv`, `nikkei_voltarget_jpy_summary.csv`, `nikkei_voltarget_usd_summary.csv`, `nikkei_voltarget_hac_diffs.csv`, `nikkei_voltarget_cost_stress.csv`.
- **Figures (`figures/`)**: `nikkei_fig1` through `nikkei_fig4_voltarget_futures_overlay.png`.

## 5. Germany — DAX 40 (`results/dax40/`)
- **Tables (`tables/`)**: `dax40_5y_nonoverlap_timing.csv`, `dax40_5y_cash_aware_summary.csv`, `dax40_5y_hac_diff_tests.csv`, `dax40_voltarget_futures_summary.csv`, `dax40_voltarget_hac_diffs.csv`, `dax40_voltarget_cost_stress.csv`.
- **Figures (`figures/`)**: `dax40_fig1_ceemd_and_spectrum.png`, `dax40_fig2_5y_wealth_and_audit.png`, `dax40_fig3_voltarget_futures_overlay.png`.

## 6. Gold Evaluation (`results/gold/`)
- **Tables (`tables/`)**: `gold_timing_audit.csv`, `gold_cash_aware_summary.csv`, `gold_hac_diff_tests.csv`, `gold_portfolio_combo_5y.csv`, `gold_portfolio_correlations_5y.csv`.
- **Figures (`figures/`)**: `gold_hht_study.png` (`5Y` & `20Y` wealth, underwater drawdowns, 3-market combo & HAC `t`-stats).

## 7. 14-ETF Diversification & Walk-Forward Optimization (`results/diversification/`)
- **Tables (`tables/`)**:
  - `candidate_standalone_audit.csv` — Non-overlapping PT timing (`+ Holm-Bonferroni` p-values), Sharpe, correlations, and 2008 / 2020 / 2022 crisis drawdowns across all 14 ETFs (`5Y` & `Full Inception`).
  - `portfolio_optimization_5y.csv` — Complete `5Y` (`2021–2026`) cash-account (`sum(w_cap) <= 1.0`) leaderboard across `Core-Sat 40/40/20`, `Equal 33/33/33`, `3-Mkt Pooled`, `CashSweep`, and `InvVol Parity`.
  - `portfolio_walkforward_20y_validation.csv` — Out-of-sample `Pre-5Y (2006–2021)` vs `Holdout-5Y (2021–2026)` vs `Full 20Y (2006–2026)` walk-forward & `10 bps` cost stress validation.
- **Figures (`figures/`)**: `diversifier_portfolio_study.png`.
