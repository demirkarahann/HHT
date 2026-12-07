# Results Directory Index (Multi-Day `H=10` & `H=20` Trend Strategies)

All empirical outputs are organized by exchange (`sp500/`, `dax40/`, `nikkei225/`, `bist100/`) plus a unified `cross_market/` synthesis directory. Every figure and table is **100% out-of-sample, strictly causal (`origin = t - 1`), executed via low-turnover overlapping $1/H$ tranches (`H = 10` & `20` trading days), and net of proportional transaction costs and slippage** (`5 bps` one-way on US, Japan, and Germany with `3 bps` and `10 bps` stress tests; `10 bps` one-way on Turkey).

---

## 1. Cross-Market Synthesis (`results/cross_market/`)
- `cross_market_4way_summary.csv` — Master 4-exchange multi-day comparison (`USA S&P 500`, `Japan Nikkei 225`, `Germany DAX 40`, `Turkey BIST 100`): non-overlapping Pesaran-Timmermann timing (`H=10d` & `H=20d`) across constituents, standalone index Sharpe/CAGR/MaxDD, Newey-West HAC CAPM alpha, and exposure-matched static-mix difference tests.
- `cross_market_futures_summary.csv` — Side-by-side comparison of index futures strategies (`CME E-mini S&P 500`, `OSE Nikkei 225`, `Eurex FDAX`) across `Buy & Hold (1.0x)`, `Vol-Managed Always-Long`, `SMA-200 Vol-Target`, `HHT Unlevered`, `HHT Vol-Target 20%`, `HHT Fixed 2.0x`, and `Hybrid Top-20 + Futures`.
- `cross_market_synthesis_figure.png` — 4-panel visual comparison across all four exchanges.

## 2. United States — S&P 500 (`results/sp500/`)
- **Tables (`tables/`)**:
  - `sp500_5y_nonoverlap_timing.csv` — Non-overlapping Pesaran-Timmermann timing across `^GSPC` + 32 US blue chips (`H=10` & `H=20`).
  - `sp500_5y_cash_aware_summary.csv` & `sp500_5y_hac_diff_tests.csv` — 5-year cash-aware (`^IRX` 13w T-bill) performance across `N = 1, 5, 10, 20, 32`.
  - `sp500_voltarget_futures_summary.csv`, `sp500_voltarget_hac_diffs.csv`, `sp500_voltarget_cost_stress.csv` — CME E-mini S&P 500 futures leverage & `3/5/10 bps` cost stress.
- **Figures (`figures/`)**:
  - `sp500_fig1_ceemd_and_spectrum.png`, `sp500_fig2_5y_wealth_and_audit.png`, `sp500_fig3_voltarget_futures_overlay.png`.

## 3. Germany — DAX 40 (`results/dax40/`)
- **Tables (`tables/`)**:
  - `dax40_5y_nonoverlap_timing.csv` — Non-overlapping Pesaran-Timmermann timing across `^GDAXI` + 32 XETRA stocks (`H=10` & `H=20`).
  - `dax40_5y_cash_aware_summary.csv` & `dax40_5y_hac_diff_tests.csv` — 5-year cash-aware (`ECB deposit rate` in EUR; `13w T-bill` in USD) performance across `N = 1, 5, 10, 20, 32`.
  - `dax40_voltarget_futures_summary.csv`, `dax40_voltarget_hac_diffs.csv`, `dax40_voltarget_cost_stress.csv` — Eurex FDAX futures leverage & `3/5/10 bps` cost stress.
- **Figures (`figures/`)**:
  - `dax40_fig1_ceemd_and_spectrum.png`, `dax40_fig2_5y_wealth_and_audit.png`, `dax40_fig3_voltarget_futures_overlay.png`.

## 4. Japan — Nikkei 225 (`results/nikkei225/`)
- **Tables (`tables/`)**: `nikkei_5y_nonoverlap_timing.csv`, `nikkei_5y_cash_aware_summary.csv`, `nikkei_5y_hac_diff_tests.csv`, `nikkei_voltarget_jpy_summary.csv`, `nikkei_voltarget_usd_summary.csv`, `nikkei_voltarget_hac_diffs.csv`, `nikkei_voltarget_cost_stress.csv`.
- **Figures (`figures/`)**: `nikkei_fig1` through `nikkei_fig4_voltarget_futures_overlay.png`.

## 5. Turkey — BIST 100 (`results/bist100/`)
- **Tables (`tables/`)**: `trend_5y_forecast_timing.csv`, `trend_5y_strategy_stats.csv`, `expanded_stock_timing_skill.csv`, `expanded_breadth_scaling_stats.csv`, `cash_aware_filter_stats.csv`, `cash_aware_filter_diff_tests.csv`.
- **Figures (`figures/`)**: `fig1_bist100_ceemd_hht.png`, `fig2_energy_frequency_spectra.png`, `fig6_5y_trend_equity_try_and_usd.png`, `fig7_trend_statistical_significance.png`, `fig8_expanded_breadth_scaling.png`, `fig9_cash_aware_hht_vs_sma.png`.
