# Multi-Market Hilbert-Huang Transform (HHT) Trend-Alignment & Futures Study

Strictly leak-free empirical implementation and four-exchange study of **multi-day (`10–20` trading-day) Hilbert-Huang Transform (`CEEMD` Low-Pass Velocity + Quadrature Phase-Lead)** strategies inspired by **Leung & Zhao (2021)** (`arXiv:2105.10871v1`), evaluated with overlapping $1/H$ execution tranches, non-overlapping Hodrick / Pesaran-Timmermann timing tests, interest-bearing cash benchmarks, exposure-matched static controls, and causal volatility-targeted index futures overlays across **four global stock exchanges**:

1. **United States (`S&P 500 / ^GSPC` + 32 NYSE/NASDAQ Blue Chips + CME E-mini S&P 500 Futures)**
2. **Japan (`Nikkei 225 / ^N225` + 32 Tokyo Stock Exchange Blue Chips + OSE NK225 Futures)**
3. **Germany (`DAX 40 / ^GDAXI` + 32 Frankfurt XETRA Constituents + Eurex FDAX Futures)**
4. **Turkey (`BIST 100 / XU100.IS` + 41 Borsa Istanbul Constituents, Nominal TRY & Real USD)**

---

## Clean Repository Layout

```text
HHT - Bist100/
├── README.md                                  # Master project overview & CLI guide
├── run.bat                                    # One-click / CLI Windows launcher (uses .venv)
├── requirements.txt                           # Pinned Python 3.12 dependencies
├── uv.toml                                    # Workspace configuration
├── paper/
│   └── Leung_Zhao_2021_2105.10871v1.pdf       # Original reference paper
├── src/                                       # Core mathematical, trend & backtesting library
│   ├── __init__.py                            # Workspace matplotlib cache config
│   ├── hht.py                                 # Mirror-anchored EMD, +/-w CEEMD, Hilbert spectrum, filters
│   ├── hht_runner.py                          # Multiprocess causal window & Direct Phase (H=10, H=20) runner
│   ├── models.py                              # Base HHTLSTMNet & vectorized NumPy LSBoostRTE architectures
│   ├── trend_models.py                        # Purged multi-day models, overlapping tranches, HAC & PT tests
│   ├── strategy.py                            # Annualized portfolio return, risk, drawdown & turnover stats
│   ├── plotting.py                            # Multiscale CEEMD & Hilbert energy-frequency spectral plots
│   ├── market_study.py                        # Unified multi-market cash-aware & futures vol-target engine
│   ├── data_loader.py                         # BIST 100 data fetcher & loader
│   ├── nikkei_data.py                         # Nikkei 225 + TSE + USDJPY data fetcher
│   └── us_de_data.py                          # US S&P 500 + German DAX + ^IRX + USDEUR data fetcher
├── scripts/                                   # Reproducible multi-day market & live signal entry points
│   ├── live_daily_signals.py                  # Daily live Yahoo Finance signal & trade-sizing generator
│   ├── run_cross_market_comparison.py         # Generates unified 4-market comparison CSVs & synthesis figure
│   ├── sp500/
│   │   └── run_us_sp500_study.py              # US S&P 500 + CME E-mini S&P 500 futures study (~5s cached)
│   ├── dax40/
│   │   └── run_de_dax_study.py                # German DAX 40 + Eurex FDAX futures study (~5s cached)
│   ├── nikkei225/
│   │   ├── 01_run_nikkei_study.py             # Nikkei 225 5-year multi-day cash-aware study
│   │   └── 02_run_nikkei_futures_overlay.py   # OSE Nikkei 225 volatility-targeted futures overlay
│   └── bist100/
│       ├── 01_run_5y_trend_study.py           # BIST 100 5-year purged multi-day (5, 10, 20d) TRY & USD study
│       ├── 02_run_expanded_breadth.py         # BIST 100 41-stock dynamic breadth scaling study
│       └── 03_run_cash_aware_filter.py        # BIST 100 CBRT repo / US T-bill cash-aware SMA-200 benchmark
├── data/                                      # Aligned historical price/turnover panels, rates & 5y caches
│   ├── rates/                                 # us_tbill_13w.csv, ecb_deposit_rate.csv, boj_policy_rate.csv, cbrt_policy_rate.csv
│   ├── sp500/                                 # ^GSPC + 32 US stocks & 5-year causal HHT Direct Phase cache
│   ├── dax40/                                 # ^GDAXI + 32 XETRA stocks, USDEUR & 5-year causal HHT cache
│   ├── nikkei225/                             # ^N225 + 32 TSE stocks, USDJPY & 5-year causal HHT cache
│   └── bist100/                               # XU100.IS + 41 BIST stocks, USDTRY & 5-year causal HHT caches
├── results/                                   # Cleanly organized multi-day CSV tables & PNG figures
│   ├── SUMMARY.md                             # Complete index of generated tables & figures across all 4 markets
│   ├── cross_market/                          # 4-way master comparison tables & synthesis figure
│   ├── sp500/                                 # tables/ + figures/
│   ├── dax40/                                 # tables/ + figures/
│   ├── nikkei225/                             # tables/ + figures/
│   └── bist100/                               # tables/ + figures/
└── tests/                                     # Mathematical & strict zero-future-leakage unit tests
    ├── test_hht_leakfree.py                   # CEEMD reconstruction (<1e-12) & multi-day Direct Phase 0.0 leakage
    └── test_trend_purged.py                   # Purged H=10-day multi-day horizon invariance (0.0 diff)
```

---

## Four-Market Multi-Day Headline Verdict (`5 Years, 1,250 Out-of-Sample Days`, Frozen Parameters)

| Exchange (`Index + Constituents`) | Non-Overlap PT $z$ (`H=10d`) | Non-Overlap PT $z$ (`H=20d`) | `HHT` vs `Plain Mom` ($p$) | Index B&H CAGR / Sharpe | Unlevered `HHT [H=10]` CAGR / Sharpe / MaxDD | CAPM $\alpha$ HAC $t$ ($p$) | `HHT` vs Static Mix HAC $t$ ($p$) | `Fixed 2.0x` Futures CAGR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **USA (`S&P 500`, USD)** | **`+0.68` (`p=2e-5`)** | **`+0.59` (`p=1e-5`)** | **`t=+5.06` (`0.00002`)** | `9.62%` / `0.40` | **`15.19%` / `1.13` / `-9.3%`** | **`+2.84` (`0.0046`)** | **`+2.93` (`0.0034`)** | **`26.56%`** (`1.13` SR) |
| **Japan (`Nikkei 225`, JPY)** | **`+0.27` (`p=0.0288`)** | **`+0.31` (`p=0.0138`)** | **`t=+4.71` (`0.00005`)** | `15.89%` / `0.73` | **`12.84%` / `1.15` / `-8.6%`** | **`+2.31` (`0.0212`)** | **`+1.92` (`0.0555`)** | **`25.57%`** (`1.15` SR) |
| **Germany (`DAX 40`, EUR)** | **`+0.45` (`p=0.0002`)** | **`+0.30` (`p=0.0053`)** | **`t=+4.76` (`0.00004`)** | `10.17%` / `0.52` | `9.29%` / `0.70` / `-12.6%` | `+1.19` (`0.236`) | `+1.28` (`0.200`) | `15.55%` (`0.70` SR) |
| **Turkey (`BIST 100`, Real USD)** | `-0.08` (`p=0.439`) | `-0.04` (`p=0.653`) | `t=+0.31` (`0.762`) | `9.40%` / `0.32` | `6.06%` / `0.21` / `-25.5%` | `-0.05` (`0.961`) | `-0.20` (`0.843`) | — |

---

## Quick Start Commands

```powershell
# 1. Get TODAY'S live trading recommendations & position sizes (fetches latest Yahoo Finance data):
.\run.bat live                                 # Default: S&P 500 + Nikkei 225 ($10,000 reference capital)
.\run.bat live --markets all --capital 25000   # S&P 500 + Nikkei 225 + DAX 40 with custom capital

# 2. Double-click run.bat in Explorer OR run historical studies via CLI (~5 seconds per cached study):
.\run.bat compare    # Regenerate 4-market comparison tables & synthesis figure
.\run.bat sp500      # Run US S&P 500 + CME E-mini S&P 500 futures study
.\run.bat dax        # Run German DAX 40 + Eurex FDAX futures study
.\run.bat nikkei     # Run Nikkei 225 + OSE NK225 futures study
.\run.bat bist       # Run BIST 100 cash-aware filter benchmark
.\run.bat test       # Run mathematical & zero-leakage verification tests
```
