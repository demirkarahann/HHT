# Multi-Market Hilbert-Huang Transform (`HHT`) Trend & Cash-Sweep Portfolio System (`v.1.1`)

Strictly leak-free empirical implementation and live trading engine for **multi-day (`10–20` trading-day) Hilbert-Huang Transform (`CEEMD` Low-Pass Velocity + Quadrature Phase-Lead)** equity timing paired with a **Volatility-Managed Gold (`GLD`) Idle-Cash Sweep** overlay, inspired by **Leung & Zhao (2021)** (`arXiv:2105.10871v1`).

Every backtest uses overlapping $1/H$ execution tranches, non-overlapping Pesaran-Timmermann timing tests, interest-bearing cash benchmarks (`13w` US T-Bills, BOJ call rate, ECB deposit rate), exposure-matched static controls, Newey-West HAC alpha/difference tests (`max_lags=20`), and causal cross-calendar decision-origin alignment across **three developed equity markets + Gold & 14-ETF diversification studies**:

1. **United States (`S&P 500 / ^GSPC` + 32 NYSE/NASDAQ Blue Chips + CME E-mini S&P 500 Futures)**
2. **Japan (`Nikkei 225 / ^N225` + 32 Tokyo Stock Exchange Blue Chips + OSE NK225 Futures)**
3. **Germany (`DAX 40 / ^GDAXI` + 32 Frankfurt XETRA Constituents + Eurex FDAX Futures)**
4. **Gold & 14-ETF Diversification (`GLD`, `DBMF`, `TLT`, `IEF`, `DBC`, `UUP`, + 8 international equity ETFs across `5Y` & `20Y` walk-forward)**

---

## Repository Layout

```text
HHT/
├── .github/workflows/daily_hht_signals.yml       # Automated Mon-Fri 23:30 TR cloud Telegram/Email alerts
├── CLOUD_ALERTS_SETUP.md                         # Step-by-step GitHub Actions + Telegram/Email setup guide
├── README.md                                     # Master project overview, findings & CLI guide
├── RELEASE_NOTES.md                              # Version changelog (v.1.1)
├── run.bat                                       # One-click / CLI Windows launcher (uses .venv)
├── requirements.txt                              # Full Python 3.12 research & PyTorch dependencies
├── requirements-live.txt                         # Minimal 5-package dependencies for fast cloud alerts
├── uv.toml                                       # Workspace configuration
├── paper/
│   └── Leung_Zhao_2021_2105.10871v1.pdf          # Original reference paper
├── src/                                          # Core mathematical, trend & multi-market portfolio library
│   ├── __init__.py                               # Workspace matplotlib cache config
│   ├── hht.py                                    # Mirror-anchored EMD, +/-w CEEMD, Hilbert spectrum, filters
│   ├── hht_runner.py                             # Multiprocess causal window & Direct Phase (H=10, H=20) runner
│   ├── models.py                                 # Base HHTLSTMNet & vectorized NumPy LSBoostRTE architectures
│   ├── trend_models.py                           # Purged multi-day models, overlapping tranches, HAC & PT tests
│   ├── strategy.py                               # Annualized portfolio return, excess risk, drawdown & turnover
│   ├── market_study.py                           # Unified market study, cross-calendar origin aligner & ETF simulator
│   ├── nikkei_data.py                            # Nikkei 225 + TSE + USDJPY data fetcher
│   └── us_de_data.py                             # US S&P 500 + German DAX + ^IRX + USDEUR data fetcher
├── scripts/                                      # Reproducible research studies & live trading entry points
│   ├── live_daily_signals.py                     # Daily live Yahoo Finance signal, 3-tier ETF menu & JSON
│   ├── send_daily_alert.py                       # Stdlib-only Telegram & Email notifier reading latest_summary.json
│   ├── run_cross_market_comparison.py            # Generates unified 3-market comparison CSVs & synthesis figure
│   ├── sp500/run_sp500_study.py                  # US S&P 500 + CME E-mini S&P 500 futures study
│   ├── dax40/run_dax40_study.py                  # German DAX 40 + Eurex FDAX futures study
│   ├── nikkei225/
│   │   ├── 01_run_nikkei_study.py                # Nikkei 225 5-year multi-day cash-aware study
│   │   └── 02_run_nikkei_futures_overlay.py      # OSE Nikkei 225 volatility-targeted futures overlay
│   ├── gold/run_gold_study.py                    # Gold (GLD, GC=F, Real UGL 2x) 5Y & 20Y HHT + 3-asset combo
│   └── diversification/run_diversifier_study.py  # 14-ETF multi-regime screening & 20Y walk-forward optimizer
├── data/                                         # Aligned historical prices, turnovers, rates & HHT caches
│   ├── rates/                                    # us_tbill_13w.csv, boj_policy_rate.csv, ecb_deposit_rate.csv
│   ├── sp500/                                    # ^GSPC + 32 US stocks & 5-year causal HHT cache
│   ├── nikkei225/                                # ^N225 + 32 TSE stocks, USDJPY & 5-year causal HHT cache
│   ├── dax40/                                    # ^GDAXI + 32 XETRA stocks, USDEUR & 5-year causal HHT cache
│   ├── gold/                                     # GLD, GC=F, UGL prices, ^IRX history & ~20Y HHT cache
│   └── diversification/                          # 2004-2026 prices for 14 ETFs + ^GSPC/^N225 & full HHT cache
├── results/                                      # Organized CSV tables, PNG figures & live daily outputs
│   ├── SUMMARY.md                                # Complete index of generated tables & figures
│   ├── live/                                     # Daily latest_recommendations.md, latest_summary.json & CSV
│   ├── cross_market/                             # 3-way master comparison tables & synthesis figure
│   ├── sp500/, nikkei225/, dax40/                # Exchange-level tables/ + figures/
│   ├── gold/                                     # tables/ + figures/ (5Y & 20Y Gold timing, UGL & 3-market combo)
│   └── diversification/                          # tables/ + figures/ (14-ETF audit, 5Y & 20Y walk-forward)
└── tests/                                        # Mathematical & strict zero-future-leakage unit tests
    ├── test_hht_leakfree.py                      # CEEMD reconstruction (<1e-12) & Direct Phase 0.0 leakage
    ├── test_trend_purged.py                      # Purged H=10-day multi-day horizon invariance (0.0 diff)
    └── test_full_framework_audit.py              # Splines, phase-sign, HAC, PT, cross-calendar & cash-sweep tests
```

---

## Key Empirical Findings (Frozen Parameters, Zero Re-Tuning)

### 1. Three-Exchange Equity Verdict (`5 Years, 1,250 Out-of-Sample Days`)

| Exchange (`Index + 32 Constituents`) | Non-Overlap PT $z$ (`H=10d`) | Non-Overlap PT $z$ (`H=20d`) | `HHT` vs `Plain Mom` ($p$) | Index B&H CAGR / Sharpe | Unlevered `HHT [H=10]` CAGR / Sharpe / MaxDD | CAPM $\alpha$ HAC $t$ ($p$) | `HHT` vs Static Mix HAC $t$ ($p$) | `Fixed 2.0x` Futures CAGR |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **USA (`S&P 500`, USD)** | **`+0.68` (`p=2e-5`)** | **`+0.59` (`p=1e-5`)** | **`t=+5.06` (`0.00002`)** | `9.62%` / `0.40` | **`15.19%` / `1.13` / `-9.3%`** | **`+2.84` (`0.0046`)** | **`+2.93` (`0.0034`)** | **`26.56%`** (`1.13` SR) |
| **Japan (`Nikkei 225`, JPY)** | **`+0.27` (`p=0.0288`)** | **`+0.31` (`p=0.0138`)** | **`t=+4.71` (`0.00005`)** | `15.89%` / `0.73` | **`12.84%` / `1.15` / `-8.6%`** | **`+2.31` (`0.0212`)** | `+1.92` (`0.0555`) | **`25.57%`** (`1.15` SR) |
| **Germany (`DAX 40`, EUR)** | **`+0.45` (`p=0.0002`)** | **`+0.30` (`p=0.0053`)** | **`t=+4.76` (`0.00004`)** | `10.17%` / `0.52` | `9.29%` / `0.70` / `-12.6%` | `+1.19` (`0.236`) | `+1.28` (`0.200`) | `15.55%` (`0.70` SR) |

- **Long-only vs. Long/Short:** Because the HHT score stays positive only `~34%` of days (stepping aside during slow market grinds, not predicting drops), symmetric shorting on `score <= 0` loses money across `2006–2026` (`+0.17%` 20Y CAGR at `1x`, `-3.62%` CAGR and `-90.1%` MaxDD at `2x`). **Long-or-Cash** is strictly superior.

---

### 2. Gold & 14-ETF Uncorrelated Diversification / Cash-Sweep Verdict
- **Standalone HHT timing does not generalize to macro assets:** Across all 14 tested ETFs (`GLD`, `DBMF`, `TLT`, `IEF`, `DBC`, `UUP`, plus 8 foreign equity ETFs), none pass Holm-Bonferroni timing significance (`p_holm = 1.00`), and Gold shows near-zero directional skill (`|z| <= 0.42`, `p >= 0.68`) across both `5Y` and `20Y`.
- **Idle-Cash Sweep solves under-utilization (`33% -> 90%` deployed) with zero margin (`sum(w_cap) <= 1.0`):** In `Option A` (`50/50` `SSO` + `EZJ`), `67%` of `$1,000` sits idle in `SGOV`. Giving `SSO` + `EZJ` `100%` first priority and sweeping leftover idle cash into **`1x GLD` (`VolMgr 15%` or `SMA-200`)** or **`1x DBMF`** boosts both CAGR and Sharpe across out-of-sample walk-forward splits (`Pre-5Y 2006–2021` and `Holdout-5Y 2021–2026`):

| Cash-Account Strategy (`sum(w_cap) <= 1.0`, Net `5 bps`) | Cap Deployed (`5Y` / `20Y`) | `5Y` CAGR | `5Y` Sharpe | `5Y` MaxDD | `20Y` CAGR (`2006–26`) | `20Y` Sharpe (`10 bps`) | `20Y` MaxDD |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `50/50` Baseline (`SSO` + `EZJ` + `SGOV`) | `33.0%` / `37.7%` | `23.11%` | `1.20` | `-16.66%` | `6.78%` | `0.34` | `-67.33%` |
| `Pooled 10-Slot` Baseline (`SSO` + `EZJ` + `SGOV`) | `48.7%` / `53.2%` | `25.35%` | `0.94` | `-26.87%` | `5.97%` | `0.29` | `-75.03%` |
| **`1. Best Overall — 50/50 + GLD Sweep (VolMgr 15% 1x)`** | **`90.3%` / `92.2%`** | **`32.79%`** | **`1.38`** | `-24.49%` | **`11.19%`** | **`0.51` (`0.47`)** | `-62.16%` |
| **`2. Best Aggressive — Pooled Queue + GLD Sweep (SMA-200 1x)`** | **`91.2%` / `88.2%`** | **`36.85%`** | **`1.20`** | `-28.80%` | `9.75%` | `0.41` (`0.38`) | `-72.81%` |
| **`3. Best Defensive — InvVol Parity + GLD (VolMgr 15% 1x)`** | `59.3%` / `61.7%` | `20.78%` | **`1.50`** | **`-12.27%`** | `7.90%` | **`0.55` (`0.51`)** | **`-40.60%`** |
| `CashSweep[50/50] + DBMF (SMA-200 1x)` *(6Y CTA history only)* | `75.0%` / *—* | `30.76%` | `1.46` | `-14.03%` | *`25.73%` (2020–26)* | *`1.27`* | *`-17.10%`* |

---

## Live `$1,000` ETF Portfolio Menu & Nightly Alerts

Running `scripts/live_daily_signals.py` generates a clean trading sheet ([latest_recommendations.md](file:///results/live/latest_recommendations.md) and [latest_summary.json](file:///results/live/latest_summary.json)) streamlined to **3 distinct tiers** (`sum(w_cap) <= 1.0`, zero margin, residual in `SGOV`):
- **`1. Best Overall — 50/50 + GLD Sweep (VolMgr 15%)`:** `50/50` `SSO` + `EZJ` (`H=10` HHT) + idle-cash sweep into `1x` `GLD` sized by `min(1.0, 15% / causal_vol)` + residual `SGOV` (`32.79%` 5Y CAGR, `1.38` 5Y Sharpe | `11.19%` 20Y CAGR, `0.51` 20Y Sharpe).
- **`2. Best Aggressive — Pooled Queue + GLD Sweep (SMA-200)`:** Pooled `10-Slot` queue concentrating up to `100%` into `SSO`/`EZJ` (`2x`) + idle-cash sweep into `1x` `GLD` gated by `SMA-200 [H=20]` + residual `SGOV` (`36.85%` 5Y CAGR — `#1` growth).
- **`3. Best Defensive — InvVol Parity + GLD (VolMgr 15%)`:** Causal inverse-volatility parity across `2x SSO`, `2x EZJ`, and `1x GLD` (`50%` cap per sleeve, `2.5%` rebalance deadband) + residual `SGOV` (`1.50` 5Y Sharpe & `-12.27%` MaxDD; `0.55` 20Y Sharpe & `-40.60%` MaxDD).

See [CLOUD_ALERTS_SETUP.md](file:///CLOUD_ALERTS_SETUP.md) for zero-cost automated Mon–Fri `23:30` TR Telegram & Email notifications via GitHub Actions.

---

## Quick Start Commands

```powershell
# 1. Get TODAY'S live trading recommendations & position sizes (fetches latest Yahoo Finance data):
.\run.bat live                                 # Default: S&P 500 + Nikkei 225 + Gold (GLD) Sweep ($1,000)
.\run.bat live --index-only                    # Fast index ETF mode (~10s, skips Top-20 stock tables)
.\run.bat live --markets all --capital 25000   # S&P 500 + Nikkei 225 + DAX 40 with custom capital

# 2. Preview Telegram & Email alerts locally without sending:
.\.venv\Scripts\python.exe scripts\send_daily_alert.py --dry-run

# 3. Double-click run.bat in Explorer OR run historical studies via CLI:
.\run.bat compare    # Regenerate 3-market comparison tables & synthesis figure
.\run.bat sp500      # Run US S&P 500 + CME E-mini S&P 500 futures study
.\run.bat dax        # Run German DAX 40 + Eurex FDAX futures study
.\run.bat nikkei     # Run Nikkei 225 + OSE NK225 futures study
.\run.bat gold       # Run Gold (GLD, GC=F, Real UGL 2x) 5Y & 20Y HHT study
.\run.bat diversify  # Run 14-ETF diversifier screening & 20Y walk-forward optimization study
.\run.bat test       # Run all 11 mathematical & zero-leakage verification tests
```
