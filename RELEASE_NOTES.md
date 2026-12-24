# Release Notes — `v.1.1` (`2026-12-17`)

## Highlights
`v.1.1` upgrades the HHT Multi-Day framework from a 2-market equity system (`S&P 500 + Nikkei 225`) into a **streamlined 3-tier equity + Gold (`GLD`) portfolio engine** (`Best Overall`, `Best Aggressive`, `Best Defensive`), backed by a full 20-year (`2006–2026`) Gold & 14-ETF walk-forward diversification study, strict cross-calendar decision-origin alignment, and a cleaned-up codebase with BIST 100 retired.

---

## What's New

### 1. Live Signals & Automated Cloud Alerts (Streamlined 3-Tier Menu)
- Streamlined the `$1,000` ETF Portfolio Menu in `scripts/live_daily_signals.py` down to the 3 validated winners (`sum(w_cap) <= 1.0`, zero margin, residual in `SGOV`):
  1. **`1. Best Overall — 50/50 + GLD Sweep (VolMgr 15%)`**: `50/50` `SSO` + `EZJ` (`H=10` HHT) + idle-cash sweep into `1x GLD` sized via `min(1.0, 15% / causal_vol)` + residual `SGOV`.
  2. **`2. Best Aggressive — Pooled Queue + GLD Sweep (SMA-200)`**: Pooled `10-Slot` queue concentrating up to `100%` into `SSO`/`EZJ` (`2x`) + idle-cash sweep into `1x GLD` gated by `SMA-200 [H=20]` + residual `SGOV`.
  3. **`3. Best Defensive — InvVol Parity + GLD (VolMgr 15%)`**: Causal inverse-volatility parity across `2x SSO`, `2x EZJ`, and `1x GLD` (`50%` cap per sleeve, `2.5%` rebalance deadband) + residual `SGOV`.
- Updated `scripts/send_daily_alert.py` so Telegram HTML, email subject lines, plain-text fallback, and styled HTML email tables display the `Gold Sweep (GLD)` overlay status and `Gold ETF` allocation column cleanly.

### 2. Gold (`5Y` & `20Y`) and 14-ETF Diversification Studies
- Added `scripts/gold/run_gold_study.py`: evaluates `GLD`, `GC=F`, and real `UGL` (`2x`) over `5Y` (`1,250` days) and `Full_20Y` (`2006–2026`, `5,253` days), confirming Gold has no standalone 10–20d HHT timing skill (`|z| <= 0.42`, `p >= 0.68`) while lowering portfolio variance via near-zero correlation (`r ~ 0.03–0.05`).
- Added `scripts/diversification/run_diversifier_study.py`: screens 14 liquid US-listed ETFs (`EWG`, `FEZ`, `EWU`, `INDA`, `EWY`, `EWT`, `EWA`, `EWZ`, `GLD`, `TLT`, `IEF`, `DBC`, `DBMF`, `UUP`) with Holm-Bonferroni correction and tests 5 cash-account portfolio architectures across `Pre-5Y (2006–2021)` and `Holdout-5Y (2021–2026)`:
  - **`CashSweep[50/50] + GLD (VolMgr 15% 1x)` (`Option A+`)**: raises `5Y` CAGR `23.11% -> 32.79%`, `5Y` Sharpe `1.20 -> 1.38`, capital deployed `33.0% -> 90.3%`, and `20Y` CAGR `6.78% -> 11.19%` (`0.51` Sharpe, `p = 0.04` vs `50/50`).
  - **`InvVol Parity + GLD (VolMgr 15% 1x)`**: achieves `1.50` `5Y` Sharpe (`-12.27%` MaxDD) and `0.55` `20Y` Sharpe (`-40.60%` MaxDD, cutting 2008 GFC loss from `-63.0% -> -35.3%`).
  - **`CashSweep[50/50] + DBMF (SMA-200 1x)`**: achieves `30.76%` `5Y` CAGR, `1.46` Sharpe, and `+17.06%` in the 2022 bear market (shorter `2020–2026` history).

### 3. Mathematical & Engineering Hardening
- **Eliminated cross-calendar US-holiday lookahead:** Added `align_scores_by_decision_origin` in `src/market_study.py` so foreign-exchange signals (e.g., Tokyo trading on US holidays) map strictly by decision-origin timestamp `<= prev_us_date`.
- **Unified multi-sleeve cash-ETF simulator:** Added `simulate_cash_etf_portfolio` in `src/market_study.py` enforcing `w_cap >= 0` and `sum(w_cap) <= 1.0` across mixed `1x` and `2x` ETFs.
- **Worker process & environment stability:** Moved `torch`/`src.models` imports inside the LSTM/RTE functions in `src/trend_models.py`, moved `matplotlib`/`scipy.stats` out of top-level worker paths in study scripts, and consolidated multi-ticker extraction into single pools to avoid Windows pagefile spikes.

### 4. Repository Cleanup & Organization
- **Removed BIST 100:** Deleted `scripts/bist100/`, `data/bist100/`, `data/rates/cbrt_policy_rate.csv`, `results/bist100/`, `src/data_loader.py`, and `src/plotting.py`, and updated `scripts/run_cross_market_comparison.py` (`cross_market_3way_summary.csv`) and `run.bat`.
- **Standardized filenames & shared helpers:** Renamed `run_us_sp500_study.py -> run_sp500_study.py`, `run_de_dax_study.py -> run_dax40_study.py`, and `run_diversifier_optimization.py -> run_diversifier_study.py`; promoted shared Yahoo/alignment/simulation helpers into `src/market_study.py`.

---

## Verification (`run.bat test`)
- **11 / 11 checks passing** across `tests/test_hht_leakfree.py`, `tests/test_trend_purged.py`, and `tests/test_full_framework_audit.py` (including new tests for Gold cross-calendar decision-origin causality, multi-sleeve `1x`/`2x` capital-budget invariants, and live `GLD` cash-sweep zero-drift & `$1,000` conservation).
