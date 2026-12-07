# Project Memory & Agent Guidelines — Multi-Market HHT (`c:\Users\adkar\Documents\proje\HHT`)

*(Note: This workspace was renamed from `HHT - Bist100` to `HHT` after deprecating the 1-day model and focusing live trading on S&P 500 + Nikkei 225.)*

---

## 1. Research Summary & Frozen Protocol Scope
- **Core Signal**: Strictly leak-free Multi-Day **CEEMD + Hilbert Direct Phase** (`H = 10` & `20` trading-day overlapping $1/H$ execution tranches) adapted from Leung & Zhao (2021), `arXiv:2105.10871v1`.
- **1-Day HHT Permanently Removed**: All 1-day HHT ML code, caches, figures, and scripts were intentionally deleted (1-day direction tested as an out-of-sample coin flip ~50%). **Do not reintroduce 1-day HHT.**
- **4-Market 5-Year (`1,250` OOS Days) Frozen Verdict** (`results/SUMMARY.md` & `results/cross_market/`):
  1. **USA (`S&P 500 / ^GSPC`) — PRIMARY EDGE**: Non-overlapping PT `H=10` `p = 2e-5`, `H=20` `p = 1e-5`; unlevered `[H=10]` `15.19%` CAGR / `1.13` Sharpe vs `9.62%` / `0.40` B&H; CAPM $\alpha$ HAC `t = +2.84 (p = 0.0046)`; vs Static Mix `t = +2.93 (p = 0.0034)`; `Fixed 2.0x` `26.56%` CAGR.
  2. **Japan (`Nikkei 225 / ^N225`) — CONFIRMED EDGE**: Non-overlapping PT `H=20` `p = 0.0138`, `H=10` `p = 0.0288`; unlevered JPY `12.84%` CAGR / `1.15` Sharpe vs `0.73` B&H; CAPM $\alpha$ HAC `t = +2.31 (p = 0.0212)`; `Fixed 2.0x` `25.57%` JPY CAGR.
  3. **Germany (`DAX 40 / ^GDAXI`) — SECONDARY / DEFENSIVE**: Stock timing significant (`H=10` `p = 0.0002`), index risk-adjusted Sharpe `0.70` vs `0.52` B&H (`-12.6%` vs `-25.3%` MaxDD), but index CAPM alpha sub-significant (`t = +1.19, p = 0.236`).
  4. **Turkey (`BIST 100 / XU100.IS`, Real USD) — TRUE NULL**: `t = -0.05` to `-0.20 (p > 0.80)`. Retained only as the negative control in `results/cross_market/` and `scripts/bist100/`.

---

## 2. User Trading Profile & Output Preferences
- **Account Size & Markets**: **`$1,000 USD`** base capital trading **Index ETFs ONLY** on **`S&P 500` + `Nikkei 225`** (individual stocks in Section 4 are research-only / optional, never what the user actively trades).
- **Preferred ETF Instruments**:
  - **S&P 500**: `SSO` (`2x`) or `SPY`/`VOO` (`1x`).
  - **Nikkei 225**: `EZJ` (`2x` Unhedged USD) or `DXJ`/`1321.T` (`1x` FX-hedged / TSE).
  - **Free Cash**: `SGOV` / `BIL` (13-week US T-Bills).
- **Portfolio Rules & Simplifications**:
  - Track both **Option A: Fixed `50/50` Sleeve Cap** (smoother Sharpe, lower drawdown) and **Option B: Pooled `10-Slot` Queue** (eliminates single-market cash bottleneck for higher 5Y compounded growth), plus **Option C: S&P Vol-Adjusted `2x`**, **Option D: S&P Fixed `2x`**, and **Option E: S&P Unlevered `1x`**.
  - When modeling USD-based `S&P + Nikkei` accounts for the user, credit **13w US T-bill interest on uninvested free USD cash only** and assume **zero yen repo / BOJ interest** unless asked otherwise.
- **Timezone & Alert Schedule**: User is in **Turkey (`UTC+3`)**. Daily signal runs target **`23:30` local time (`20:30 UTC`)** Mon–Fri (just before US market close).
- **Communication & Output Style**: Keep explanations concise and plain-English (`NO TRADE — Keep $X` rather than ambiguous `HOLD`). In Markdown responses and sheets, wrap literal dollar amounts in backticks (`$1,000`) so KaTeX does not misparse pairs of `$` as math.

---

## 3. Mathematical & Engineering Invariants (Do Not Break)
- **Frozen Direct Phase Signal (`src/hht.py`, `src/hht_runner.py`, `scripts/live_daily_signals.py`)**:
  - Causal 300-day rolling log-price window (`end_pos - 299 : end_pos + 1`).
  - `compute_hht(..., n_imfs=6, n_trials=6, noise_ratio=0.15, freq_smooth_method="savgol")` with plateau-aware `_find_local_extrema`, Rilling (2003) mirror knots, and `CubicSpline(..., bc_type="not-a-knot", extrapolate=False)`.
  - Low-pass modes `IMFs[3:] + residual`; `vol = std(diff(x_win)) + 1e-6`; `quad = -0.35*(c_hat[2,-1]/std(c_hat[2])) - 0.35*(c_hat[3,-1]/std(c_hat[3]))`; `score_h10 = (x_low4[-1] - x_low4[-11]) / (vol*sqrt(10)) + quad`. Signal active iff `score_h10 > 0`.
  - **Preserve exact signatures** of `_worker_detailed_hht_window` and `_deterministic_window_seed` in `scripts/live_daily_signals.py` (`tests/test_full_framework_audit.py` imports them directly).
  - Never revert `_deterministic_window_seed(ticker, calendar_date)` back to a loop-index seed (date-anchored CRC32 guarantees zero day-to-day drift between yesterday's `Target %` and today's `Prev %`).
- **Windows Shell Constraints**:
  - PowerShell `ExecutionPolicy` is `Restricted`, so `.venv\Scripts\Activate.ps1` is blocked. Always execute Python via **`.\.venv\Scripts\python.exe`** or **`.\run.bat`** (Windows `cmd` wrapper).
  - Use PowerShell-compatible commands (no `&&` in Windows PowerShell 5.1). Do not pollute `src/market_study.py` or `src/hht_runner.py` with top-level `torch` imports before `ProcessPoolExecutor`.
- **Verification Tests (`.\run.bat test`)**:
  1. `tests/test_hht_leakfree.py` — CEEMD reconstruction (`< 1e-12`) & zero future leakage on `HHT Direct Phase [H=10, H=20]`.
  2. `tests/test_trend_purged.py` — Strictly purged `H=10` horizon invariance (`0.0` diff under massive future price shock).
  3. `tests/test_full_framework_audit.py` — CubicSpline mirror knots, plateau extrema, NaN/Inf guards, Hilbert phase-sign (`H[cos] = +sin`), Newey-West HAC vs `statsmodels`, Pesaran-Timmermann drift adjustment, `2x` ETF/Futures accounting identity, and live seed invariance.

---

## 4. Cloud Automation & Planned Next Steps
- **Automated Nightly Phone/Email Alerts (GitHub Actions)**:
  - `scripts/live_daily_signals.py --index-only --capital 1000` computes index-only signals in seconds and emits `results/live/latest_recommendations.md` + `results/live/latest_summary.json` (+ `latest_stock_signals.csv` when stocks are included).
  - `scripts/send_daily_alert.py` (zero external deps, stdlib only) reads `results/live/latest_summary.json` and dispatches **Telegram** HTML and/or styled **HTML Email**. Supports `--dry-run` and `--require-channel`.
  - `.github/workflows/daily_hht_signals.yml` runs Mon–Fri at `30 20 * * 1-5` (`23:30` Turkey Time) using lightweight `requirements-live.txt` (5 packages, no PyTorch). Setup guide: `CLOUD_ALERTS_SETUP.md`.
- **Agreed Next-Step Roadmap** (strictly avoiding parameter curve-fitting):
  1. **20-Year Stress Test (`2006–2026`) + Next-Open Execution**: Validate frozen S&P 500 & Nikkei 225 through 2008 GFC, 2015–2016 chop, 2018 Q4, and 2020 COVID (comparing close vs next-day open execution).
  2. **Real Historical ETF Backtest**: Test actual `SSO`, `EZJ`, `DXJ`, and `SGOV` prices (capturing real swap financing, expense ratios, and US-hour FX/trading alignment).
  3. **Risk & Asset Extensions (Only If Validated Out-of-Sample)**: Inverse-volatility parity across S&P (`~20–26%` vol) vs Nikkei (`~30–36%` vol), plus testing the frozen HHT score on uncorrelated macro ETFs (`GLD`, `TLT`) and half-sizing (`0.5x`) in Early Trough mode (`Slope < 0`, `Score > 0`).
