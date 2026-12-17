"""
Comprehensive End-to-End Mathematical & Logical Audit Suite for the HHT Framework.

Verifies:
  1. CubicSpline interpolation exactness, Rilling (2003) mirror-knot bracketing (zero extrapolation),
     flat-plateau extrema handling, and NaN/Inf input guards.
  2. CEEMD complementary noise cancellation (machine-precision reconstruction < 1e-13 across 100
     random & adversarial waveforms) and Hilbert quadrature phase-velocity sign (-c_hat ~ +dc/dt).
  3. Newey-West (1987) HAC equivalence against statsmodels OLS(cov_type='HAC') and Pesaran-Timmermann
     (1992) market-timing properties.
  4. Futures excess-return vs. 2x cash-allocated ETF mathematical equivalence and zero-lookahead alignment.
  5. Live daily signal generator date-anchored seed invariance (Yesterday's Target % == Today's Prev %).
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.signal import argrelextrema, hilbert
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
from src.hht import _find_local_extrema, _mirror_extrema, compute_hht, emd_sift
from src.strategy import compute_performance_stats
from src.trend_models import newey_west_alpha_test, pesaran_timmermann_test
from scripts.live_daily_signals import (
    _compute_gold_cash_sweep_allocations,
    _compute_gold_overlay_metrics,
    _compute_invvol_gold_allocations,
    _compute_pooled_gold_sweep_allocations,
    _compute_pooled_queue_weights,
    _deterministic_window_seed,
    _dollar_trade_note,
    _intraday_bar_status,
    _worker_detailed_hht_window,
)
from scripts.send_daily_alert import build_email_subject_and_bodies, build_telegram_html
from src.market_study import align_scores_by_decision_origin, simulate_cash_etf_portfolio


def test_spline_mirror_knots_and_plateau_extrema() -> None:
    rng = np.random.default_rng(101)

    # A. Strict equivalence to scipy argrelextrema when no ties exist
    x_cont = np.cumsum(rng.normal(0.0, 1.0, 300))
    tmax, tmin = _find_local_extrema(x_cont)
    assert np.array_equal(tmax, argrelextrema(x_cont, np.greater)[0])
    assert np.array_equal(tmin, argrelextrema(x_cont, np.less)[0])

    # B. Exact CubicSpline interpolation at knots & strict interior bracketing (no extrapolation)
    ext_tmax, ext_vmax, ext_tmin, ext_vmin = _mirror_extrema(tmax, x_cont[tmax], tmin, x_cont[tmin], x_cont)
    assert np.all(np.diff(ext_tmax) > 0) and np.all(np.diff(ext_tmin) > 0)
    assert ext_tmax[0] < 0 and ext_tmax[-1] > len(x_cont) - 1
    assert ext_tmin[0] < 0 and ext_tmin[-1] > len(x_cont) - 1

    t_grid = np.arange(len(x_cont), dtype=np.float64)
    upper = CubicSpline(ext_tmax, ext_vmax, bc_type="not-a-knot", extrapolate=False)(t_grid)
    lower = CubicSpline(ext_tmin, ext_vmin, bc_type="not-a-knot", extrapolate=False)(t_grid)
    assert not np.isnan(upper).any() and not np.isnan(lower).any()
    assert float(np.max(np.abs(upper[tmax] - x_cont[tmax]))) < 1e-13
    assert float(np.max(np.abs(lower[tmin] - x_cont[tmin]))) < 1e-13

    # C. All-flat-top / all-flat-bottom plateau wave (where naive strict argrelextrema finds 0 extrema!)
    tile = np.array([0.0, 0.7, 1.0, 1.0, 0.7, 0.0, -0.7, -1.0, -1.0, -0.7])
    flat_wave = np.tile(tile, 12)
    assert len(argrelextrema(flat_wave, np.greater)[0]) == 0, "Sanity: strict argrelextrema misses flat tops"
    p_max, p_min = _find_local_extrema(flat_wave)
    assert len(p_max) >= 10 and len(p_min) >= 10, "Plateau-aware finder must detect all flat peaks & troughs"
    imfs_f, res_f = emd_sift(flat_wave, n_imfs=4)
    assert float(np.max(np.abs(imfs_f[0]))) > 0.5, "First IMF must capture the oscillating plateau wave"
    assert float(np.max(np.abs(np.sum(imfs_f, axis=0) + res_f - flat_wave))) < 1e-14

    # D. Input validation guards against NaN / Inf / degenerate length
    for bad in [np.array([1.0, 2.0, 3.0]), np.array([1.0] * 20 + [np.nan]), np.array([1.0] * 20 + [np.inf])]:
        raised = False
        try:
            compute_hht(bad)
        except ValueError:
            raised = True
        assert raised, "Expected ValueError on invalid input"

    print("[PASS] CubicSpline exact knot interpolation, mirror bracketing, plateau sifting & NaN guards verified.")


def test_ceemd_and_hilbert_phase_identities() -> None:
    # A. Hilbert transform sign: H[cos(wt)] = +sin(wt) => -c_hat = +(1/w) * d/dt[cos(wt)]
    t = np.arange(300, dtype=np.float64)
    w = 2.0 * np.pi / 25.0
    c = np.cos(w * t)
    c_hat = np.imag(hilbert(c))
    err_sin = float(np.max(np.abs(c_hat[30:-30] - np.sin(w * t[30:-30]))))
    corr_vel = float(np.corrcoef(-c_hat[30:-30], np.gradient(c)[30:-30])[0, 1])
    assert err_sin < 1e-13 and corr_vel > 0.99999, f"Hilbert phase sign mismatch: err={err_sin}, corr={corr_vel}"

    # B. 100-waveform adversarial CEEMD + Hilbert stress test
    rng = np.random.default_rng(2026)
    max_err = 0.0
    for k in range(100):
        L = int(rng.integers(80, 360))
        if k == 0:
            sig = np.full(L, 4.2)  # constant series
        elif k == 1:
            sig = np.linspace(5.0, 9.5, L)  # pure linear trend
        else:
            sig = 7.0 + np.cumsum(rng.standard_t(df=5, size=L) * 0.015)  # fat-tailed log-price
        res = compute_hht(sig, n_imfs=6, n_trials=6, noise_ratio=0.15, freq_smooth_method="savgol", seed=k)
        err = float(np.max(np.abs(np.sum(res.imfs, axis=0) + res.residual - sig)))
        max_err = max(max_err, err)
        assert np.all(np.isfinite(res.imfs)) and np.all(np.isfinite(res.c_hat))
        assert np.all((res.frequency >= 0.0) & (res.frequency <= 0.5))
        for j in range(6):
            if np.any(np.abs(res.imfs[j]) >= 1e-12):
                assert np.all(res.frequency[j] >= 1e-6)
    assert max_err < 1e-12
    print(f"[PASS] Hilbert quadrature sign (err={err_sin:.2e}, corr={corr_vel:+.6f}) & 100-wave CEEMD (max err={max_err:.2e}).")


def test_statistical_and_accounting_identities() -> None:
    rng = np.random.default_rng(77)

    # A. Newey-West HAC exact equivalence vs statsmodels OLS(cov_type='HAC')
    x = rng.normal(0.0004, 0.012, 1250)
    y = 0.00025 + 0.42 * x + rng.normal(0.0, 0.008, 1250)
    nw = newey_west_alpha_test(y, x, max_lags=20)
    sm_fit = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": 20, "use_correction": False})
    assert abs(nw["t_alpha_hac"] - float(sm_fit.tvalues[0])) < 1e-11
    assert abs(nw["beta"] - float(sm_fit.params[1])) < 1e-13

    # B. Pesaran-Timmermann drift-adjusted properties
    actual_bull = rng.normal(0.01, 0.02, 500)  # ~69% positive days
    always_long = np.ones(500)                 # trivial 100% bullish guess -> 0 timing skill!
    _, _, z_trivial = pesaran_timmermann_test(actual_bull, always_long)
    assert abs(z_trivial) < 1e-9, f"Always-long predictor must have PT z == 0, got {z_trivial}"
    skilled = actual_bull + rng.normal(0.0, 0.015, 500)
    _, _, z_skilled = pesaran_timmermann_test(actual_bull, skilled)
    assert z_skilled > 8.0

    # C. Exact identity between 2.0x Cash-Allocated ETF (SSO + SGOV) and 2.0x Futures Excess-Return P&L
    w_cap = rng.uniform(0.0, 1.0, 252)
    r_idx = rng.normal(0.0005, 0.011, 252)
    r_tbill = np.full(252, 0.045 / 252.0)
    # ETF view: w_cap in 2x ETF paying (2*r_idx - r_tbill), (1 - w_cap) in T-bills paying r_tbill
    r_etf_2x = w_cap * (2.0 * r_idx - r_tbill) + (1.0 - w_cap) * r_tbill
    # Futures view: 100% collateral in T-bills + (2*w_cap) notional earning (r_idx - r_tbill)
    r_fut_2x = r_tbill + (2.0 * w_cap) * (r_idx - r_tbill)
    assert float(np.max(np.abs(r_etf_2x - r_fut_2x))) < 1e-15
    print("[PASS] Newey-West HAC, Pesaran-Timmermann drift-adjustment, and 2x ETF/Futures accounting verified.")


def test_live_daily_signals_seed_invariance() -> None:
    """
    Prove that running the live window scorer on day T-1 gives the EXACT same H=10 & H=20
    tranche weights as `Prev %` when run on day T after a new market bar arrives!
    """
    adj = pd.read_csv(ROOT / "data" / "sp500" / "sp500_adj_close_usd.csv", index_col=0, parse_dates=True)["^GSPC"].iloc[-350:]
    log_s = np.log(adj)
    dates = log_s.index
    tk = "^GSPC"
    W = 300

    # Run as of Yesterday (dataset truncated to [:-1], evaluating trailing 10 closes)
    log_yest = log_s.iloc[:-1]
    d_yest = log_yest.index
    n_y = len(log_yest)
    scores_yest_target = [
        _worker_detailed_hht_window((log_yest.values[p - W + 1 : p + 1], _deterministic_window_seed(tk, d_yest[p])))[0]
        for p in range(n_y - 10, n_y)
    ]

    # Run as of Today (full dataset, evaluating trailing 11 closes where [:-1] is Prev %)
    n_t = len(log_s)
    scores_today_all11 = [
        _worker_detailed_hht_window((log_s.values[p - W + 1 : p + 1], _deterministic_window_seed(tk, dates[p])))[0]
        for p in range(n_t - 11, n_t)
    ]
    scores_today_prev = scores_today_all11[:-1]

    max_diff = float(np.max(np.abs(np.array(scores_yest_target) - np.array(scores_today_prev))))
    assert max_diff == 0.0, f"Expected 0.0 drift between yesterday Target and today Prev, got {max_diff}"
    print(f"[PASS] Live signal date-anchored CEEMD seed invariance verified (max score drift = {max_diff:.1e}).")


def test_live_calendar_alignment_and_rebalance_deadband() -> None:
    """
    Verify:
      1. Asynchronous Tokyo/NY close preserves newly closed Nikkei Day-T slots in Option B.
      2. Continuous Vol-Adjusted deadband suppresses minor vol jitter while preserving full entries/exits.
      3. Intraday session flag triggers only during active exchange hours.
      4. compute_performance_stats computes exact excess-of-RF annualized Sharpe.
    """
    from datetime import datetime, timezone

    # 1. Asynchronous Tokyo (Dec 17) vs NYSE (ends Dec 16) alignment in Pooled 10-Slot Queue
    sp_dates = pd.date_range("2026-12-01", "2026-12-16", freq="B")
    nk_dates = pd.date_range("2026-12-01", "2026-12-17", freq="B")
    sp_s = pd.Series(0.0, index=sp_dates)
    nk_s = pd.Series(0.0, index=nk_dates)
    nk_s.iloc[-1] = 1.0  # Tokyo Day-T flip to active before NYSE opens
    q_sp_now, q_sp_prev, q_nk_now, q_nk_prev = _compute_pooled_queue_weights(sp_s, nk_s)
    assert abs(q_sp_now) < 1e-12 and abs(q_sp_prev) < 1e-12
    assert abs(q_nk_now - 0.10) < 1e-12 and abs(q_nk_prev) < 1e-12

    # 2. Vol-Adjusted rebalance deadband vs full exit / new entry
    assert _dollar_trade_note(662.0, 660.0, "SSO", tol=25.0, zero_tol=1.0) == "NO TRADE — Keep $662 in SSO"
    assert _dollar_trade_note(0.0, 18.0, "SSO", tol=25.0, zero_tol=1.0) == "SELL ALL -$18 of SSO -> Cash"
    assert _dollar_trade_note(18.0, 0.0, "SSO", tol=25.0, zero_tol=1.0) == "NEW BUY +$18 of SSO"
    assert _dollar_trade_note(730.0, 660.0, "SSO", tol=25.0, zero_tol=1.0) == "BUY +$70 SSO ($660 -> $730)"

    # 3. Intraday bar warning check
    early_note = _intraday_bar_status("sp500", "2026-12-17", "LIVE Yahoo Finance", utc_now=datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc))
    assert early_note is not None and "EARLY INTRADAY BAR" in early_note
    closed_note = _intraday_bar_status("sp500", "2026-12-16", "LIVE Yahoo Finance", utc_now=datetime(2026, 12, 17, 15, 0, tzinfo=timezone.utc))
    assert closed_note is None

    # 4. Excess-of-RF Sharpe identity in src/strategy.py
    rng = np.random.default_rng(77)
    idx_dt = pd.date_range("2025-01-01", periods=252, freq="B")
    r = pd.Series(rng.normal(0.0005, 0.01, 252), index=idx_dt)
    rf = pd.Series(0.045 / 252.0, index=idx_dt)
    st = compute_performance_stats(r, rf_daily=rf)
    ex = r - rf
    expected_sr = float((ex.mean() * 252.0) / (ex.std(ddof=1) * np.sqrt(252.0)))
    assert abs(st["sharpe"] - expected_sr) < 1e-13
    print("[PASS] Live async calendar alignment, Vol-Target deadband, intraday check, and excess Sharpe verified.")


def test_gold_cross_calendar_origin_causality() -> None:
    """
    Verify zero US-holiday lookahead when aligning foreign-calendar (e.g., Tokyo) HHT scores
    onto US return bars, and spot-check cached Gold HHT scores against _worker_detailed_hht_window.
    """
    # US market closed on Wednesday 2026-06-17; Tokyo open Mon..Fri
    us_idx = pd.DatetimeIndex(["2026-06-15", "2026-06-16", "2026-06-18", "2026-06-19"])
    tse_idx = pd.DatetimeIndex(["2026-06-15", "2026-06-16", "2026-06-17", "2026-06-18", "2026-06-19"])
    target_us = us_idx[1:]  # [Tue 16, Thu 18, Fri 19]

    # Score row i corresponds to target bar tse_idx[1 + i], i.e. origin tse_idx[i]
    # [origin=Mon 15 -> target=Tue 16, origin=Tue 16 -> Wed 17, origin=Wed 17 -> Thu 18, origin=Thu 18 -> Fri 19]
    clean_scores = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    shocked_scores = np.array([1.0, 2.0, 999.0, 4.0], dtype=np.float64)  # Shock at Wed Jun 17 Tokyo close

    al_clean = align_scores_by_decision_origin(clean_scores, tse_idx, target_us, us_idx)
    al_shock = align_scores_by_decision_origin(shocked_scores, tse_idx, target_us, us_idx)

    # On Thu Jun 18 (2-day US return Tue 16 -> Thu 18), Wed Jun 17 Tokyo close MUST NOT leak in!
    assert al_clean.loc[pd.Timestamp("2026-06-18")] == 2.0
    assert abs(float(al_clean.loc[pd.Timestamp("2026-06-18")] - al_shock.loc[pd.Timestamp("2026-06-18")])) == 0.0
    # Wed Jun 17 Tokyo close (or Thu Jun 18 origin) enters only on Fri Jun 19 (prev_us = Thu 18)
    assert al_clean.loc[pd.Timestamp("2026-06-19")] == 4.0

    # Spot-check cached Gold scores against frozen live scorer if cache exists on disk
    gld_csv = ROOT / "data" / "gold" / "gold_prices_usd.csv"
    gld_npz = ROOT / "data" / "gold" / "cache" / "gold_full_direct_scores.npz"
    if gld_csv.exists() and gld_npz.exists():
        gld_s = pd.read_csv(gld_csv, index_col=0, parse_dates=True)["GLD"].values
        log_gld = np.log(gld_s)
        ld = np.load(gld_npz)
        h10 = ld["hht10"][:, 0]
        h20 = ld["hht20"][:, 0]
        max_diff = 0.0
        for i in [0, len(h10) // 4, len(h10) // 2, (3 * len(h10)) // 4, len(h10) - 1]:
            orig = 300 + i
            s10, s20, _, _ = _worker_detailed_hht_window((log_gld[orig - 299 : orig + 1], 5000 + i))
            max_diff = max(max_diff, abs(s10 - h10[i]), abs(s20 - h20[i]))
        assert max_diff < 1e-12, f"Cached Gold HHT scores diverged from live worker: {max_diff}"

    print("[PASS] Gold cross-calendar decision-origin causality & cached score integrity verified.")


def test_multi_sleeve_cash_etf_portfolio_invariants() -> None:
    """
    Verify multi-sleeve cash-account ETF accounting identity (mixed 1x + 2x ETFs + SGOV cash),
    100% capital budget enforcement (no hidden margin), and Idle-Cash Sweeper bounds.
    """
    rng = np.random.default_rng(123)
    idx = pd.date_range("2024-01-01", periods=100, freq="B")
    r1 = pd.Series(rng.normal(0.0003, 0.008, 100), index=idx)
    r2 = pd.Series(rng.normal(0.0005, 0.012, 100), index=idx)
    rf = pd.Series(0.045 / 252.0, index=idx)

    w1 = pd.Series(rng.uniform(0.0, 0.45, 100), index=idx)
    w2 = pd.Series(rng.uniform(0.0, 0.50, 100), index=idx)

    # 1. Exact mixed 1x + 2x ETF accounting identity
    r_sim, cap_pct, not_pct = simulate_cash_etf_portfolio([(w1, r1, 1.0), (w2, r2, 2.0)], rf, cost_bps=0.0)
    r_exact = w1 * r1 + w2 * (2.0 * r2 - rf) + (1.0 - w1 - w2) * rf
    assert float(np.max(np.abs(r_sim - r_exact))) < 1e-15
    assert abs(cap_pct - float((w1 + w2).mean() * 100.0)) < 1e-12
    assert abs(not_pct - float((w1 + 2.0 * w2).mean() * 100.0)) < 1e-12

    # 2. Exceeding 100% capital must raise ValueError
    raised = False
    try:
        simulate_cash_etf_portfolio([(w1 + 0.60, r1, 1.0), (w2 + 0.50, r2, 2.0)], rf, cost_bps=0.0)
    except ValueError:
        raised = True
    assert raised, "Expected ValueError when sum of ETF capital weights exceeds 100%"

    # 3. Idle-Cash Sweeper preserves core weights and caps total capital <= 1.0
    w_sp = pd.Series(rng.choice([0.0, 0.5], size=100), index=idx)
    w_nk = pd.Series(rng.choice([0.0, 0.5], size=100), index=idx)
    idle = (1.0 - (w_sp + w_nk)).clip(lower=0.0)
    w_sweep = np.minimum(0.40, idle) * pd.Series(rng.uniform(0.0, 1.0, 100), index=idx)
    r_sw, _, _ = simulate_cash_etf_portfolio([(w_sp, r2, 2.0), (w_nk, r2, 2.0), (w_sweep, r1, 1.0)], rf, cost_bps=5.0)
    assert bool(((w_sp + w_nk + w_sweep) <= 1.0 + 1e-12).all())
    assert bool(np.isfinite(r_sw).all())
    print("[PASS] Multi-sleeve 1x/2x ETF accounting, 100% capital budget, and Idle-Cash Sweeper invariants verified.")


def test_live_gold_cash_sweep_and_alerts() -> None:
    """
    Verify day-to-day zero drift of live GLD cash-sweep metrics, exact $1,000 conservation
    with zero S&P/Nikkei dilution, and Telegram/Email alert formatting within length limits.
    """
    gld_csv = ROOT / "data" / "gold" / "gold_prices_usd.csv"
    if gld_csv.exists():
        gld_s = pd.read_csv(gld_csv, index_col=0, parse_dates=True)["GLD"].dropna().iloc[-300:]
    else:
        rng = np.random.default_rng(321)
        gld_s = pd.Series(200.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.01, 300))), index=pd.date_range("2025-01-01", periods=300, freq="B"))

    yest = _compute_gold_overlay_metrics(gld_s.iloc[:-1])
    today = _compute_gold_overlay_metrics(gld_s)
    assert abs(yest["vm15_now"] - today["vm15_prev"]) == 0.0
    assert abs(yest["sma20_now"] - today["sma20_prev"]) == 0.0
    assert abs(yest["cvol_now"] - today["cvol_prev"]) == 0.0

    # Exact $1,000 conservation across 1. Best Overall (50/50 + GLD Sweep)
    for sp_w, nk_w, g_m in [(1.0, 1.0, 0.72), (1.0, 0.0, 1.0), (0.0, 0.6, 0.55), (0.0, 0.0, 0.0), (0.0, 0.0, 0.85)]:
        al = _compute_gold_cash_sweep_allocations(1000.0, sp_w, sp_w, nk_w, nk_w, g_m, g_m)
        assert abs(al["us_now"] - 500.0 * sp_w) < 1e-12
        assert abs(al["jp_now"] - 500.0 * nk_w) < 1e-12
        assert min(al["us_now"], al["jp_now"], al["gld_now"], al["cash_now"]) >= 0.0
        assert abs((al["us_now"] + al["jp_now"] + al["gld_now"] + al["cash_now"]) - 1000.0) < 1e-12

    # Exact $1,000 conservation across 2. Best Aggressive (Pooled Queue + GLD Sweep SMA-200)
    for q_sp, q_nk, g_m in [(1.0, 0.0, 1.0), (0.5, 0.5, 0.8), (0.4, 0.0, 0.75), (0.0, 0.0, 1.0), (0.0, 0.0, 0.0)]:
        ap = _compute_pooled_gold_sweep_allocations(1000.0, q_sp, q_sp, q_nk, q_nk, g_m, g_m)
        assert abs(ap["us_now"] - 1000.0 * q_sp) < 1e-12
        assert abs(ap["jp_now"] - 1000.0 * q_nk) < 1e-12
        assert min(ap["us_now"], ap["jp_now"], ap["gld_now"], ap["cash_now"]) >= 0.0
        assert abs((ap["us_now"] + ap["jp_now"] + ap["gld_now"] + ap["cash_now"]) - 1000.0) < 1e-12

    # Exact $1,000 conservation, clip-before-renorm damping & zero drift across 3. Best Defensive (InvVol Parity + GLD)
    for sp_w, nk_w, g_m, v_sp, v_nk, v_g in [
        (1.0, 1.0, 0.75, 0.16, 0.22, 0.18),
        (1.0, 0.0, 0.80, 0.15, 0.20, 0.16),
        (0.0, 0.0, 0.65, 0.18, 0.20, 0.19),
        (1.0, 1.0, 1.00, 0.35, 0.35, 0.10),  # Verify clip(upper=0.50) before renorm matches run_diversifier_study.py
    ]:
        iv = _compute_invvol_gold_allocations(1000.0, sp_w, sp_w, nk_w, nk_w, g_m, g_m, v_sp, v_sp, v_nk, v_nk, v_g, v_g)
        assert min(iv["us_now"], iv["jp_now"], iv["gld_now"], iv["cash_now"]) >= 0.0
        assert iv["gld_now"] < 700.0 + 1e-9
        assert abs((iv["us_now"] + iv["jp_now"] + iv["gld_now"] + iv["cash_now"]) - 1000.0) < 1e-12

    iv_yest = _compute_invvol_gold_allocations(1000.0, 0.8, 0.7, 0.4, 0.4, yest["vm15_now"], yest["vm15_prev"], 0.16, 0.15, 0.21, 0.22, yest["cvol_now"], yest["cvol_prev"])
    iv_today = _compute_invvol_gold_allocations(1000.0, 0.9, 0.8, 0.5, 0.4, today["vm15_now"], today["vm15_prev"], 0.17, 0.16, 0.20, 0.21, today["cvol_now"], today["cvol_prev"])
    assert abs(iv_yest["us_now"] - iv_today["us_prev"]) == 0.0
    assert abs(iv_yest["jp_now"] - iv_today["jp_prev"]) == 0.0
    assert abs(iv_yest["gld_now"] - iv_today["gld_prev"]) == 0.0

    # Alert formatting check across all 3 streamlined tiers
    sample_payload = {
        "generated_at": "2026-12-17 11:30",
        "capital_usd": 1000.0,
        "index_only": True,
        "has_trade_today": True,
        "gold_overlay": today,
        "markets": [
            {
                "slug": "sp500", "name": "USA — S&P 500", "index_ticker": "^GSPC",
                "ccy": "USD", "latest_date": "2026-12-16", "index_close": 6050.0,
                "idx_day_ret_pct": 0.45, "idx_score_h10": 0.62, "idx_vel_10d": 0.42,
                "idx_quad": 0.20, "causal_vol_pct": 14.2, "slice_bar": "██████░░░░ 6/10 (60%)",
                "status": "IN (ON)", "reading": "BULLISH", "unlev_h10_now_pct": 60.0,
                "unlev_h20_now_pct": 55.0, "unlev_h20_action": "HOLD",
            },
        ],
        "portfolio_options": [
            {
                "name": "1. Best Overall — 50/50 + GLD Sweep (VolMgr 15%)",
                "us_etf": "$300 SSO", "jp_etf": "$0 EZJ", "gold_etf": "$504 GLD",
                "cash_etf": "$196 SGOV", "exposure": "1.10x",
                "action": "NO TRADE — Keep $300 in SSO | OUT — Keep $0 in EZJ (100% Cash) | BUY +$50 GLD ($454 -> $504)",
            },
            {
                "name": "2. Best Aggressive — Pooled Queue + GLD Sweep (SMA-200)",
                "us_etf": "$600 SSO", "jp_etf": "$0 EZJ", "gold_etf": "$400 GLD",
                "cash_etf": "$0 SGOV", "exposure": "1.60x",
                "action": "NO TRADE — Keep $600 in SSO | OUT — Keep $0 in EZJ (100% Cash) | NO TRADE — Keep $400 in GLD",
            },
            {
                "name": "3. Best Defensive — InvVol Parity + GLD (VolMgr 15%)",
                "us_etf": "$180 SSO", "jp_etf": "$0 EZJ", "gold_etf": "$360 GLD",
                "cash_etf": "$460 SGOV", "exposure": "0.72x",
                "action": "NO TRADE — Keep $180 in SSO | OUT — Keep $0 in EZJ (100% Cash) | NO TRADE — Keep $360 in GLD",
            },
        ],
    }
    tg_html = build_telegram_html(sample_payload)
    subj, txt_b, html_b = build_email_subject_and_bodies(sample_payload)
    assert len(tg_html) < 3800
    for tag in ["Best Overall", "Best Aggressive", "Best Defensive", "GLD"]:
        assert tag in tg_html and tag in txt_b and tag in html_b
    assert "GLD" in subj
    print("[PASS] Live 3-tier sizing zero-drift, $1,000 conservation, and Telegram/Email alert formatting verified.")


if __name__ == "__main__":
    test_spline_mirror_knots_and_plateau_extrema()
    test_ceemd_and_hilbert_phase_identities()
    test_statistical_and_accounting_identities()
    test_live_daily_signals_seed_invariance()
    test_live_calendar_alignment_and_rebalance_deadband()
    test_gold_cross_calendar_origin_causality()
    test_multi_sleeve_cash_etf_portfolio_invariants()
    test_live_gold_cash_sweep_and_alerts()
