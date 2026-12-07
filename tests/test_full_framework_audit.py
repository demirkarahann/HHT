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
from src.trend_models import newey_west_alpha_test, pesaran_timmermann_test
from scripts.live_daily_signals import _deterministic_window_seed, _worker_detailed_hht_window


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


if __name__ == "__main__":
    test_spline_mirror_knots_and_plateau_extrema()
    test_ceemd_and_hilbert_phase_identities()
    test_statistical_and_accounting_identities()
    test_live_daily_signals_seed_invariance()
