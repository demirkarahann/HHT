"""
Head-to-Head Decomposition Benchmark (CEEMD vs. Wavelet vs. FFT-Bandpass vs. VMD)
+ Bear-Regime 2x -> 1x De-Leveraging Study (Train 2006-2018 vs. OOS 2019-2026).

Strictly causal (origin = t - 1, zero lookahead, cross-calendar decision-origin aligned),
zero modification to frozen production modules.

Usage:
  python scripts/diagnostics/run_decomposition_and_regime_study.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
from scipy.signal import hilbert

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
from src.market_study import (
    _causal_blended_vol,
    align_scores_by_decision_origin,
    cash_perf_summary,
    hac_mean_diff_test,
    non_overlapping_pt_z,
)
from src.trend_models import newey_west_alpha_test
from scripts.diversification.run_diversifier_study import (
    _crisis_cum_ret,
    fetch_or_load_diversifier_data,
    load_or_extract_all_scores,
)

WINDOW_SIZE = 300
COST_BPS = 5.0
B3_KERNEL = np.array([1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0], dtype=np.float64)

SPLITS: list[tuple[str, str, str]] = [
    ("Train_2006_2018", "2006-01-31", "2018-12-31"),
    ("OOS_2019_2026", "2019-01-02", "2026-12-16"),
    ("Full_20Y", "2006-01-31", "2026-12-16"),
]


def _mirror_hilbert(sig_1d: np.ndarray) -> np.ndarray:
    """Compute Hilbert quadrature on a mirror-reflected 2L array to eliminate FFT edge wrap."""
    ext = np.concatenate([sig_1d, sig_1d[::-1]])
    return np.imag(hilbert(ext))[: len(sig_1d)]


def _atrous_b3_decompose(x_win: np.ndarray, n_levels: int = 5) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Strictly within-window 5-level Stationary Wavelet Transform (A Trous, B3 spline)
    using symmetric reflection padding. Exact additive reconstruction: sum(details) + c == x_win.
    """
    c = x_win.astype(np.float64).copy()
    details: list[np.ndarray] = []
    L = len(x_win)
    offsets = np.array([-2, -1, 0, 1, 2], dtype=np.intp)
    for j in range(n_levels):
        step = 1 << j
        pad = 2 * step
        c_pad = np.pad(c, pad, mode="reflect")
        c_next = np.zeros(L, dtype=np.float64)
        base = pad + np.arange(L, dtype=np.intp)
        for k, off in enumerate(offsets):
            c_next += B3_KERNEL[k] * c_pad[base + off * step]
        details.append(c - c_next)
        c = c_next
    return details, c


def _raised_cosine_lowpass(freqs: np.ndarray, f_pass: float, f_stop: float) -> np.ndarray:
    mask = np.ones_like(freqs)
    trans = (freqs > f_pass) & (freqs < f_stop)
    mask[trans] = 0.5 * (1.0 + np.cos(np.pi * (freqs[trans] - f_pass) / max(f_stop - f_pass, 1e-9)))
    mask[freqs >= f_stop] = 0.0
    return mask


def _vmd_decompose(
    x_det: np.ndarray,
    k_modes: int = 5,
    alpha: float = 2000.0,
    max_iter: int = 60,
    tol: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Vectorized Variational Mode Decomposition (Dragomiretskiy & Zosso, 2014)
    on symmetric mirror-extended signal (`len = 2 * W`). Returns (modes[K, W], center_freqs[K]).
    """
    W = len(x_det)
    f_mir = np.concatenate([x_det, x_det[::-1]])
    T = len(f_mir)

    f_hat = np.fft.rfft(f_mir)
    freqs = np.fft.rfftfreq(T, d=1.0)  # [0, 0.5] cycles/day
    half = len(freqs)

    # One-sided analytic spectrum representation: double positive non-DC/non-Nyquist bins
    f_pos = f_hat.copy()
    f_pos[1:-1] *= 2.0

    u_hat = np.zeros((k_modes, half), dtype=np.complex128)
    omega = np.linspace(0.01, 0.40, k_modes, dtype=np.float64)
    lam_hat = np.zeros(half, dtype=np.complex128)

    u_sum = np.zeros(half, dtype=np.complex128)
    pos_mask = freqs > 0.0

    for _ in range(max_iter):
        u_prev_norm = float(np.sum(np.abs(u_hat) ** 2))
        diff_acc = 0.0
        for k in range(k_modes):
            u_sum -= u_hat[k]
            numer = f_pos - u_sum + 0.5 * lam_hat
            denom = 1.0 + 2.0 * alpha * ((freqs - omega[k]) ** 2)
            u_new = numer / denom
            diff_acc += float(np.sum(np.abs(u_new - u_hat[k]) ** 2))
            u_hat[k] = u_new
            u_sum += u_new

            pwr = np.abs(u_new[pos_mask]) ** 2
            p_sum = float(np.sum(pwr))
            if p_sum > 1e-18:
                omega[k] = float(np.sum(freqs[pos_mask] * pwr) / p_sum)

        # Dual ascent tau=0 prevents noise amplification while tracking spectral peaks
        if diff_acc / (u_prev_norm + 1e-18) < tol:
            break

    # Convert one-sided spectra back to two-sided real signals over the causal prefix [0..W-1]
    order = np.argsort(omega)
    omega_sorted = omega[order]
    modes = np.zeros((k_modes, W), dtype=np.float64)
    for out_i, src_i in enumerate(order):
        spec = u_hat[src_i].copy()
        spec[1:-1] *= 0.5
        modes[out_i] = np.fft.irfft(spec, n=T)[:W]

    return modes, omega_sorted


def _worker_alt_decompositions(x_win: np.ndarray) -> tuple[float, float, float, float]:
    """
    Compute strictly causal Direct Phase H=10 scores (`vel_10 + quad`) on one 300-day window
    for: Wavelet_ATrous (16-64d), Wavelet_20_40d (16-32d), FFT_Bandpass (20-40d), and VMD (K=5).
    """
    W = len(x_win)
    vol = float(np.std(np.diff(x_win))) + 1e-6
    inv_norm = vol * np.sqrt(10.0)

    # 1 & 2: Stationary B3-Spline Wavelet (Zero mode mixing)
    details, c5 = _atrous_b3_decompose(x_win, n_levels=5)
    vel_wav = float(c5[-1] - c5[-11]) / inv_norm
    ch4 = _mirror_hilbert(details[3])
    ch5 = _mirror_hilbert(details[4])
    ch4_n = float(ch4[-1]) / (float(np.std(ch4)) + 1e-6)
    ch5_n = float(ch5[-1]) / (float(np.std(ch5)) + 1e-6)
    score_wav_atrous = vel_wav + (-0.35 * ch4_n - 0.35 * ch5_n)
    score_wav_20_40 = vel_wav + (-0.70 * ch4_n)

    # Linear detrend for FFT Bandpass and VMD (linear trend added back to x_trend cleanly)
    t_idx = np.arange(W, dtype=np.float64)
    slope, intercept = np.polyfit(t_idx, x_win, 1)
    lin_trend = slope * t_idx + intercept
    x_det = x_win - lin_trend

    # 3: Mirror-Extended Zero-Phase FFT Bandpass (Cycle 20-40d, Trend >60d)
    ext = np.concatenate([x_det, x_det[::-1]])
    T = len(ext)
    freqs = np.fft.rfftfreq(T, d=1.0)
    f_ext = np.fft.rfft(ext)
    lp_60 = _raised_cosine_lowpass(freqs, 1.0 / 75.0, 1.0 / 50.0)
    bp_20_40 = _raised_cosine_lowpass(freqs, 1.0 / 19.0, 1.0 / 14.0) - _raised_cosine_lowpass(freqs, 1.0 / 50.0, 1.0 / 38.0)
    bp_20_40 = np.clip(bp_20_40, 0.0, 1.0)

    x_tr_fft = lin_trend + np.fft.irfft(f_ext * lp_60, n=T)[:W]
    x_cy_fft = np.fft.irfft(f_ext * bp_20_40, n=T)[:W]
    ch_fft = _mirror_hilbert(x_cy_fft)
    vel_fft = float(x_tr_fft[-1] - x_tr_fft[-11]) / inv_norm
    quad_fft = -0.70 * float(ch_fft[-1]) / (float(np.std(ch_fft)) + 1e-6)
    score_fft = vel_fft + quad_fft

    # 4: Mirror-Extended VMD (K=5, sorted by converged center frequency)
    modes, omega = _vmd_decompose(x_det, k_modes=5, alpha=2000.0, max_iter=60, tol=1e-5)
    periods = np.where(omega > 1e-6, 1.0 / omega, 1e6)

    tr_mask = periods > 60.0
    if not np.any(tr_mask):
        tr_mask[0] = True
    cy_mask = (periods >= 15.0) & (periods <= 60.0)
    if not np.any(cy_mask):
        cy_mask[1] = True

    x_tr_vmd = lin_trend + np.sum(modes[tr_mask], axis=0)
    x_cy_vmd = np.sum(modes[cy_mask], axis=0)
    ch_vmd = _mirror_hilbert(x_cy_vmd)
    vel_vmd = float(x_tr_vmd[-1] - x_tr_vmd[-11]) / inv_norm
    quad_vmd = -0.70 * float(ch_vmd[-1]) / (float(np.std(ch_vmd)) + 1e-6)
    score_vmd = vel_vmd + quad_vmd

    return score_wav_atrous, score_wav_20_40, score_fft, score_vmd


def _verify_zero_leakage(series: np.ndarray) -> None:
    """Assert future prices strictly after origin t have 0.0 effect on alternative decompositions."""
    orig = 400
    w_clean = series[orig - WINDOW_SIZE + 1 : orig + 1].copy()
    ser_shocked = series.copy()
    ser_shocked[orig + 1 :] *= 3.5
    w_shocked = ser_shocked[orig - WINDOW_SIZE + 1 : orig + 1].copy()
    r1 = np.array(_worker_alt_decompositions(w_clean))
    r2 = np.array(_worker_alt_decompositions(w_shocked))
    max_diff = float(np.max(np.abs(r1 - r2)))
    assert max_diff == 0.0, f"Leakage detected! max_diff={max_diff}"
    print(f"[PASS] Zero-future-leakage verified for Wavelet_ATrous, Wavelet_20_40d, FFT_Bandpass & VMD (max diff = {max_diff:.1e}).")


def load_or_extract_alt_decompositions(
    sp_s: pd.Series,
    nk_s: pd.Series,
    cache_path: Path,
    refresh: bool = False,
) -> tuple[dict[str, pd.Series], dict[str, pd.Series]]:
    """Extract or load strictly causal alternative decomposition scores on ^GSPC and ^N225."""
    names = ["Wavelet_ATrous", "Wavelet_20_40d", "FFT_Bandpass", "VMD"]
    if not refresh and cache_path.exists():
        ld = np.load(cache_path)
        if (
            int(ld["n_us"]) == len(sp_s)
            and str(ld["last_us"]) == str(sp_s.index[-1].date())
            and int(ld["n_nk"]) == len(nk_s)
            and str(ld["last_nk"]) == str(nk_s.index[-1].date())
        ):
            print(f"[2/4] Loaded cached fixed-band/VMD decomposition scores from {cache_path.name}.")
            us_d = {k: pd.Series(ld[f"us_{k}"], index=sp_s.index) for k in names}
            nk_d = {k: pd.Series(ld[f"nk_{k}"], index=nk_s.index) for k in names}
            return us_d, nk_d

    print("[2/4] Extracting causal Wavelet_ATrous, Wavelet_20_40d, FFT_Bandpass & VMD (20Y)...")
    t0 = time.perf_counter()
    us_log = np.log(sp_s.values.astype(np.float64))
    nk_log = np.log(nk_s.values.astype(np.float64))

    us_origins = list(range(300, len(us_log) - 1))
    nk_origins = list(range(300, len(nk_log) - 1))

    with ProcessPoolExecutor(max_workers=6) as pool:
        us_rows = np.asarray(
            list(pool.map(_worker_alt_decompositions, [us_log[o - WINDOW_SIZE + 1 : o + 1] for o in us_origins], chunksize=48)),
            dtype=np.float64,
        )
        nk_rows = np.asarray(
            list(pool.map(_worker_alt_decompositions, [nk_log[o - WINDOW_SIZE + 1 : o + 1] for o in nk_origins], chunksize=48)),
            dtype=np.float64,
        )

    us_out, nk_out = {}, {}
    save_kw: dict[str, object] = {
        "n_us": np.array(len(sp_s)),
        "last_us": np.array(str(sp_s.index[-1].date())),
        "n_nk": np.array(len(nk_s)),
        "last_nk": np.array(str(nk_s.index[-1].date())),
    }
    for j, nm in enumerate(names):
        u_arr = np.full(len(sp_s), np.nan, dtype=np.float64)
        u_arr[301:] = us_rows[:, j]
        n_arr = np.full(len(nk_s), np.nan, dtype=np.float64)
        n_arr[301:] = nk_rows[:, j]
        us_out[nm] = pd.Series(u_arr, index=sp_s.index)
        nk_out[nm] = pd.Series(n_arr, index=nk_s.index)
        save_kw[f"us_{nm}"] = u_arr
        save_kw[f"nk_{nm}"] = n_arr

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache_path, **save_kw)
    print(f"  Completed in {time.perf_counter() - t0:.1f}s ({len(us_origins) + len(nk_origins)} total windows).")
    return us_out, nk_out


def simulate_regime_cash_etf(
    legs: list[tuple[pd.Series, pd.Series, pd.Series]],
    r_cash: pd.Series,
    cost_bps: float = COST_BPS,
) -> tuple[pd.Series, float, float]:
    """
    Causal cash-account simulator supporting time-varying leverage `lev_t in [1.0, 2.0]` per sleeve.
    Splits `w_cap` into `w_2x = w_cap * (lev - 1)` and `w_1x = w_cap * (2 - lev)`, charging
    turnover costs on both `|d_w2x|` and `|d_w1x|` (including 2x <-> 1x switches!).
    """
    idx = r_cash.index
    c = cost_bps / 10000.0
    total_cap = pd.Series(0.0, index=idx, dtype=np.float64)
    total_notional = pd.Series(0.0, index=idx, dtype=np.float64)
    risky_ret = pd.Series(0.0, index=idx, dtype=np.float64)
    total_turn = pd.Series(0.0, index=idx, dtype=np.float64)

    for w_s, r_a_s, lev_s in legs:
        w = w_s.reindex(idx).fillna(0.0).clip(lower=0.0)
        lv = lev_s.reindex(idx).fillna(1.0).clip(1.0, 2.0)
        r_a = r_a_s.reindex(idx).fillna(0.0)

        w2 = w * (lv - 1.0)
        w1 = w * (2.0 - lv)

        total_cap += w
        total_notional += w * lv
        risky_ret += w1 * r_a + w2 * (2.0 * r_a - r_cash)
        total_turn += w1.diff().abs().fillna(w1.abs()) + w2.diff().abs().fillna(w2.abs())

    if float(total_cap.max()) > 1.0 + 1e-9:
        raise ValueError(f"Cash budget violated: max sum(w_cap) = {float(total_cap.max()):.4f}")

    w_cash = (1.0 - total_cap).clip(lower=0.0)
    r_port = risky_ret + w_cash * r_cash - total_turn * c
    return r_port, float(total_cap.mean() * 100.0), float(total_notional.mean() * 100.0)


def run_standalone_timing_benchmark(
    us_df: pd.DataFrame,
    nk_s: pd.Series,
    ret_df: pd.DataFrame,
    r_cash: pd.Series,
    scores_us: dict[str, pd.Series],
    scores_nk: dict[str, pd.Series],
) -> pd.DataFrame:
    """Evaluate standalone 1x timing skill across Train (2006-18), OOS (2019-26), and Full 20Y."""
    from scipy import stats

    nk_ret_native = nk_s.pct_change().fillna(0.0)
    nk_log_full = np.log(nk_s.values)
    sp_log_full = np.log(us_df["^GSPC"].values)

    rows: list[dict] = []
    for mkt_lbl, idx_cal, log_arr, r_asset, sc_map, is_nk in [
        ("S&P 500 (^GSPC)", us_df.index, sp_log_full, ret_df["^GSPC"], scores_us, False),
        ("Nikkei 225 (^N225 JPY)", nk_s.index, nk_log_full, nk_ret_native, scores_nk, True),
    ]:
        # Reindex US cash rate strictly causally onto TSE dates when evaluating Nikkei JPY
        r_c_mkt = r_cash.reindex(idx_cal).ffill().fillna(0.0) if is_nk else r_cash
        for sp_lbl, s_dt, e_dt in SPLITS:
            mask = (idx_cal >= pd.Timestamp(s_dt)) & (idx_cal <= pd.Timestamp(e_dt))
            dw = idx_cal[mask]
            pos0 = int(idx_cal.get_indexer([dw[0]])[0])
            origs = np.arange(pos0 - 1, pos0 - 1 + len(dw))
            f10 = np.array([log_arr[min(len(log_arr) - 1, o + 10)] - log_arr[o] for o in origs])[: len(dw) - 10]

            for d_name, sc_full in sc_map.items():
                sc_w = sc_full.loc[dw]
                hit10, z10 = non_overlapping_pt_z(f10, sc_w.values[: len(dw) - 10], 10)
                p10 = float(2.0 * (1.0 - stats.norm.cdf(abs(z10))))

                w10 = (sc_w > 0.0).astype(float).rolling(10, min_periods=1).mean()
                lev1 = pd.Series(1.0, index=dw)
                r_strat, cap_pct, _ = simulate_regime_cash_etf([(w10, r_asset.loc[dw], lev1)], r_c_mkt.loc[dw], COST_BPS)
                st = cash_perf_summary(r_strat, r_c_mkt.loc[dw])
                ann_turn = float(w10.diff().abs().fillna(0.0).mean() * 252.0 * 100.0)
                rows.append({
                    "market": mkt_lbl,
                    "split": sp_lbl,
                    "decomposition": d_name,
                    "n_days": len(dw),
                    "pt_hit10_pct": round(hit10, 2),
                    "pt_z10": round(z10, 3),
                    "pt_p10": round(p10, 6),
                    "active_pct": round(cap_pct, 1),
                    "ann_turnover_pct": round(ann_turn, 1),
                    "cagr_pct": round(st["cagr_pct"], 2),
                    "sharpe": round(st["excess_sharpe"], 3),
                    "max_dd_pct": round(st["max_dd_pct"], 2),
                })
    return pd.DataFrame(rows)


def _build_delever_schedules(
    us_df: pd.DataFrame,
    nk_s: pd.Series,
    ret_df: pd.DataFrame,
) -> dict[str, tuple[pd.Series, pd.Series]]:
    """Build strictly causal (`shift(1)`) equity leverage rules (`1.0` to `2.0`) aligned on US calendar."""
    us_cal = us_df.index

    # US causal SMA-200 & blended vol
    log_sp = np.log(us_df["^GSPC"])
    abv_sp = (log_sp > log_sp.rolling(200, min_periods=200).mean()).shift(1).fillna(1.0)
    lev_sma_sp = 1.0 + abv_sp.rolling(10, min_periods=1).mean()
    cvol_sp = _causal_blended_vol(ret_df["^GSPC"]).shift(1).fillna(0.16)
    lev_vc_sp = (2.0 * (0.25 / cvol_sp).clip(upper=1.0)).clip(1.0, 2.0)

    # Japan causal SMA-200 on native ^N225 aligned by decision origin, plus USD-return blended vol
    log_nk = np.log(nk_s)
    abv_nk_native = (log_nk > log_nk.rolling(200, min_periods=200).mean()).shift(1).astype(float).iloc[301:]
    abv_nk_us = align_scores_by_decision_origin(abv_nk_native.values, nk_s.index, us_cal[301:], us_cal).reindex(us_cal).fillna(1.0)
    lev_sma_nk = 1.0 + abv_nk_us.rolling(10, min_periods=1).mean()
    cvol_nk = _causal_blended_vol(ret_df["^N225_USD"]).shift(1).fillna(0.20)
    lev_vc_nk = (2.0 * (0.25 / cvol_nk).clip(upper=1.0)).clip(1.0, 2.0)

    full2_sp = pd.Series(2.0, index=us_cal)
    full2_nk = pd.Series(2.0, index=us_cal)

    return {
        "Full 2x": (full2_sp, full2_nk),
        "Bear-SMA200 (2x->1x)": (lev_sma_sp, lev_sma_nk),
        "VolCap-25% (2x->1x)": (lev_vc_sp, lev_vc_nk),
        "Bear-SMA200 + VolCap-25%": (np.minimum(lev_sma_sp, lev_vc_sp), np.minimum(lev_sma_nk, lev_vc_nk)),
    }


def run_portfolio_and_delever_benchmark(
    us_df: pd.DataFrame,
    nk_s: pd.Series,
    ret_df: pd.DataFrame,
    r_cash: pd.Series,
    scores_us: dict[str, pd.Series],
    nk_scores_us_aligned: dict[str, pd.Series],
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """
    Evaluate all 3 live portfolio tiers (`Best Overall`, `Best Aggressive`, `Best Defensive`) across
    candidate decompositions and bear-regime 2x -> 1x de-leveraging overlays over Train / OOS / Full 20Y.
    """
    us_cal = us_df.index
    r_sp = ret_df["^GSPC"]
    r_nk = ret_df["^N225_USD"]
    r_gld = ret_df["GLD"]
    lev1_gld = pd.Series(1.0, index=us_cal)

    # Precompute causal GLD overlays & causal volatilities
    cvol_sp = _causal_blended_vol(r_sp).shift(1).fillna(0.16)
    cvol_nk = _causal_blended_vol(r_nk).shift(1).fillna(0.20)
    cvol_gld = _causal_blended_vol(r_gld).shift(1).fillna(0.18)
    w_gld_vm15 = (0.15 / cvol_gld).clip(upper=1.0)

    log_gld = np.log(us_df["GLD"])
    gld_sma_on = (log_gld > log_gld.rolling(200, min_periods=200).mean()).shift(1).astype(float).fillna(0.0)
    w_gld_sma20 = gld_sma_on.rolling(20, min_periods=1).mean()

    lev_rules = _build_delever_schedules(us_df, nk_s, ret_df)
    decomps_to_test = ["CEEMD", "Wavelet_ATrous", "Wavelet_20_40d", "FFT_Bandpass", "VMD"]
    tiers = ["1. Best Overall", "2. Best Aggressive", "3. Best Defensive"]

    full_curves: dict[str, pd.Series] = {}
    curve_meta: list[tuple[str, str, str, float, float]] = []

    for dec in decomps_to_test:
        sp_on = (scores_us[dec] > 0.0).astype(float)
        nk_on = (nk_scores_us_aligned[dec] > 0.0).astype(float)
        w_sp_10 = sp_on.rolling(10, min_periods=1).mean()
        w_nk_10 = nk_on.rolling(10, min_periods=1).mean()
        q_sp = pd.Series(np.where((sp_on > 0) & (nk_on > 0), 0.5, np.where(sp_on > 0, 1.0, 0.0)), index=us_cal).rolling(10, min_periods=1).mean()
        q_nk = pd.Series(np.where((sp_on > 0) & (nk_on > 0), 0.5, np.where(nk_on > 0, 1.0, 0.0)), index=us_cal).rolling(10, min_periods=1).mean()

        # Test all 4 de-leveraging rules on CEEMD, plus Full 2x & Bear-SMA200 across all decompositions
        rules_for_dec = list(lev_rules.keys()) if dec == "CEEMD" else ["Full 2x", "Bear-SMA200 (2x->1x)"]

        for r_lbl in rules_for_dec:
            lv_sp, lv_nk = lev_rules[r_lbl]

            for tier in tiers:
                if tier == "1. Best Overall":
                    w1, w2 = 0.5 * w_sp_10, 0.5 * w_nk_10
                    idle = (1.0 - w1 - w2).clip(lower=0.0)
                    w_g = idle * w_gld_vm15
                elif tier == "2. Best Aggressive":
                    w1, w2 = q_sp, q_nk
                    idle = (1.0 - w1 - w2).clip(lower=0.0)
                    w_g = idle * w_gld_sma20
                else:
                    # Causal InvVol parity using actual active effective ETF leverage * vol
                    iv_raw = pd.DataFrame({
                        "sp": 1.0 / (cvol_sp * lv_sp),
                        "nk": 1.0 / (cvol_nk * lv_nk),
                        "gld": 1.0 / (cvol_gld * 1.0),
                    })
                    iv_sh = iv_raw.div(iv_raw.sum(axis=1), axis=0).clip(upper=0.50)
                    iv_sh = iv_sh.div(iv_sh.sum(axis=1), axis=0)
                    w1 = iv_sh["sp"] * w_sp_10
                    w2 = iv_sh["nk"] * w_nk_10
                    w_g = iv_sh["gld"] * w_gld_vm15

                r_port, _, _ = simulate_regime_cash_etf(
                    [(w1, r_sp, lv_sp), (w2, r_nk, lv_nk), (w_g, r_gld, lev1_gld)],
                    r_cash,
                    cost_bps=COST_BPS,
                )
                key = f"{tier}|{dec}|{r_lbl}"
                full_curves[key] = r_port
                # Track full-period weights for split summaries
                curve_meta.append((tier, dec, r_lbl, float((w1 + w2 + w_g).mean()), float((w1 * lv_sp + w2 * lv_nk + w_g).mean())))

    # Score every strategy across Train_2006_2018, OOS_2019_2026, Full_20Y against CEEMD | Full 2x of the same tier
    rows: list[dict] = []
    for sp_lbl, s_dt, e_dt in SPLITS:
        mask = (us_cal >= pd.Timestamp(s_dt)) & (us_cal <= pd.Timestamp(e_dt))
        dw = us_cal[mask]
        r_c = r_cash.loc[dw]
        r_sp_w = r_sp.loc[dw]

        for tier, dec, r_lbl, _, _ in curve_meta:
            key = f"{tier}|{dec}|{r_lbl}"
            base_key = f"{tier}|CEEMD|Full 2x"
            r_p = full_curves[key].loc[dw]
            r_b = full_curves[base_key].loc[dw]
            st = cash_perf_summary(r_p, r_c)
            st_b = cash_perf_summary(r_b, r_c)
            da_b, t_b, p_b = hac_mean_diff_test(r_p, r_b, lags=20)
            nw_sp = newey_west_alpha_test((r_p - r_c).values, (r_sp_w - r_c).values, max_lags=20)

            rows.append({
                "split": sp_lbl,
                "tier": tier,
                "decomposition": dec,
                "leverage_rule": r_lbl,
                "n_days": len(dw),
                "cagr_pct": round(st["cagr_pct"], 2),
                "vol_pct": round(st["vol_pct"], 2),
                "sharpe": round(st["excess_sharpe"], 3),
                "sortino": round(st["sortino"], 3),
                "max_dd_pct": round(st["max_dd_pct"], 2),
                "calmar": round(st["calmar"], 3) if np.isfinite(st["calmar"]) else np.nan,
                "delta_sr_vs_ceemd_2x": round(st["excess_sharpe"] - st_b["excess_sharpe"], 3),
                "diff_ann_pct": round(da_b, 2),
                "hac_t_vs_ceemd_2x": round(t_b, 2),
                "hac_p_vs_ceemd_2x": round(p_b, 4),
                "alpha_vs_sp500_t": round(nw_sp["t_alpha_hac"], 2),
                "gfc_2008_pct": round(_crisis_cum_ret(full_curves[key], "2007-10-09", "2009-03-09"), 2) if sp_lbl != "OOS_2019_2026" else np.nan,
                "covid_2020_pct": round(_crisis_cum_ret(full_curves[key], "2020-02-19", "2020-03-23"), 2) if sp_lbl != "Train_2006_2018" else np.nan,
                "bear_2022_pct": round(_crisis_cum_ret(full_curves[key], "2022-01-03", "2022-10-12"), 2) if sp_lbl != "Train_2006_2018" else np.nan,
            })

    return pd.DataFrame(rows), full_curves


def _plot_benchmark_figure(
    st_df: pd.DataFrame,
    pf_df: pd.DataFrame,
    full_curves: dict[str, pd.Series],
    us_cal: pd.DatetimeIndex,
    out_path: Path,
) -> None:
    """Create 4-panel visualization comparing decompositions & Bear 2x->1x de-leveraging."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0), dpi=160)
    plt.subplots_adjust(hspace=0.33, wspace=0.23)

    # Panel A: Standalone 1x S&P 500 + Nikkei 225 Train vs OOS Sharpe
    ax = axes[0, 0]
    decs = ["CEEMD", "Wavelet_ATrous", "Wavelet_20_40d", "FFT_Bandpass", "VMD"]
    labels = ["CEEMD\n(Frozen)", "Wavelet\nATrous", "Wavelet\n20-40d", "FFT\nBandpass", "VMD\n(K=5)"]
    sp_tr = [float(st_df[(st_df["market"] == "S&P 500 (^GSPC)") & (st_df["split"] == "Train_2006_2018") & (st_df["decomposition"] == d)]["sharpe"].iloc[0]) for d in decs]
    sp_oos = [float(st_df[(st_df["market"] == "S&P 500 (^GSPC)") & (st_df["split"] == "OOS_2019_2026") & (st_df["decomposition"] == d)]["sharpe"].iloc[0]) for d in decs]
    nk_oos = [float(st_df[(st_df["market"] == "Nikkei 225 (^N225 JPY)") & (st_df["split"] == "OOS_2019_2026") & (st_df["decomposition"] == d)]["sharpe"].iloc[0]) for d in decs]

    x = np.arange(len(decs))
    w = 0.26
    ax.bar(x - w, sp_tr, width=w, color="#4a5568", label="S&P 500 Train (2006-18)")
    ax.bar(x, sp_oos, width=w, color="#2b6cb0", label="S&P 500 OOS (2019-26)")
    ax.bar(x + w, nk_oos, width=w, color="#2f855a", label="Nikkei 225 OOS (2019-26)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Excess Sharpe Ratio (1x, Net 5 bps)")
    ax.set_title("A. Standalone 1x Timing: CEEMD vs. Fixed-Band Alternatives", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(fontsize=8, loc="upper right")

    # Panel B: 20Y Log Wealth Curve — Best Overall (`CEEMD` vs `VMD`/`Wavelet` & `Bear-SMA200`)
    ax = axes[0, 1]
    dates_20 = us_cal[(us_cal >= pd.Timestamp("2006-01-31")) & (us_cal <= pd.Timestamp("2026-12-16"))]
    series_specs = [
        ("1. Best Overall|CEEMD|Full 2x", "CEEMD Full 2x (Frozen Baseline)", "#2b6cb0", "-", 2.0),
        ("1. Best Overall|CEEMD|Bear-SMA200 (2x->1x)", "CEEMD + Bear-SMA200 (2x->1x)", "#2f855a", "-", 2.2),
        ("1. Best Overall|CEEMD|Bear-SMA200 + VolCap-25%", "CEEMD + SMA200 & VolCap25%", "#d69e2e", "--", 1.7),
        ("1. Best Overall|Wavelet_ATrous|Full 2x", "Wavelet_ATrous Full 2x", "#e53e3e", ":", 1.5),
        ("1. Best Overall|VMD|Full 2x", "VMD (K=5) Full 2x", "#805ad5", "-.", 1.5),
    ]
    for key, lbl, col, ls, lw in series_specs:
        r_s = full_curves[key].loc[dates_20]
        w_idx = (1.0 + r_s).cumprod() * 1000.0
        ax.plot(dates_20, w_idx, color=col, ls=ls, lw=lw, label=lbl)
    ax.axvline(pd.Timestamp("2019-01-02"), color="#1a202c", ls="--", lw=1.0, alpha=0.75)
    ax.text(pd.Timestamp("2019-03-01"), 9500, "OOS Split\n(2019)", fontsize=8, color="#1a202c")
    ax.set_yscale("log")
    ax.set_ylabel("Portfolio Value ($1,000 Start, Log Scale)")
    ax.set_title("B. Best Overall (50/50 + GLD): 20Y Wealth ($1,000 Cash Acct)", fontsize=10.5, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, which="both", ls=":", alpha=0.4)
    ax.legend(fontsize=7.6, loc="upper left", framealpha=0.92)

    # Panel C: 20Y Underwater Drawdowns (`Full 2x` vs `Bear-SMA200` + `Best Defensive`)
    ax = axes[1, 0]
    dd_specs = [
        ("1. Best Overall|CEEMD|Full 2x", "Best Overall (Full 2x)", "#e53e3e", "-", 1.4),
        ("1. Best Overall|CEEMD|Bear-SMA200 (2x->1x)", "Best Overall (Bear-SMA200 2x->1x)", "#2b6cb0", "-", 1.7),
        ("3. Best Defensive|CEEMD|Bear-SMA200 (2x->1x)", "Best Defensive (Bear-SMA200 2x->1x)", "#2f855a", "-", 1.7),
    ]
    for key, lbl, col, ls, lw in dd_specs:
        eq = (1.0 + full_curves[key].loc[dates_20]).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        ax.plot(dates_20, dd, color=col, ls=ls, lw=lw, label=f"{lbl} (Min {dd.min():.1f}%)")
    ax.set_ylabel("Drawdown (%)")
    ax.set_title("C. 20Y Underwater Drawdowns: Cutting 2x Bear Decay", fontsize=10.5, fontweight="bold")
    ax.xaxis.set_major_locator(mdates.YearLocator(3))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(True, ls=":", alpha=0.4)
    ax.legend(fontsize=8, loc="lower right", framealpha=0.92)

    # Panel D: OOS (2019-2026) Sharpe vs MaxDD across 3 Live Tiers (`Full 2x` vs `Bear-SMA200`)
    ax = axes[1, 1]
    oos_sub = pf_df[(pf_df["split"] == "OOS_2019_2026") & (pf_df["decomposition"] == "CEEMD")]
    tiers = ["1. Best Overall", "2. Best Aggressive", "3. Best Defensive"]
    t_short = ["1. Best Overall", "2. Best Aggressive", "3. Best Defensive"]
    rules_d = ["Full 2x", "Bear-SMA200 (2x->1x)", "Bear-SMA200 + VolCap-25%"]
    r_cols = ["#e53e3e", "#2b6cb0", "#2f855a"]
    xt = np.arange(len(tiers))
    for i_r, (rl, col) in enumerate(zip(rules_d, r_cols)):
        srs = [float(oos_sub[(oos_sub["tier"] == tr) & (oos_sub["leverage_rule"] == rl)]["sharpe"].iloc[0]) for tr in tiers]
        mdds = [float(oos_sub[(oos_sub["tier"] == tr) & (oos_sub["leverage_rule"] == rl)]["max_dd_pct"].iloc[0]) for tr in tiers]
        bars = ax.bar(xt + (i_r - 1) * w, srs, width=w, color=col, label=rl)
        for b, mdd in zip(bars, mdds):
            ax.text(b.get_x() + b.get_width() / 2.0, b.get_height() + 0.02, f"{mdd:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xt)
    ax.set_xticklabels(t_short, fontsize=8.8)
    ax.set_ylim(0.0, 1.55)
    ax.set_ylabel("OOS Excess Sharpe (Labels = MaxDD)")
    ax.set_title("D. OOS (2019-2026) 3-Tier Sharpe & MaxDD Under De-Leveraging", fontsize=10.5, fontweight="bold")
    ax.grid(True, axis="y", ls=":", alpha=0.45)
    ax.legend(fontsize=7.8, loc="upper left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    div_dir = ROOT / "data" / "diversification"
    us_df, nk_s, fx_s, irx_s = fetch_or_load_diversifier_data(div_dir, offline=True)
    us_scores_hht, nk_scores_hht = load_or_extract_all_scores(us_df, nk_s, div_dir / "cache" / "diversifier_full_direct_scores.npz")

    # Zero-leakage self-audit on ^GSPC raw prices
    sp_s = us_df["^GSPC"].dropna()
    _verify_zero_leakage(np.log(sp_s.values.astype(np.float64)))

    alt_cache = ROOT / "results" / "diagnostics" / "cache" / "decomp_scores_20y.npz"
    alt_us, alt_nk = load_or_extract_alt_decompositions(sp_s, nk_s, alt_cache, refresh=False)

    # Combine CEEMD + Alternatives + PlainMom into unified maps
    scores_us = {"CEEMD": us_scores_hht["hht10"]["^GSPC"], **alt_us}
    scores_nk = {"CEEMD": nk_scores_hht["hht10"], **alt_nk}

    # Build USD returns & US-calendar aligned ^N225 scores strictly by decision origin
    us_cal = us_df.index
    ret_df = us_df.pct_change().fillna(0.0)
    nk_usd = nk_s / fx_s.reindex(nk_s.index).ffill()
    nk_usd_ret_native = nk_usd.pct_change().fillna(0.0)
    nk_usd_factor_us = (1.0 + nk_usd_ret_native).cumprod().reindex(us_cal.union(nk_s.index)).ffill().reindex(us_cal)
    ret_df["^N225_USD"] = nk_usd_factor_us.pct_change().fillna(0.0)
    r_cash = ((1.0 + irx_s / 100.0) ** (1.0 / 252.0) - 1.0).shift(1).bfill()

    nk_scores_us_aligned: dict[str, pd.Series] = {}
    for dec_name, sc_nk in scores_nk.items():
        al = align_scores_by_decision_origin(sc_nk.iloc[301:].values, nk_s.index, us_cal[301:], us_cal)
        nk_scores_us_aligned[dec_name] = al.reindex(us_cal).fillna(0.0)

    print("[3/4] Running Standalone Timing & 3-Tier Portfolio + Bear De-Leveraging Benchmarks...")
    st_df = run_standalone_timing_benchmark(us_df, nk_s, ret_df, r_cash, scores_us, scores_nk)
    pf_df, full_curves = run_portfolio_and_delever_benchmark(us_df, nk_s, ret_df, r_cash, scores_us, nk_scores_us_aligned)

    tbl_dir = ROOT / "results" / "diagnostics" / "tables"
    fig_dir = ROOT / "results" / "diagnostics" / "figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    st_df.to_csv(tbl_dir / "decomp_standalone_timing.csv", index=False)
    pf_df.to_csv(tbl_dir / "decomp_and_delever_portfolios.csv", index=False)
    _plot_benchmark_figure(st_df, pf_df, full_curves, us_cal, fig_dir / "decomp_and_delever_comparison.png")

    print("\n=== [1] STANDALONE 1x TIMING: CEEMD VS FIXED-BAND & VMD (TRAIN vs OOS vs 20Y) ===")
    print(st_df.to_string(index=False))

    print("\n=== [2] 3-TIER PORTFOLIO: CEEMD VS ALTERNATIVE DECOMPOSITIONS (FULL 2x) ===")
    sub_dec = pf_df[pf_df["leverage_rule"] == "Full 2x"]
    print(sub_dec[["split", "tier", "decomposition", "cagr_pct", "sharpe", "max_dd_pct", "hac_t_vs_ceemd_2x", "hac_p_vs_ceemd_2x"]].to_string(index=False))

    print("\n=== [3] BEAR-REGIME 2x -> 1x DE-LEVERAGING IMPACT (CEEMD BASE MODEL) ===")
    sub_dl = pf_df[pf_df["decomposition"] == "CEEMD"]
    print(sub_dl[["split", "tier", "leverage_rule", "cagr_pct", "sharpe", "max_dd_pct", "calmar", "gfc_2008_pct", "covid_2020_pct", "bear_2022_pct", "hac_t_vs_ceemd_2x"]].to_string(index=False))


if __name__ == "__main__":
    main()
