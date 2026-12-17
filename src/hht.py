"""
Complementary Ensemble Empirical Mode Decomposition (CEEMD) and Hilbert-Huang Transform (HHT)
following Leung & Zhao (2021), "Financial Time Series Analysis and Forecasting with HHT Feature
Generation and Machine Learning" (arXiv:2105.10871v1).

Implements:
  - Cubic-spline EMD sifting with mirror-extrema boundary anchoring (Rilling et al., 2003 [25])
  - Complementary Ensemble EMD (CEEMD) with +w_i(t) / -w_i(t) noise pairs (Yeh et al., 2010 [8], Eq. 5)
  - Hilbert Spectral Analysis: analytic signal Z_j(t) = c_j(t) + i*c_hat_j(t),
    instantaneous amplitude a_j(t) (Eq. 8), instantaneous frequency f_j(t) (Eq. 10) with
    robust LOWESS smoothing (Cleveland, 1979 [29]), and instantaneous energy E_j(t) (Eq. 14)
  - Low-pass / High-pass multiscale reconstruction (Eq. 15-16)
  - End-effect position factor lambda(t) in [-1, 1] (Eq. 17)
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import argrelextrema, hilbert, savgol_filter
from statsmodels.nonparametric.smoothers_lowess import lowess


@dataclass
class HHTResult:
    """Container for CEEMD + Hilbert-Huang Transform outputs on a window x(t)."""
    x: np.ndarray            # shape (L,)
    imfs: np.ndarray         # shape (n_imfs, L): c_1(t), ..., c_n(t)
    residual: np.ndarray     # shape (L,): r_n(t)
    c_hat: np.ndarray        # shape (n_imfs, L): Hilbert transform Im(Z_j(t))
    amplitude: np.ndarray    # shape (n_imfs, L): a_j(t)
    frequency: np.ndarray    # shape (n_imfs, L): f_j(t)
    energy: np.ndarray       # shape (n_imfs, L): E_j(t) = |a_j(t)|^2
    lambdas: np.ndarray      # shape (L,): end-effect factor in [-1, +1]


def compute_end_effect_lambda(length: int) -> np.ndarray:
    """
    Compute end-effect position factor lambda(t) on [T_1, T_2] (Eq. 17):
      lambda(t) = (2*t - (T_1 + T_2)) / (T_2 - T_1) in [-1, +1].
    """
    if length <= 1:
        return np.zeros(length, dtype=np.float64)
    t = np.arange(length, dtype=np.float64)
    return (2.0 * t - (length - 1.0)) / (length - 1.0)


def _mirror_extrema(
    t_max: np.ndarray,
    v_max: np.ndarray,
    t_min: np.ndarray,
    v_min: np.ndarray,
    signal: np.ndarray,
    n_mirror: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Mirror extrema near boundaries following Rilling et al. (2003) [25] to anchor
    cubic spline upper and lower envelopes strictly using points inside [0, L-1].
    """
    L = len(signal)

    # Left boundary symmetry around t = 0 (or first extremum)
    if t_max[0] < t_min[0]:
        if signal[0] > v_min[0]:
            l_tmax = -t_max[1 : n_mirror + 1][::-1]
            l_vmax = v_max[1 : n_mirror + 1][::-1]
            l_tmin = -t_min[:n_mirror][::-1]
            l_vmin = v_min[:n_mirror][::-1]
        else:
            l_tmax = -t_max[:n_mirror][::-1]
            l_vmax = v_max[:n_mirror][::-1]
            l_tmin = np.r_[-t_min[: max(1, n_mirror - 1)][::-1], 0]
            l_vmin = np.r_[v_min[: max(1, n_mirror - 1)][::-1], signal[0]]
    else:
        if signal[0] < v_max[0]:
            l_tmax = -t_max[:n_mirror][::-1]
            l_vmax = v_max[:n_mirror][::-1]
            l_tmin = -t_min[1 : n_mirror + 1][::-1]
            l_vmin = v_min[1 : n_mirror + 1][::-1]
        else:
            l_tmax = np.r_[-t_max[: max(1, n_mirror - 1)][::-1], 0]
            l_vmax = np.r_[v_max[: max(1, n_mirror - 1)][::-1], signal[0]]
            l_tmin = -t_min[:n_mirror][::-1]
            l_vmin = v_min[:n_mirror][::-1]

    # Right boundary symmetry around t = L - 1
    if t_max[-1] > t_min[-1]:
        if signal[-1] > v_min[-1]:
            r_tmax = 2 * (L - 1) - t_max[-n_mirror - 1 : -1][::-1]
            r_vmax = v_max[-n_mirror - 1 : -1][::-1]
            r_tmin = 2 * (L - 1) - t_min[-n_mirror:][::-1]
            r_vmin = v_min[-n_mirror:][::-1]
        else:
            r_tmax = 2 * (L - 1) - t_max[-n_mirror:][::-1]
            r_vmax = v_max[-n_mirror:][::-1]
            r_tmin = np.r_[L - 1, 2 * (L - 1) - t_min[-max(1, n_mirror - 1) :][::-1]]
            r_vmin = np.r_[signal[-1], v_min[-max(1, n_mirror - 1) :][::-1]]
    else:
        if signal[-1] < v_max[-1]:
            r_tmax = 2 * (L - 1) - t_max[-n_mirror:][::-1]
            r_vmax = v_max[-n_mirror:][::-1]
            r_tmin = 2 * (L - 1) - t_min[-n_mirror - 1 : -1][::-1]
            r_vmin = v_min[-n_mirror - 1 : -1][::-1]
        else:
            r_tmax = np.r_[L - 1, 2 * (L - 1) - t_max[-max(1, n_mirror - 1) :][::-1]]
            r_vmax = np.r_[signal[-1], v_max[-max(1, n_mirror - 1) :][::-1]]
            r_tmin = 2 * (L - 1) - t_min[-n_mirror:][::-1]
            r_vmin = v_min[-n_mirror:][::-1]

    ext_tmax = np.concatenate([l_tmax, t_max, r_tmax])
    ext_vmax = np.concatenate([l_vmax, v_max, r_vmax])
    ext_tmin = np.concatenate([l_tmin, t_min, r_tmin])
    ext_vmin = np.concatenate([l_vmin, v_min, r_vmin])

    # Ensure strictly increasing knot coordinates
    _, idx_max = np.unique(ext_tmax, return_index=True)
    _, idx_min = np.unique(ext_tmin, return_index=True)
    return ext_tmax[idx_max], ext_vmax[idx_max], ext_tmin[idx_min], ext_vmin[idx_min]


def _find_local_extrema(signal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Locate interior local maxima and minima of `signal`, handling both strict peaks/troughs
    and flat-top/flat-bottom plateaus (e.g., holiday forward-fills or tick-rounded prices).
    When no consecutive equal values exist, returns the exact same indices as `argrelextrema`.
    """
    n = len(signal)
    if n < 3:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty

    d = np.diff(signal)
    # Fast path when no flat ties exist (standard case in noisy CEEMD sifting)
    if not np.any(d == 0.0):
        return argrelextrema(signal, np.greater)[0], argrelextrema(signal, np.less)[0]

    # General plateau-aware path: compress runs of identical values, test sign change, take midpoint
    nz = np.flatnonzero(d != 0.0)
    if len(nz) < 2:
        empty = np.empty(0, dtype=np.intp)
        return empty, empty

    signs = np.sign(d[nz])
    turn_max = np.flatnonzero((signs[:-1] > 0) & (signs[1:] < 0))
    turn_min = np.flatnonzero((signs[:-1] < 0) & (signs[1:] > 0))

    # Run between nz[k] and nz[k+1] spans indices [nz[k] + 1 .. nz[k+1]]
    t_max = ((nz[turn_max] + 1 + nz[turn_max + 1]) // 2).astype(np.intp)
    t_min = ((nz[turn_min] + 1 + nz[turn_min + 1]) // 2).astype(np.intp)
    return t_max, t_min


def emd_sift(
    signal: np.ndarray,
    n_imfs: int = 6,
    max_sift_iter: int = 12,
    sd_thresh: float = 0.05,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Standard Empirical Mode Decomposition (Section 2.1) into `n_imfs` IMFs and residual.
    Guarantees exact additive reconstruction: sum(imfs, axis=0) + residual == signal.
    """
    sig_arr = np.asarray(signal, dtype=np.float64)
    if sig_arr.ndim != 1 or len(sig_arr) < 4:
        raise ValueError(f"emd_sift expects a 1D array of length >= 4, got shape {sig_arr.shape}")
    if not np.all(np.isfinite(sig_arr)):
        raise ValueError("emd_sift received non-finite (NaN or Inf) input values")

    L = len(sig_arr)
    t_grid = np.arange(L, dtype=np.float64)
    imfs = np.zeros((n_imfs, L), dtype=np.float64)
    residue = sig_arr.copy()

    for j in range(n_imfs):
        h = residue.copy()
        sifted = False

        for _ in range(max_sift_iter):
            t_max, t_min = _find_local_extrema(h)

            if len(t_max) < 2 or len(t_min) < 2:
                break

            sifted = True
            ext_tmax, ext_vmax, ext_tmin, ext_vmin = _mirror_extrema(
                t_max, h[t_max], t_min, h[t_min], h
            )
            if len(ext_tmax) < 4 or len(ext_tmin) < 4:
                break

            upper = CubicSpline(ext_tmax, ext_vmax, bc_type="not-a-knot", extrapolate=False)(t_grid)
            lower = CubicSpline(ext_tmin, ext_vmin, bc_type="not-a-knot", extrapolate=False)(t_grid)
            mean_env = 0.5 * (upper + lower)

            h_next = h - mean_env
            denom = np.sum(h * h) + 1e-12
            sd = np.sum(mean_env * mean_env) / denom
            h = h_next

            # Check IMF stopping criteria (handling exact 0.0 crossings cleanly)
            n_ext = len(t_max) + len(t_min)
            h_nz = h[h != 0.0]
            n_zc = int(np.sum(h_nz[:-1] * h_nz[1:] < 0)) if len(h_nz) > 1 else 0
            if sd < sd_thresh and abs(n_ext - n_zc) <= 1:
                break

        if not sifted:
            break

        imfs[j] = h
        residue = residue - h

    return imfs, residue


def ceemd_decompose(
    x: np.ndarray,
    n_imfs: int = 6,
    n_trials: int = 15,
    noise_ratio: float = 0.15,
    max_sift_iter: int = 12,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Complementary Ensemble Empirical Mode Decomposition (CEEMD, Section 2.2, Eq. 5).

    Adds complementary white-noise pairs +w_i(t) and -w_i(t) across N trials (total 2N runs).
    Noise scale is calibrated to detrended signal fluctuations so trending log-prices
    are decomposed cleanly without swamping daily returns, while preserving exact
    additive cancellation of +w_i(t) and -w_i(t).
    """
    x_arr = np.asarray(x, dtype=np.float64)
    if x_arr.ndim != 1 or len(x_arr) < 8:
        raise ValueError(f"ceemd_decompose expects a 1D array of length >= 8, got shape {x_arr.shape}")
    if not np.all(np.isfinite(x_arr)):
        raise ValueError("ceemd_decompose received non-finite (NaN or Inf) input values")
    L = len(x_arr)
    rng = np.random.default_rng(seed)

    # Calibrate noise std against detrended signal std to handle strong secular log-price trends
    t_norm = np.linspace(0.0, 1.0, L)
    slope, intercept = np.polyfit(t_norm, x_arr, 1)
    detrended_std = float(np.std(x_arr - (slope * t_norm + intercept)))
    if detrended_std < 1e-10:
        detrended_std = float(np.std(x_arr)) + 1e-8
    sigma = noise_ratio * detrended_std

    imf_sum = np.zeros((n_imfs, L), dtype=np.float64)

    for _ in range(n_trials):
        w = rng.normal(0.0, sigma, size=L)
        imfs_pos, _ = emd_sift(x_arr + w, n_imfs=n_imfs, max_sift_iter=max_sift_iter)
        imfs_neg, _ = emd_sift(x_arr - w, n_imfs=n_imfs, max_sift_iter=max_sift_iter)
        imf_sum += imfs_pos + imfs_neg

    imfs = imf_sum / (2.0 * n_trials)
    # Exact reconstruction per Eq. (5): sum(c_j) + r_n == x(t)
    residual = x_arr - np.sum(imfs, axis=0)
    return imfs, residual


def compute_hht(
    x: np.ndarray,
    n_imfs: int = 6,
    n_trials: int = 15,
    noise_ratio: float = 0.15,
    freq_smooth_method: str = "savgol",
    lowess_frac: float = 0.03,
    seed: int = 42,
) -> HHTResult:
    """
    Full CEEMD + Hilbert-Huang Transform feature generation (Sections 2.2 - 2.6).

    Parameters
    ----------
    freq_smooth_method : {"lowess", "savgol"}
        "lowess" applies Cleveland (1979) robust LOWESS (Sec. 2.5) for full-series spectral analysis.
        "savgol" applies fast local polynomial smoothing inside high-volume rolling windows
        while keeping instantaneous frequency well-behaved and non-negative.
    """
    x_arr = np.asarray(x, dtype=np.float64)
    L = len(x_arr)
    imfs, residual = ceemd_decompose(
        x_arr,
        n_imfs=n_imfs,
        n_trials=n_trials,
        noise_ratio=noise_ratio,
        seed=seed,
    )

    # Hilbert transform along time axis for all IMFs simultaneously
    analytic = hilbert(imfs, axis=1)
    c_hat = np.imag(analytic)
    amplitude = np.abs(analytic)
    energy = amplitude ** 2

    # Instantaneous phase and 2*pi-standardized instantaneous frequency (Eq. 9 & 10)
    phase = np.unwrap(np.angle(analytic), axis=1)
    # Backward difference at boundaries, central difference in interior within window
    raw_freq = np.gradient(phase, axis=1) / (2.0 * np.pi)

    frequency = np.zeros_like(raw_freq)
    t_idx = np.arange(L, dtype=np.float64)
    for j in range(n_imfs):
        if np.all(np.abs(imfs[j]) < 1e-12):
            continue
        if freq_smooth_method == "lowess":
            frac = max(5.0 / L, lowess_frac)
            smoothed = lowess(raw_freq[j], t_idx, frac=frac, it=3, return_sorted=False)
        else:
            win = min(11, L if L % 2 == 1 else L - 1)
            if win >= 5:
                smoothed = savgol_filter(raw_freq[j], window_length=win, polyorder=2, mode="interp")
            else:
                smoothed = raw_freq[j]
        # Physical instantaneous frequency of an IMF is positive (theta'(t) >= 0)
        frequency[j] = np.clip(smoothed, 1e-6, 0.5)

    lambdas = compute_end_effect_lambda(L)

    return HHTResult(
        x=x_arr,
        imfs=imfs,
        residual=residual,
        c_hat=c_hat,
        amplitude=amplitude,
        frequency=frequency,
        energy=energy,
        lambdas=lambdas,
    )


def low_pass_reconstruct(result: HHTResult, n_last_components: int = 3) -> np.ndarray:
    """
    Low-pass filter reconstruction (Section 2.4, Eq. 15 & Fig. 2):
    Uses the last `n_last_components` (including the residual term).
    For example, n_last_components=3 sums the last 2 IMFs + residual.
    """
    n_imfs_to_keep = max(0, n_last_components - 1)
    if n_imfs_to_keep == 0:
        return result.residual.copy()
    return np.sum(result.imfs[-n_imfs_to_keep:], axis=0) + result.residual


def high_pass_reconstruct(result: HHTResult, m_first_imfs: int = 2) -> np.ndarray:
    """
    High-pass filter reconstruction (Section 2.4, Eq. 16):
    Sums the first `m_first_imfs` high-frequency IMF components.
    """
    return np.sum(result.imfs[:m_first_imfs], axis=0)
