"""
Unit and mathematical verification tests for CEEMD, Hilbert Spectrum,
and strict zero-lookahead multi-day HHT Direct Phase (H=10 & H=20) signals.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
from src.hht import compute_end_effect_lambda, compute_hht
from src.hht_runner import extract_causal_windows_multiprocess, extract_multi_ticker_direct_scores


def test_ceemd_exact_reconstruction_and_monotonic_scales() -> None:
    rng = np.random.default_rng(7)
    t = np.arange(400, dtype=np.float64)
    x = 7.0 + 0.0015 * t + 0.06 * np.sin(2 * np.pi * t / 90.0) + 0.025 * np.sin(2 * np.pi * t / 14.0) + rng.normal(0, 0.01, len(t))

    res = compute_hht(x, n_imfs=6, n_trials=10, noise_ratio=0.15, freq_smooth_method="savgol", seed=42)

    recon = np.sum(res.imfs, axis=0) + res.residual
    max_err = float(np.max(np.abs(recon - x)))
    assert max_err < 1e-12, f"Expected exact CEEMD reconstruction, got {max_err}"

    lam = compute_end_effect_lambda(len(x))
    assert np.isclose(lam[0], -1.0) and np.isclose(lam[-1], 1.0)
    assert np.isclose(np.mean(lam), 0.0, atol=1e-12)

    mean_f1 = float(np.mean(res.frequency[0, 20:-20]))
    mean_f3 = float(np.mean(res.frequency[2, 20:-20]))
    assert mean_f1 > mean_f3 > 0.0, f"Expected f_1 ({mean_f1}) > f_3 ({mean_f3})"
    print(f"[PASS] CEEMD exact reconstruction (err={max_err:.2e}) & frequency hierarchy (f1={mean_f1:.3f} > f3={mean_f3:.3f})")


def test_strict_zero_future_leakage_multiday_direct_phase() -> None:
    """
    Prove that mutating future prices x[shock_idx:] by +5.0 log points (+14,741% price jump)
    has ZERO effect on causal HHT windows and multi-day HHT Direct Phase (H=10 & H=20) scores
    computed at shock_idx and earlier.
    """
    rng = np.random.default_rng(123)
    N = 260
    x_clean = 8.0 + np.cumsum(rng.normal(0.001, 0.018, size=N))
    x_shocked = x_clean.copy()
    shock_idx = N - 8
    x_shocked[shock_idx:] += 5.0

    test_start = 230  # 30 out-of-sample steps
    window_size = 120

    bank_clean = extract_causal_windows_multiprocess(
        x_clean, first_target_idx=test_start, window_size=window_size, n_imfs=6, n_trials=6, max_workers=2
    )
    bank_shocked = extract_causal_windows_multiprocess(
        x_shocked, first_target_idx=test_start, window_size=window_size, n_imfs=6, n_trials=6, max_workers=2
    )

    safe_step = shock_idx - test_start  # step predicting `shock_idx` using origin `shock_idx - 1`
    assert float(np.max(np.abs(bank_clean["imfs"][: safe_step + 1] - bank_shocked["imfs"][: safe_step + 1]))) == 0.0
    assert float(np.max(np.abs(bank_clean["c_hat"][: safe_step + 1] - bank_shocked["c_hat"][: safe_step + 1]))) == 0.0

    scores_clean = extract_multi_ticker_direct_scores({"IDX": x_clean}, test_start_idx=test_start, window_size=window_size, n_trials=6, max_workers=2)["IDX"]
    scores_shocked = extract_multi_ticker_direct_scores({"IDX": x_shocked}, test_start_idx=test_start, window_size=window_size, n_trials=6, max_workers=2)["IDX"]

    max_score_diff = float(np.max(np.abs(scores_clean[: safe_step + 1] - scores_shocked[: safe_step + 1])))
    assert max_score_diff == 0.0, f"Leakage in HHT Direct Phase! diff={max_score_diff}"
    print(f"[PASS] Strict zero-future-leakage verified for Multi-Day HHT Direct Phase H=10 & H=20 (max diff = {max_score_diff:.1e})")


if __name__ == "__main__":
    test_ceemd_exact_reconstruction_and_monotonic_scales()
    test_strict_zero_future_leakage_multiday_direct_phase()
