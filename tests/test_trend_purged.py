"""
Strict zero-future-leakage verification for H-day Purged Multi-Day Trend Models.
Proves that shocking future prices x[origin_test + 1 :] has ZERO effect on day `origin_test`
H-day trend predictions for H = 10!
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
from src.hht_runner import extract_causal_windows_multiprocess
from src.trend_models import run_purged_trend_lstm, run_purged_trend_rte


def test_purged_multiday_zero_leakage() -> None:
    rng = np.random.default_rng(2026)
    N = 280
    H = 10
    x_clean = 7.5 + np.cumsum(rng.normal(0.001, 0.02, size=N))
    x_shocked = x_clean.copy()

    # Shock from index `shock_idx` onward
    shock_idx = N - 15
    x_shocked[shock_idx:] += 8.0  # massive future jump

    # Extract causal windows for target indices [120 .. N-1] => origins [119 .. N-2]
    first_target = 120
    origins = np.arange(first_target - 1, N - 1)
    M = len(origins)
    test_count = 30

    bank_clean = extract_causal_windows_multiprocess(x_clean, first_target_idx=first_target, window_size=100, n_imfs=6, n_trials=6, max_workers=2)
    bank_shocked = extract_causal_windows_multiprocess(x_shocked, first_target_idx=first_target, window_size=100, n_imfs=6, n_trials=6, max_workers=2)

    def make_fwd_h(arr: np.ndarray) -> pd.Series:
        vals = np.zeros(M, dtype=np.float64)
        for m, orig in enumerate(origins):
            end_i = min(N - 1, orig + H)
            vals[m] = arr[end_i] - arr[orig]
        return pd.Series(vals, index=pd.date_range("2024-01-01", periods=M, freq="B"))

    fwd_clean = make_fwd_h(x_clean)
    fwd_shocked = make_fwd_h(x_shocked)

    rte_c = run_purged_trend_rte(bank_clean, fwd_clean, horizon=H, test_count=test_count, feature_mode="hht_complex_trend", train_window=100, retrain_every=1)
    rte_s = run_purged_trend_rte(bank_shocked, fwd_shocked, horizon=H, test_count=test_count, feature_mode="hht_complex_trend", train_window=100, retrain_every=1)

    lstm_c = run_purged_trend_lstm(bank_clean, fwd_clean, horizon=H, test_count=test_count, feature_mode="hht_complex_trend", train_window=100, retrain_every=1, seed=7)
    lstm_s = run_purged_trend_lstm(bank_shocked, fwd_shocked, horizon=H, test_count=test_count, feature_mode="hht_complex_trend", train_window=100, retrain_every=1, seed=7)

    # Every test step whose decision origin is < shock_idx (i.e. origin <= shock_idx - 1) MUST be 100% invariant!
    test_origins = origins[M - test_count :]
    safe_mask = test_origins < shock_idx
    assert np.sum(safe_mask) >= 10

    diff_rte = float(np.max(np.abs(rte_c["predictions"].values[safe_mask] - rte_s["predictions"].values[safe_mask])))
    diff_lstm = float(np.max(np.abs(lstm_c["predictions"].values[safe_mask] - lstm_s["predictions"].values[safe_mask])))
    assert diff_rte == 0.0 and diff_lstm == 0.0, f"Purge leak! rte={diff_rte}, lstm={diff_lstm}"
    print(f"[PASS] Purged H={H}-day zero-leakage verified on {int(np.sum(safe_mask))} pre-shock steps (max diff = 0.0)")


if __name__ == "__main__":
    test_purged_multiday_zero_leakage()
