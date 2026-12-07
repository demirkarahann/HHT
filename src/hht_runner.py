"""
Standalone multiprocessing helper for causal CEEMD + HHT window extraction.
Kept separate from PyTorch imports so Windows ProcessPoolExecutor spawns cleanly and fast.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import os
import numpy as np

from src.hht import HHTResult, compute_hht


def _worker_hht(args: tuple[np.ndarray, int, int, float, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_win, n_imfs, n_trials, noise_ratio, seed = args
    res = compute_hht(
        x_win,
        n_imfs=n_imfs,
        n_trials=n_trials,
        noise_ratio=noise_ratio,
        freq_smooth_method="savgol",
        seed=seed,
    )
    # Return compact float32 arrays of shape (n_imfs, L) to minimize IPC serialization overhead
    return (
        res.imfs.astype(np.float32),
        res.c_hat.astype(np.float32),
        res.frequency.astype(np.float32),
        res.amplitude.astype(np.float32),
    )


def extract_causal_windows_multiprocess(
    log_price_series: np.ndarray,
    first_target_idx: int,
    window_size: int = 378,
    n_imfs: int = 6,
    n_trials: int = 10,
    noise_ratio: float = 0.15,
    max_workers: int | None = None,
) -> dict[str, np.ndarray]:
    """
    Extract strictly causal CEEMD + HHT windows for every target index in
    [first_target_idx, len(log_price_series) - 1].

    For target index `t_target`, decision origin is `origin = t_target - 1`,
    and the causal window is `log_price_series[origin - window_size + 1 : origin + 1]`.

    Returns compact arrays over all M = (N - first_target_idx) causal windows:
      - "x_wins": (M, W) float64
      - "imfs": (M, n_imfs, W) float32
      - "c_hat": (M, n_imfs, W) float32
      - "frequency": (M, n_imfs, W) float32
      - "amplitude": (M, n_imfs, W) float32
    """
    N = len(log_price_series)
    origins = list(range(first_target_idx - 1, N - 1))
    M = len(origins)

    tasks = []
    x_wins = np.empty((M, window_size), dtype=np.float64)
    for i, orig in enumerate(origins):
        start = orig - window_size + 1
        if start < 0:
            raise ValueError(f"Window size {window_size} exceeds history at origin {orig}")
        xw = log_price_series[start : orig + 1]
        x_wins[i] = xw
        tasks.append((xw, n_imfs, n_trials, noise_ratio, 1000 + i))

    workers = max_workers or min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        out_list = list(pool.map(_worker_hht, tasks, chunksize=max(4, M // (workers * 2))))

    imfs = np.stack([o[0] for o in out_list], axis=0)
    c_hat = np.stack([o[1] for o in out_list], axis=0)
    freq = np.stack([o[2] for o in out_list], axis=0)
    amp = np.stack([o[3] for o in out_list], axis=0)

    return {
        "x_wins": x_wins,
        "imfs": imfs,
        "c_hat": c_hat,
        "frequency": freq,
        "amplitude": amp,
    }


def _worker_boundary_direct_scores(args: tuple[np.ndarray, int, int]) -> tuple[float, float, float, float]:
    """
    Lightweight worker (no torch/pandas/matplotlib imports!) computing strictly causal
    right-boundary HHT Direct Phase scores (H=10 & H=20) + Plain Momentum scores (H=10 & H=20).
    """
    x_win, n_trials, seed = args
    res = compute_hht(
        x_win,
        n_imfs=6,
        n_trials=n_trials,
        noise_ratio=0.15,
        freq_smooth_method="savgol",
        seed=seed,
    )
    x_low4 = np.sum(res.imfs[3:, :], axis=0) + res.residual
    dx1 = np.diff(x_win)
    vol = float(np.std(dx1)) + 1e-6

    ch3_s = float(np.std(res.c_hat[2])) + 1e-6
    ch4_s = float(np.std(res.c_hat[3])) + 1e-6
    quad = -0.35 * float(res.c_hat[2, -1] / ch3_s) - 0.35 * float(res.c_hat[3, -1] / ch4_s)

    vel_10 = float(x_low4[-1] - x_low4[-11]) / (vol * np.sqrt(10.0))
    vel_15 = float(x_low4[-1] - x_low4[-16]) / (vol * np.sqrt(15.0))

    hht_s10 = vel_10 + quad
    hht_s20 = vel_15 + quad

    plain_s10 = float(x_win[-1] - x_win[-11]) / (vol * np.sqrt(10.0))
    plain_s20 = float(x_win[-1] - x_win[-21]) / (vol * np.sqrt(20.0))

    return hht_s10, hht_s20, plain_s10, plain_s20


def extract_multi_ticker_direct_scores(
    series_dict: dict[str, np.ndarray],
    test_start_idx: int,
    window_size: int = 300,
    n_trials: int = 6,
    max_workers: int = 4,
) -> dict[str, np.ndarray]:
    """
    Reuse a SINGLE lightweight ProcessPoolExecutor (4 workers, ~40MB each, zero PyTorch import!)
    across all tickers sequentially to avoid Windows pagefile commit spikes.
    Returns dict[ticker] -> ndarray of shape (T_test, 4) = [hht10, hht20, plain10, plain20].
    """
    import time
    out: dict[str, np.ndarray] = {}
    tickers = list(series_dict.keys())
    with ProcessPoolExecutor(max_workers=max_workers) as pool:
        for idx, tk in enumerate(tickers):
            t0 = time.perf_counter()
            arr = series_dict[tk]
            origins = list(range(test_start_idx - 1, len(arr) - 1))
            tasks = [
                (arr[orig - window_size + 1 : orig + 1], n_trials, 5000 + i)
                for i, orig in enumerate(origins)
            ]
            rows = list(pool.map(_worker_boundary_direct_scores, tasks, chunksize=32))
            out[tk] = np.asarray(rows, dtype=np.float64)
            if (idx + 1) % 5 == 0 or idx == 0 or idx == len(tickers) - 1:
                print(f"  [{idx + 1:2d}/{len(tickers)}] {tk:<9} ({time.perf_counter() - t0:.1f}s)")
    return out
