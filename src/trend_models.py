"""
Purged Multi-Day HHT Trend Forecasting, Overlapping-Tranche Trend-Alignment Backtesting,
and Institutional Statistical Significance Suite (Newey-West HAC, Pesaran-Timmermann, DSR).
"""

from __future__ import annotations

import time
import numpy as np
import pandas as pd
from scipy import stats

from src.hht import compute_end_effect_lambda


def build_multiday_trend_features(
    causal_bank: dict[str, np.ndarray],
    feature_mode: str = "hht_trend",
    tau: int = 6,
    step_stride: int = 3,
) -> np.ndarray:
    """
    Construct strictly causal sequence features of shape (M, tau, D) tailored for
    multi-day trend forecasting (Section 2.4 Eq. 15-16 of Leung & Zhao, 2021).

    Samples `tau` points spaced by `step_stride` days up to the right boundary W-1
    (covering ~3-4 weeks of multiscale phase evolution ending at lambda = +1.0).

    feature_mode:
      - "plain_trend": multi-horizon plain log-returns (5d, 10d, 20d, 40d), local vol, + lambda
      - "hht_complex_trend": low-pass trend velocities (Eq. 15: modes 3..6 + residual),
        complex IMFs (c_j, c_hat_j) for trend modes j=3..6, high-pass noise energy ratio (Eq. 16),
        overextension (c_1 + c_2), + lambda
      - "hht_full_trend": adds instantaneous frequencies & amplitudes (f_j, a_j) for j=3..6
    """
    x_wins = causal_bank["x_wins"]       # (M, W)
    imfs = causal_bank["imfs"]           # (M, 6, W)
    c_hat = causal_bank["c_hat"]         # (M, 6, W)
    freq = causal_bank["frequency"]      # (M, 6, W)
    amp = causal_bank["amplitude"]       # (M, 6, W)

    M, W = x_wins.shape
    sample_idx = np.array([W - 1 - (tau - 1 - s) * step_stride for s in range(tau)], dtype=int)
    lam_full = compute_end_effect_lambda(W)
    lam_seq = np.broadcast_to(lam_full[sample_idx][None, :, None], (M, tau, 1)).astype(np.float32)

    dx1 = np.diff(x_wins, axis=1)
    win_vol = (np.std(dx1, axis=1, keepdims=True) + 1e-6).astype(np.float32)  # (M, 1)

    def _lag_diff(arr_2d: np.ndarray, k_lag: int) -> np.ndarray:
        # Returns (M, tau) differences at `sample_idx` over `k_lag` days strictly inside [0, W-1]
        out = np.empty((M, tau), dtype=np.float32)
        for s_i, idx in enumerate(sample_idx):
            prev = max(0, idx - k_lag)
            span = max(1, idx - prev)
            out[:, s_i] = ((arr_2d[:, idx] - arr_2d[:, prev]) / np.sqrt(span)) / win_vol[:, 0]
        return out

    if feature_mode == "plain_trend":
        r5 = _lag_diff(x_wins, 5)
        r10 = _lag_diff(x_wins, 10)
        r20 = _lag_diff(x_wins, 20)
        r40 = _lag_diff(x_wins, 40)
        # Rolling 10-day local volatility ratio vs window vol
        loc_vol = np.empty((M, tau), dtype=np.float32)
        for s_i, idx in enumerate(sample_idx):
            lo = max(0, idx - 10)
            loc_vol[:, s_i] = np.std(dx1[:, lo:idx], axis=1) / win_vol[:, 0]
        core = np.stack([r5, r10, r20, r40, loc_vol], axis=2)
        return np.concatenate([core, lam_seq], axis=2).astype(np.float32)

    # Low-pass reconstructions per Eq. (15): x_L^(m) = sum_{j>=m} c_j + r_n
    residual = x_wins - np.sum(imfs, axis=1)             # (M, W)
    x_low3 = np.sum(imfs[:, 2:, :], axis=1) + residual   # Swing + macro trend (modes 3..6 + r)
    x_low4 = np.sum(imfs[:, 3:, :], axis=1) + residual   # Medium + macro trend (modes 4..6 + r)
    x_high2 = imfs[:, 0, :] + imfs[:, 1, :]              # High-pass microstructure (Eq. 16: c_1 + c_2)

    v_low3_5 = _lag_diff(x_low3, 5)
    v_low4_10 = _lag_diff(x_low4, 10)
    v_res_20 = _lag_diff(residual, 20)

    # High-pass noise energy share (Eq. 14 & 16): (E1 + E2) / sum(E_j)
    energy = amp ** 2  # (M, 6, W)
    tot_e = np.sum(energy[:, :, sample_idx], axis=1) + 1e-10
    hf_energy_ratio = ((energy[:, 0, sample_idx] + energy[:, 1, sample_idx]) / tot_e).astype(np.float32)

    # Normalized high-pass overextension above smooth low-pass trend
    hf_dev = (x_high2[:, sample_idx] / (np.std(x_high2, axis=1, keepdims=True) + 1e-6)).astype(np.float32)

    # Complex IMFs (c_j, c_hat_j) for trend modes j = 2, 3, 4, 5 (IMF 3..6)
    trend_modes = [2, 3, 4, 5]
    c_feats = [v_low3_5, v_low4_10, v_res_20, hf_energy_ratio, hf_dev]

    for m_idx in trend_modes:
        c_std = np.std(imfs[:, m_idx, :], axis=1, keepdims=True) + 1e-6
        ch_std = np.std(c_hat[:, m_idx, :], axis=1, keepdims=True) + 1e-6
        c_feats.append((imfs[:, m_idx, sample_idx] / c_std).astype(np.float32))
        c_feats.append((c_hat[:, m_idx, sample_idx] / ch_std).astype(np.float32))

    if feature_mode == "hht_full_trend":
        for m_idx in trend_modes:
            fm = np.mean(freq[:, m_idx, :], axis=1, keepdims=True)
            fs = np.std(freq[:, m_idx, :], axis=1, keepdims=True) + 1e-6
            am = np.mean(amp[:, m_idx, :], axis=1, keepdims=True)
            astd = np.std(amp[:, m_idx, :], axis=1, keepdims=True) + 1e-6
            c_feats.append(((freq[:, m_idx, sample_idx] - fm) / fs).astype(np.float32))
            c_feats.append(((amp[:, m_idx, sample_idx] - am) / astd).astype(np.float32))
    elif feature_mode != "hht_complex_trend":
        raise ValueError(f"Unknown feature_mode: {feature_mode}")

    core = np.stack(c_feats, axis=2)  # (M, tau, F)
    return np.concatenate([core, lam_seq], axis=2).astype(np.float32)


def run_purged_trend_rte(
    causal_bank: dict[str, np.ndarray],
    forward_h_returns: pd.Series,
    horizon: int,
    test_count: int,
    feature_mode: str,
    train_window: int = 378,
    retrain_every: int = 10,
) -> dict:
    """
    Strictly purged walk-forward Boosted Tree Ensemble predicting H-day forward trend return.

    CRITICAL PURGE INVARIANT:
      At test step `i` (decision index `test_idx = train_total + i`), target `y[u]` measures
      `x[origin_u + H] - x[origin_u]`. That return is ONLY realized on or before `origin_{test_idx}`
      if `u + H <= test_idx`, i.e., `u <= test_idx - H`!
      Therefore training slice is STRICTLY `[tr_start : test_idx - horizon + 1]`? Wait:
      Let's check exact index math!
      Window `u` has origin `origin_u = first_origin + u`.
      Its H-day forward return uses `x[origin_u + H] - x[origin_u]`.
      At test window `test_idx`, we know prices up to `origin_{test_idx} = first_origin + test_idx`.
      Thus `origin_u + H <= origin_{test_idx}`  <==>  `u <= test_idx - H`!
      So Python slice `[: test_idx - horizon + 1]` has last index `test_idx - horizon`,
      whose target ends at `origin_{test_idx}` (100% known at decision time!).
    """
    from src.models import LSBoostRTE

    X_seq = build_multiday_trend_features(causal_bank, feature_mode=feature_mode, tau=5, step_stride=3)
    M = len(X_seq)
    train_total = M - test_count
    X_flat = X_seq.reshape(M, -1)
    y_all = forward_h_returns.values.astype(np.float64)

    preds = np.zeros(test_count, dtype=np.float64)
    model: LSBoostRTE | None = None
    alpha_val = 0.25

    for i in range(test_count):
        test_idx = train_total + i
        last_known_train_excl = test_idx - horizon + 1  # last included index is test_idx - horizon
        tr_start = max(0, last_known_train_excl - train_window)

        if model is None or (i % retrain_every == 0):
            X_win = X_flat[tr_start:last_known_train_excl]
            y_win = y_all[tr_start:last_known_train_excl]
            # Demean by rolling median/mean so model learns relative cycle inflection, not pure inflation drift
            y_med = float(np.median(y_win))
            y_c = y_win - y_med

            v_cut = int(0.80 * len(X_win)) - horizon
            if v_cut > 60:
                m_val = LSBoostRTE(
                    n_estimators=35, max_depth=2, learning_rate=0.035, subsample=0.80, min_samples_leaf=18, random_state=42 + i
                )
                m_val.fit(X_win[:v_cut], y_c[:v_cut])
                vp = m_val.predict(X_win[v_cut + horizon :])
                yv = y_c[v_cut + horizon :]
                alpha_val = float(np.clip(np.dot(vp, yv) / (np.dot(vp, vp) + 1e-8), 0.10, 0.75))

            model = LSBoostRTE(
                n_estimators=35, max_depth=2, learning_rate=0.035, subsample=0.80, min_samples_leaf=18, random_state=42 + i
            )
            model.fit(X_win, y_c)

        # Recent realized non-overlapping drift anchor (strictly known up to test_idx - horizon)
        recent_slice = y_all[max(0, last_known_train_excl - 42) : last_known_train_excl]
        drift_anchor = float(np.median(recent_slice)) if len(recent_slice) > 0 else 0.0
        preds[i] = 0.20 * drift_anchor + alpha_val * float(model.predict(X_flat[test_idx : test_idx + 1])[0])

    actual_test = forward_h_returns.iloc[train_total:]
    pred_s = pd.Series(preds, index=actual_test.index, name=f"RTE_{feature_mode}_H{horizon}")
    return {
        "predictions": pred_s,
        "actuals": actual_test,
        "mse": float(np.mean((actual_test.values - preds) ** 2)),
        "hit_rate": float(np.mean(np.sign(actual_test.values) == np.sign(preds))),
    }


def run_purged_trend_lstm(
    causal_bank: dict[str, np.ndarray],
    forward_h_returns: pd.Series,
    horizon: int,
    test_count: int,
    feature_mode: str,
    train_window: int = 378,
    retrain_every: int = 15,
    seed: int = 42,
) -> dict:
    """
    Strictly purged walk-forward 2-Layer LSTM predicting H-day forward trend return.
    Enforces `u <= test_idx - horizon` so zero future return overlap leaks into training.
    """
    import torch
    import torch.nn as nn
    from src.models import HHTLSTMNet

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(2)

    X_seq = build_multiday_trend_features(causal_bank, feature_mode=feature_mode, tau=6, step_stride=3)
    M, _, input_dim = X_seq.shape
    train_total = M - test_count
    y_all = forward_h_returns.values.astype(np.float32)

    init_end = train_total - horizon + 1
    init_start = max(0, init_end - train_window)
    X_init = X_seq[init_start:init_end]
    y_init = y_all[init_start:init_end]
    ym0 = float(np.median(y_init))
    ys0 = float(np.std(y_init)) + 1e-6

    loss_fn = nn.MSELoss()
    nets: list[HHTLSTMNet] = []
    opts: list[torch.optim.Optimizer] = []
    for r_i in range(2):
        torch.manual_seed(seed + 53 * r_i)
        net = HHTLSTMNet(input_dim, 64, 48, 32, 16, dropout=0.30)
        opt = torch.optim.Adam(net.parameters(), lr=1.0e-3, weight_decay=2e-3)
        Xt = torch.from_numpy(X_init)
        yt = torch.from_numpy((y_init - ym0) / ys0)
        net.train()
        for _ in range(18):
            opt.zero_grad()
            loss = loss_fn(net(Xt), yt)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        nets.append(net)
        opts.append(torch.optim.Adam(net.parameters(), lr=5e-4, weight_decay=2e-3))

    preds = np.zeros(test_count, dtype=np.float64)
    for i in range(test_count):
        test_idx = train_total + i
        last_excl = test_idx - horizon + 1
        tr_start = max(0, last_excl - train_window)
        y_win = y_all[tr_start:last_excl]
        ym = float(np.median(y_win))
        ys = float(np.std(y_win)) + 1e-6

        if i > 0 and (i % retrain_every == 0):
            X_up = torch.from_numpy(X_seq[tr_start:last_excl])
            y_up = torch.from_numpy((y_win - ym) / ys)
            w_rec = torch.linspace(0.7, 1.3, steps=len(y_up))
            for net, opt in zip(nets, opts):
                net.train()
                for _ in range(4):
                    opt.zero_grad()
                    out = net(X_up)
                    loss = torch.mean(w_rec * (out - y_up) ** 2)
                    loss.backward()
                    nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()

        X_te = torch.from_numpy(X_seq[test_idx : test_idx + 1])
        p_norm = 0.0
        for net in nets:
            net.eval()
            with torch.no_grad():
                p_norm += float(net(X_te).item())
        p_norm /= len(nets)
        recent_drift = float(np.median(y_all[max(0, last_excl - 42) : last_excl]))
        preds[i] = 0.20 * recent_drift + 0.30 * p_norm * ys

    actual_test = forward_h_returns.iloc[train_total:]
    pred_s = pd.Series(preds, index=actual_test.index, name=f"LSTM_{feature_mode}_H{horizon}")
    return {
        "predictions": pred_s,
        "actuals": actual_test,
        "mse": float(np.mean((actual_test.values - preds) ** 2)),
        "hit_rate": float(np.mean(np.sign(actual_test.values) == np.sign(preds))),
    }


def backtest_overlapping_trend_alignment(
    daily_simple_returns: pd.DataFrame,
    pred_trend_df: pd.DataFrame,
    horizon: int,
    index_ticker: str,
    stock_tickers: list[str],
    mode: str = "long_only",
    require_index_alignment: bool = True,
    include_index_sleeve: bool = True,
    cost_bps: float = 10.0,
) -> dict:
    """
    Jegadeesh-Titman overlapping H-day tranche Trend-Alignment portfolio execution.
    At day t close, signal `s_t in {-1, 0, +1}` commits 1/H of sleeve capital for the next H
    trading days (equivalently, total sleeve weight on day t+1 is the rolling H-day mean of
    signals `s_{t-H+1 .. t}`). Slashes turnover by Hx and eliminates rebalance-day luck!
    """
    dates = daily_simple_returns.index
    tradable = ([index_ticker] if include_index_sleeve else []) + list(stock_tickers)
    sleeve_w = 1.0 / len(tradable)

    raw_signals = pd.DataFrame(0.0, index=dates, columns=tradable)
    idx_p = pred_trend_df[index_ticker].values

    for st in stock_tickers:
        sp = pred_trend_df[st].values
        sig = np.zeros(len(dates), dtype=np.float64)
        if mode == "long_only":
            cond = (idx_p > 0.0) & (sp > 0.0) if require_index_alignment else (sp > 0.0)
            sig[cond] = sleeve_w
        elif mode == "long_short":
            cl = (idx_p > 0.0) & (sp > 0.0) if require_index_alignment else (sp > 0.0)
            cs = (idx_p < 0.0) & (sp < 0.0) if require_index_alignment else (sp < 0.0)
            sig[cl] = sleeve_w
            sig[cs] = -sleeve_w
        raw_signals[st] = sig

    if include_index_sleeve:
        maj = (len(stock_tickers) // 2) + 1
        npos = np.sum([pred_trend_df[st].values > 0.0 for st in stock_tickers], axis=0)
        nneg = np.sum([pred_trend_df[st].values < 0.0 for st in stock_tickers], axis=0)
        isig = np.zeros(len(dates), dtype=np.float64)
        if mode == "long_only":
            cond = (idx_p > 0.0) & (npos >= maj) if require_index_alignment else (idx_p > 0.0)
            isig[cond] = sleeve_w
        else:
            cl = (idx_p > 0.0) & (npos >= maj) if require_index_alignment else (idx_p > 0.0)
            cs = (idx_p < 0.0) & (nneg >= maj) if require_index_alignment else (idx_p < 0.0)
            isig[cl] = sleeve_w
            isig[cs] = -sleeve_w
        raw_signals[index_ticker] = isig

    # Overlapping H-day tranche weights: average of last H daily cohort signals
    weights = raw_signals.rolling(window=horizon, min_periods=1).mean()

    gross_ret = (weights * daily_simple_returns[tradable]).sum(axis=1)
    turnover = (weights - weights.shift(1).fillna(0.0)).abs().sum(axis=1)
    net_ret = gross_ret - turnover * (cost_bps / 1e4)

    return {
        "weights": weights,
        "gross_returns": gross_ret,
        "net_returns": net_ret,
        "turnover": turnover,
    }


def newey_west_alpha_test(
    strat_ret: np.ndarray,
    bench_ret: np.ndarray,
    max_lags: int = 10,
) -> dict[str, float]:
    """
    Compute OLS alpha & beta with Newey-West (1987) HAC standard errors to account for
    serial correlation and conditional heteroskedasticity.
    """
    y = np.asarray(strat_ret, dtype=np.float64)
    x = np.asarray(bench_ret, dtype=np.float64)
    T = len(y)
    X = np.column_stack([np.ones(T), x])
    beta_hat = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta_hat

    # Bartlett-kernel HAC covariance of X'u
    scores = X * u[:, None]  # (T, 2)
    S = (scores.T @ scores) / T
    for lag in range(1, max_lags + 1):
        w = 1.0 - lag / (max_lags + 1.0)
        gamma = (scores[lag:].T @ scores[:-lag]) / T
        S += w * (gamma + gamma.T)

    XtX_inv = np.linalg.inv((X.T @ X) / T)
    cov_beta = (XtX_inv @ S @ XtX_inv) / T
    se = np.sqrt(np.maximum(np.diag(cov_beta), 1e-18))

    alpha_daily = float(beta_hat[0])
    beta_val = float(beta_hat[1])
    t_alpha = alpha_daily / float(se[0])
    p_two_sided = float(2.0 * (1.0 - stats.t.cdf(abs(t_alpha), df=T - 2)))

    # Also Newey-West HAC t-stat of unconditional mean return (Sharpe significance)
    u0 = y - np.mean(y)
    var_nw = float(np.dot(u0, u0) / T)
    for lag in range(1, max_lags + 1):
        w = 1.0 - lag / (max_lags + 1.0)
        var_nw += 2.0 * w * float(np.dot(u0[lag:], u0[:-lag]) / T)
    se_mean = np.sqrt(max(var_nw, 1e-18) / T)
    t_mean = float(np.mean(y)) / se_mean
    p_mean_onesided = float(1.0 - stats.t.cdf(t_mean, df=T - 1))

    return {
        "ann_alpha_pct": alpha_daily * 252.0 * 100.0,
        "beta": beta_val,
        "t_alpha_hac": t_alpha,
        "p_alpha_hac": p_two_sided,
        "t_mean_hac": t_mean,
        "p_mean_onesided": p_mean_onesided,
    }


def pesaran_timmermann_test(actual: np.ndarray, predicted: np.ndarray) -> tuple[float, float, float]:
    """
    Pesaran-Timmermann (1992) non-parametric directional market-timing test.
    Adjusts raw hit rate for unconditional upward drift (e.g. bull markets where
    predicting >0 90% of the time trivially gets high raw hit rate without true skill!).
    Returns (raw_hit_pct, expected_random_hit_pct, pt_z_stat).
    """
    y = (np.asarray(actual) > 0).astype(float)
    x = (np.asarray(predicted) > 0).astype(float)
    n = len(y)
    p_hat = float(np.mean(y == x))
    py = float(np.mean(y))
    px = float(np.mean(x))
    p_star = py * px + (1.0 - py) * (1.0 - px)

    var_p_hat = p_star * (1.0 - p_star) / n
    var_p_star = (
        ((2.0 * py - 1.0) ** 2) * px * (1.0 - px) / n
        + ((2.0 * px - 1.0) ** 2) * py * (1.0 - py) / n
        + 4.0 * py * px * (1.0 - py) * (1.0 - px) / (n * n)
    )
    denom = np.sqrt(max(var_p_hat - var_p_star, 1e-12))
    z_pt = (p_hat - p_star) / denom
    return p_hat * 100.0, p_star * 100.0, float(z_pt)
