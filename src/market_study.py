"""
Unified Leak-Free Multi-Market Multi-Day HHT Trend & Volatility-Targeted Futures Engine.

Executes the exact frozen research protocol (zero parameter re-tuning across markets):
  1. Pre-test CEEMD Multiscale Reconstruction & 1/f Hilbert Energy-Frequency Spectrum
  2. 5-Year (1,250-day) Multi-Day HHT Direct Phase [H=10, H=20], Non-Overlapping Pesaran-Timmermann
     Timing Audit across all 32 stocks, Dynamic Quarterly Top-N Breadth, and Cash-Aware Risk Filter
     vs. Plain Momentum, SMA-200, SMA-50, Buy & Hold, and Exposure-Matched Static Equity/Cash Mixes
  3. Causal Volatility-Targeted Index Futures & Hybrid Core-Overlay (1.5x, 2.0x, Vol-Target 15%/20%,
     Moreira-Muir Vol-Managed Always-Long control, SMA-200 Vol-Target control, and 3/5/10 bps cost stress)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
import numpy as np
import pandas as pd

from src.hht_runner import extract_multi_ticker_direct_scores


@dataclass
class MarketConfig:
    slug: str                    # e.g. "sp500" or "dax40"
    display_name: str            # e.g. "S&P 500 (^GSPC)" or "DAX 40 (^GDAXI)"
    futures_name: str            # e.g. "CME E-mini S&P 500" or "Eurex FDAX"
    index_ticker: str            # "^GSPC" or "^GDAXI"
    local_ccy: str               # "USD" or "EUR"
    adj_close_csv: Path
    turnover_csv: Path
    local_rate_csv: Path         # step-schedule ("effective_date,policy_rate_pct") OR daily rate CSV
    local_rate_is_step: bool     # True for ECB/BOJ schedule, False for daily ^IRX CSV
    usd_rate_csv: Path           # daily ^IRX CSV
    fx_local_per_usd_csv: Path | None = None  # None if local_ccy == "USD"
    base_cost_bps: float = 5.0


def non_overlapping_pt_z(actual_fwd: np.ndarray, pred_score: np.ndarray, horizon: int) -> tuple[float, float]:
    """Non-overlapping Pesaran-Timmermann z-statistic averaged across all `horizon` disjoint sub-grids."""
    from src.trend_models import pesaran_timmermann_test
    y_bin = (actual_fwd > 0).astype(float)
    x_bin = (pred_score > 0).astype(float)
    hit_pct = float(np.mean(y_bin == x_bin) * 100.0)
    z_list = []
    for offset in range(horizon):
        _, _, z_k = pesaran_timmermann_test(actual_fwd[offset::horizon], pred_score[offset::horizon])
        z_list.append(z_k)
    return hit_pct, float(np.mean(z_list))


def hac_mean_diff_test(a: pd.Series, b: pd.Series, lags: int = 20) -> tuple[float, float, float]:
    """Two-sided Bartlett-kernel Newey-West HAC t-test on paired daily return differences."""
    from scipy import stats
    diff = (a - b).dropna().values
    n = len(diff)
    u = diff - diff.mean()
    lrv = float(u @ u) / n
    for lag in range(1, lags + 1):
        lrv += 2.0 * (1.0 - lag / (lags + 1.0)) * float(u[lag:] @ u[:-lag]) / n
    t_val = float(diff.mean() / np.sqrt(max(lrv, 1e-18) / n))
    p_val = float(2.0 * (1.0 - stats.t.cdf(abs(t_val), df=n - 1)))
    return float(diff.mean() * 252.0 * 100.0), t_val, p_val


def cash_perf_summary(r: pd.Series, rf: pd.Series) -> dict[str, float]:
    r_c = r.dropna()
    rf_c = rf.reindex(r_c.index).fillna(0.0)
    eq = (1.0 + r_c).cumprod()
    n = len(r_c)
    cagr = float(eq.iloc[-1] ** (252.0 / n) - 1.0)
    vol = float(r_c.std(ddof=1) * np.sqrt(252.0))
    ex = r_c - rf_c
    ex_sr = float(ex.mean() / ex.std(ddof=1) * np.sqrt(252.0)) if ex.std(ddof=1) > 1e-10 else 0.0
    down = ex[ex < 0]
    dvol = float(np.sqrt(np.mean(down ** 2)) * np.sqrt(252.0)) if len(down) > 0 else 1e-10
    sortino = float(ex.mean() * 252.0 / dvol)
    mdd = float((eq / eq.cummax() - 1.0).min())
    calmar = cagr / abs(mdd) if mdd < -1e-10 else np.nan
    return {
        "total_return_pct": float((eq.iloc[-1] - 1.0) * 100.0),
        "cagr_pct": cagr * 100.0,
        "vol_pct": vol * 100.0,
        "excess_sharpe": ex_sr,
        "sortino": sortino,
        "max_dd_pct": mdd * 100.0,
        "calmar": calmar,
    }


def _load_daily_rate(csv_path: Path, is_step: bool, index: pd.DatetimeIndex) -> pd.Series:
    if is_step:
        s = pd.read_csv(csv_path, parse_dates=["effective_date"]).set_index("effective_date")["policy_rate_pct"]
        aligned = s.reindex(index.union(s.index)).ffill().reindex(index).bfill()
    else:
        s = pd.read_csv(csv_path, index_col=0, parse_dates=True).iloc[:, 0]
        aligned = s.reindex(index.union(s.index)).ffill().reindex(index).bfill()
    return (1.0 + aligned.shift(1).bfill() / 100.0) ** (1.0 / 252.0) - 1.0


def _causal_blended_vol(ret_series: pd.Series, floor_vol: float = 0.10) -> pd.Series:
    v21 = ret_series.rolling(21, min_periods=21).std(ddof=1) * np.sqrt(252.0)
    v63 = ret_series.rolling(63, min_periods=63).std(ddof=1) * np.sqrt(252.0)
    return (0.55 * v21 + 0.45 * v63).clip(lower=floor_vol)


def extract_yf_ticker_df(raw: pd.DataFrame, ticker: str | None) -> pd.DataFrame | None:
    """Safely extract a single ticker OHLCV frame from yf.download output (MultiIndex or flat)."""
    if raw is None or raw.empty or ticker is None:
        return None
    if isinstance(raw.columns, pd.MultiIndex):
        if ticker in raw.columns.get_level_values(0):
            return raw[ticker].copy()
        if ticker in raw.columns.get_level_values(1):
            return raw.xs(ticker, axis=1, level=1).copy()
        return None
    return raw.copy() if "Close" in raw.columns else None


def align_scores_by_decision_origin(
    scores_1d: np.ndarray,
    asset_index: pd.DatetimeIndex,
    target_us_dates: pd.DatetimeIndex,
    full_us_index: pd.DatetimeIndex,
) -> pd.Series:
    """
    Map cached HHT scores (length M, covering target bars `asset_index[-M:]`) back to their
    true decision-origin timestamps `asset_index[len(asset_index) - M - 1 : len(asset_index) - 1]`,
    then look up the latest origin `<= prev_us_date` for each US return `(prev_us_date -> target_us_date]`.
    Eliminates cross-calendar holiday lookahead when a foreign exchange (e.g. Tokyo) trades on a US holiday.
    """
    m = len(scores_1d)
    start_pos = len(asset_index) - m
    if start_pos < 1:
        raise ValueError(f"Insufficient asset_index length {len(asset_index)} for {m} scores.")
    origin_dates = asset_index[start_pos - 1 : len(asset_index) - 1]
    by_origin = pd.Series(np.asarray(scores_1d, dtype=np.float64), index=origin_dates)

    us_pos = full_us_index.get_indexer(target_us_dates)
    if np.any(us_pos < 1):
        raise ValueError("All target_us_dates must have a preceding bar in full_us_index.")
    prev_us_dates = full_us_index[us_pos - 1]
    aligned = (
        by_origin.reindex(origin_dates.union(prev_us_dates))
        .ffill()
        .reindex(prev_us_dates)
        .fillna(0.0)
        .values
    )
    return pd.Series(aligned, index=target_us_dates, dtype=np.float64)


def simulate_cash_etf_portfolio(
    legs: list[tuple[pd.Series, pd.Series, float]],
    r_cash: pd.Series,
    cost_bps: float = 5.0,
) -> tuple[pd.Series, float, float]:
    """
    Strictly causal cash-account ETF portfolio simulator (`$1,000` unlevered/2x-ETF rules):
      - `legs`: list of `(w_cap_i, r_asset_i, etf_leverage_L_i)` where `w_cap_i` is fraction
        of portfolio capital allocated to ETF `i` and `L_i` is the ETF's daily leverage (`1.0` or `2.0`).
      - Enforces `w_cap_i >= 0` and `sum_i w_cap_i <= 1.0` (zero margin borrowing).
      - Uninvested capital `1 - sum_i w_cap_i` earns `r_cash` (SGOV / 13w T-Bills).
      - Returns `(daily_net_returns, avg_capital_deployed_pct, avg_notional_exposure_pct)`.
    """
    idx = r_cash.index
    tot_cap = pd.Series(0.0, index=idx, dtype=np.float64)
    tot_ex = pd.Series(0.0, index=idx, dtype=np.float64)
    tot_turn = pd.Series(0.0, index=idx, dtype=np.float64)
    tot_notional = pd.Series(0.0, index=idx, dtype=np.float64)

    for w_cap_raw, r_asset_raw, lev in legs:
        w_cap = w_cap_raw.reindex(idx).fillna(0.0).astype(np.float64)
        r_asset = r_asset_raw.reindex(idx).fillna(0.0).astype(np.float64)
        if bool((w_cap < -1e-9).any()):
            raise ValueError(f"Negative ETF capital weight encountered: min={float(w_cap.min()):.6f}")
        w_cap = w_cap.clip(lower=0.0)
        tot_cap = tot_cap + w_cap
        w_notional = float(lev) * w_cap
        tot_notional = tot_notional + w_notional
        tot_ex = tot_ex + w_notional * (r_asset - r_cash)
        tot_turn = tot_turn + (w_notional - w_notional.shift(1).fillna(0.0)).abs()

    if bool((tot_cap > 1.0 + 1e-7).any()):
        raise ValueError(f"Total capital allocation exceeded 100%: max={float(tot_cap.max()):.6f}")

    r_port = r_cash + tot_ex - tot_turn * (cost_bps / 1e4)
    return r_port, float(tot_cap.mean() * 100.0), float(tot_notional.mean() * 100.0)


def _plot_fig1_spectral(
    cfg: MarketConfig,
    dates: pd.DatetimeIndex,
    hht_res,
    log_p_train: pd.DataFrame,
    top_tickers: list[str],
    out_path: Path,
) -> dict[str, float]:
    import src  # noqa: F401
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.hht import compute_hht, low_pass_reconstruct

    fig = plt.figure(figsize=(15.5, 10.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.15, 1.0])

    ax0 = fig.add_subplot(gs[0, 0])
    rec5 = np.exp(low_pass_reconstruct(hht_res, n_last_components=5))
    rec3 = np.exp(low_pass_reconstruct(hht_res, n_last_components=3))
    ax0.plot(dates, np.exp(hht_res.x), color="#4a5568", alpha=0.65, lw=1.0, label=cfg.display_name)
    ax0.plot(dates, rec5, color="#dd6b20", lw=1.25, label="CEEMD Low-Pass (Last 5 Comp.)")
    ax0.plot(dates, rec3, color="#1a365d", lw=1.65, label="CEEMD Low-Pass (Last 3 Comp.)")
    ax0.set_title(f"{cfg.display_name} — Zero-Lag CEEMD Multiscale Reconstruction", fontweight="bold")
    ax0.set_ylabel(f"Index Level ({cfg.local_ccy})")
    ax0.legend(loc="upper left", fontsize=8.5)
    ax0.grid(alpha=0.25)

    ax1 = fig.add_subplot(gs[0, 1])
    z_slice = slice(-500, None)
    ax1.plot(dates[z_slice], hht_res.imfs[3, z_slice], color="#2b6cb0", lw=1.4, label="Re: IMF 4 c_4(t)")
    ax1.plot(dates[z_slice], hht_res.c_hat[3, z_slice], color="#e53e3e", ls="--", lw=1.2, label="Im: Hilbert ĉ_4(t)")
    ax1.plot(dates[z_slice], hht_res.imfs[4, z_slice], color="#2f855a", lw=1.6, label="Re: IMF 5 c_5(t)")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_title(f"{cfg.display_name} Complex IMFs (500-Day Zoom: Quadrature Phase)", fontweight="bold")
    ax1.set_ylabel("Log-Amplitude")
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.grid(alpha=0.25)

    ax2 = fig.add_subplot(gs[1, 0])
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf"]
    margin = max(5, int(0.03 * len(hht_res.x)))
    lf_all, le_all = [], []
    for j in range(hht_res.imfs.shape[0]):
        fj = hht_res.frequency[j, margin:-margin]
        ej = hht_res.energy[j, margin:-margin]
        m = (fj > 2e-4) & (ej > 1e-10)
        if np.sum(m) < 10:
            continue
        ax2.scatter(fj[m], ej[m], s=5, alpha=0.35, color=colors[j % len(colors)], label=f"IMF {j + 1}")
        ax2.plot(np.mean(fj[m]), np.mean(ej[m]), marker="+", color="black", markersize=9, markeredgewidth=2.0)
        lf_all.append(np.log10(fj[m]))
        le_all.append(np.log10(ej[m]))

    lf_cat = np.concatenate(lf_all)
    le_cat = np.concatenate(le_all)
    slope_idx, ic_idx = np.polyfit(lf_cat, le_cat, 1)
    f_grid = np.logspace(np.min(lf_cat), np.max(lf_cat), 100)
    ax2.plot(f_grid, 10.0 ** (ic_idx + slope_idx * np.log10(f_grid)), color="black", lw=1.6, label=f"Slope: {slope_idx:.3f}")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Instantaneous Frequency f(t) [cycles/day]")
    ax2.set_ylabel("Instantaneous Energy E(t)")
    ax2.set_title(f"{cfg.display_name} Hilbert Energy-Frequency Spectrum", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0, markerscale=2.0)
    ax2.grid(alpha=0.25)

    ax3 = fig.add_subplot(gs[1, 1])
    slopes = {cfg.index_ticker: float(slope_idx)}
    for tk in top_tickers:
        r_tk = compute_hht(log_p_train[tk].values, n_imfs=6, n_trials=12, noise_ratio=0.15, freq_smooth_method="lowess", seed=42)
        lfs, les = [], []
        for j in range(6):
            fj = r_tk.frequency[j, margin:-margin]
            ej = r_tk.energy[j, margin:-margin]
            m = (fj > 2e-4) & (ej > 1e-10)
            if np.sum(m) >= 10:
                lfs.append(np.log10(fj[m]))
                les.append(np.log10(ej[m]))
        sl, _ = np.polyfit(np.concatenate(lfs), np.concatenate(les), 1)
        slopes[tk] = float(sl)

    names = list(slopes.keys())
    vals = [slopes[k] for k in names]
    ax3.barh(names[::-1], vals[::-1], color="#2b6cb0")
    ax3.axvline(-1.0, color="#c53030", ls="--", lw=1.3, label="1/f Pink-Noise Benchmark (-1.00)")
    ax3.set_xlabel("Log-Log Energy-Frequency Power-Law Slope")
    ax3.set_title(f"Multiscale Spectral Slopes: {cfg.index_ticker} & Top-5 Liquid Stocks", fontweight="bold")
    ax3.legend(loc="lower left", fontsize=8.5)
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    return slopes


def run_complete_market_study(cfg: MarketConfig, root_dir: Path) -> dict[str, Path]:
    import src  # noqa: F401
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy import stats
    from src.hht import compute_hht
    from src.trend_models import newey_west_alpha_test

    t0_global = time.perf_counter()
    cache_dir = root_dir / "data" / cfg.slug / "cache"
    tab_dir = root_dir / "results" / cfg.slug / "tables"
    fig_dir = root_dir / "results" / cfg.slug / "figures"
    cache_dir.mkdir(parents=True, exist_ok=True)
    tab_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    adj_loc = pd.read_csv(cfg.adj_close_csv, index_col=0, parse_dates=True)
    turn_loc = pd.read_csv(cfg.turnover_csv, index_col=0, parse_dates=True)
    idx = adj_loc.index
    stocks = [c for c in adj_loc.columns if c != cfg.index_ticker]
    has_fx = cfg.fx_local_per_usd_csv is not None and cfg.local_ccy != "USD"

    if has_fx:
        fx_loc_per_usd = pd.read_csv(cfg.fx_local_per_usd_csv, index_col=0, parse_dates=True).iloc[:, 0].reindex(idx).ffill().bfill()
        adj_usd = adj_loc.div(fx_loc_per_usd, axis=0)
    else:
        fx_loc_per_usd = pd.Series(1.0, index=idx)
        adj_usd = adj_loc.copy()

    log_loc = np.log(adj_loc)
    cash_loc_full = _load_daily_rate(cfg.local_rate_csv, cfg.local_rate_is_step, idx)
    cash_usd_full = _load_daily_rate(cfg.usd_rate_csv, False, idx)

    test_5y = 1250
    start_5y = len(idx) - test_5y
    dates_5y = idx[start_5y:]
    all_tks = [cfg.index_ticker] + stocks

    pre_turn = turn_loc[stocks].iloc[max(0, start_5y - 252) : start_5y].mean(axis=0).sort_values(ascending=False)
    top5_pre = pre_turn.iloc[:5].index.tolist()

    print(f"\n=== {cfg.display_name}: {len(idx)} trading days ({idx[0].date()} -> {idx[-1].date()}), {len(stocks)} stocks ===")
    print(f"Pre-test Top-5 Liquid Stocks ({cfg.local_ccy} Turnover): {top5_pre}")

    print("[1/4] Generating Pre-Test CEEMD + Hilbert Spectrum Figure...")
    pre_hht = compute_hht(log_loc[cfg.index_ticker].iloc[:start_5y].values, n_imfs=6, n_trials=15, noise_ratio=0.15, freq_smooth_method="lowess", seed=42)
    slopes = _plot_fig1_spectral(cfg, idx[:start_5y], pre_hht, log_loc.iloc[:start_5y], top5_pre, fig_dir / f"{cfg.slug}_fig1_ceemd_and_spectrum.png")
    print("  Spectral slopes:", {k: round(v, 3) for k, v in slopes.items()})

    scores_cache = cache_dir / f"{cfg.slug}_5y_direct_scores.npz"
    if scores_cache.exists():
        ld = np.load(scores_cache)
        cols_s = list(ld["cols"])
        hht10_df = pd.DataFrame(ld["hht10"], index=dates_5y, columns=cols_s)
        hht20_df = pd.DataFrame(ld["hht20"], index=dates_5y, columns=cols_s)
        pln10_df = pd.DataFrame(ld["pln10"], index=dates_5y, columns=cols_s)
        pln20_df = pd.DataFrame(ld["pln20"], index=dates_5y, columns=cols_s)
        print(f"[2/4] Loaded cached 5-year causal {cfg.slug} HHT Direct Phase scores (H=10 & H=20).")
    else:
        print(f"[2/4] Extracting {test_5y} strictly causal 5-year HHT windows across {len(all_tks)} {cfg.slug} series...")
        s_map = {tk: log_loc[tk].values for tk in all_tks}
        raw_s = extract_multi_ticker_direct_scores(s_map, test_start_idx=start_5y, window_size=300, n_trials=6, max_workers=6)
        hht10_df = pd.DataFrame({tk: raw_s[tk][:, 0] for tk in all_tks}, index=dates_5y)
        hht20_df = pd.DataFrame({tk: raw_s[tk][:, 1] for tk in all_tks}, index=dates_5y)
        pln10_df = pd.DataFrame({tk: raw_s[tk][:, 2] for tk in all_tks}, index=dates_5y)
        pln20_df = pd.DataFrame({tk: raw_s[tk][:, 3] for tk in all_tks}, index=dates_5y)
        np.savez_compressed(scores_cache, hht10=hht10_df.values, hht20=hht20_df.values, pln10=pln10_df.values, pln20=pln20_df.values, cols=np.array(all_tks))

    # Non-Overlapping Pesaran-Timmermann Audit
    pt_rows = []
    v10, v20 = test_5y - 10, test_5y - 20
    origs_5y = np.arange(start_5y - 1, len(idx) - 1)
    for tk in all_tks:
        arr = log_loc[tk].values
        f10 = np.array([arr[min(len(arr) - 1, o + 10)] - arr[o] for o in origs_5y])[:v10]
        f20 = np.array([arr[min(len(arr) - 1, o + 20)] - arr[o] for o in origs_5y])[:v20]
        h10_hit, h10_z = non_overlapping_pt_z(f10, hht10_df[tk].values[:v10], 10)
        _, p10_z = non_overlapping_pt_z(f10, pln10_df[tk].values[:v10], 10)
        h20_hit, h20_z = non_overlapping_pt_z(f20, hht20_df[tk].values[:v20], 20)
        _, p20_z = non_overlapping_pt_z(f20, pln20_df[tk].values[:v20], 20)
        pt_rows.append({
            "ticker": tk,
            "hht_hit_h10_pct": h10_hit,
            "hht_nonoverlap_z_h10": h10_z,
            "plain_nonoverlap_z_h10": p10_z,
            "hht_hit_h20_pct": h20_hit,
            "hht_nonoverlap_z_h20": h20_z,
            "plain_nonoverlap_z_h20": p20_z,
        })
    pt_df = pd.DataFrame(pt_rows)
    pt_df.to_csv(tab_dir / f"{cfg.slug}_5y_nonoverlap_timing.csv", index=False)

    st_pt = pt_df[pt_df["ticker"] != cfg.index_ticker]
    t_pt10, p_pt10 = stats.ttest_1samp(st_pt["hht_nonoverlap_z_h10"].values, 0.0)
    t_pt20, p_pt20 = stats.ttest_1samp(st_pt["hht_nonoverlap_z_h20"].values, 0.0)
    t_vs_p20, p_vs_p20 = stats.ttest_rel(st_pt["hht_nonoverlap_z_h20"].values, st_pt["plain_nonoverlap_z_h20"].values)
    print(
        f"  Non-Overlapping PT (32 stocks): H=10 mean z={st_pt['hht_nonoverlap_z_h10'].mean():+.3f} (t={t_pt10:+.2f}, p={p_pt10:.4f}) | "
        f"H=20 mean z={st_pt['hht_nonoverlap_z_h20'].mean():+.3f} (t={t_pt20:+.2f}, p={p_pt20:.4f}) | "
        f"HHT vs Plain H=20: t={t_vs_p20:+.2f} (p={p_vs_p20:.5f})"
    )

    sma200 = (log_loc - log_loc.rolling(200, min_periods=200).mean()).shift(1).iloc[start_5y:]
    sma50 = (log_loc - log_loc.rolling(50, min_periods=50).mean()).shift(1).iloc[start_5y:]

    ret_loc = adj_loc.pct_change().iloc[start_5y:]
    ret_usd = adj_usd.pct_change().iloc[start_5y:]
    cash_loc = cash_loc_full.iloc[start_5y:]
    cash_usd = cash_usd_full.iloc[start_5y:]

    views = [(cfg.local_ccy, cash_loc)]
    if has_fx:
        views.append(("USD", cash_usd))

    def eval_weights(raw_w: pd.DataFrame, h_tranche: int) -> dict:
        w = raw_w.rolling(h_tranche, min_periods=1).mean() if h_tranche > 1 else raw_w
        turn = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1)
        tc = turn * (cfg.base_cost_bps / 1e4)
        cw = (1.0 - w.sum(axis=1)).clip(lower=0.0)
        out = {
            cfg.local_ccy: (w * ret_loc[w.columns]).sum(axis=1) + cw * cash_loc - tc,
            "exposure": float(w.sum(axis=1).mean()),
            "turnover": float(turn.mean()),
        }
        if has_fx:
            out["USD"] = (w * ret_usd[w.columns]).sum(axis=1) + cw * cash_usd - tc
        return out

    print(f"[3/4] Evaluating Cash-Aware Index & Dynamic Top-N Portfolios (Net {cfg.base_cost_bps:.0f} bps)...")
    summary_5y, diff_5y = [], []
    w_idx_bh = pd.DataFrame(1.0, index=dates_5y, columns=[cfg.index_ticker])
    p_idx_bh = eval_weights(w_idx_bh, 1)
    p_idx_h10 = eval_weights(pd.DataFrame((hht10_df[cfg.index_ticker] > 0).astype(float).values, index=dates_5y, columns=[cfg.index_ticker]), 10)
    p_idx_h20 = eval_weights(pd.DataFrame((hht20_df[cfg.index_ticker] > 0).astype(float).values, index=dates_5y, columns=[cfg.index_ticker]), 20)
    p_idx_s200 = eval_weights(pd.DataFrame((sma200[cfg.index_ticker] > 0).astype(float).values, index=dates_5y, columns=[cfg.index_ticker]), 20)
    p_idx_s50 = eval_weights(pd.DataFrame((sma50[cfg.index_ticker] > 0).astype(float).values, index=dates_5y, columns=[cfg.index_ticker]), 20)
    p_idx_stat10 = eval_weights(w_idx_bh * p_idx_h10["exposure"], 1)

    for sname, pobj in [
        (f"{cfg.index_ticker} Buy & Hold", p_idx_bh),
        (f"{cfg.index_ticker} HHT Direct [H=10]", p_idx_h10),
        (f"{cfg.index_ticker} HHT Direct [H=20]", p_idx_h20),
        (f"{cfg.index_ticker} SMA-200 [H=20]", p_idx_s200),
        (f"{cfg.index_ticker} SMA-50 [H=20]", p_idx_s50),
        (f"{cfg.index_ticker} Static {p_idx_h10['exposure']*100:.1f}% Eq + Cash", p_idx_stat10),
    ]:
        for v_ccy, rf_s in views:
            st = cash_perf_summary(pobj[v_ccy], rf_s)
            nw = newey_west_alpha_test((pobj[v_ccy] - rf_s).values, (p_idx_bh[v_ccy] - rf_s).values, max_lags=20)
            summary_5y.append({
                "view": v_ccy, "universe": f"{cfg.index_ticker} Index Only", "top_n": 1, "strategy": sname,
                "exposure_pct": pobj["exposure"] * 100.0, "turnover_pct": pobj["turnover"] * 100.0,
                **st, "ann_alpha_vs_idx_pct": nw["ann_alpha_pct"], "beta_vs_idx": nw["beta"],
                "t_alpha_hac": nw["t_alpha_hac"], "p_alpha_hac": nw["p_alpha_hac"],
                "ann_alpha_vs_own_bh_pct": nw["ann_alpha_pct"], "t_alpha_own_bh": nw["t_alpha_hac"], "p_alpha_own_bh": nw["p_alpha_hac"],
            })

    for v_ccy, _ in views:
        for cname, pa, pb in [
            (f"{cfg.index_ticker} HHT[10] minus Static Mix", p_idx_h10[v_ccy], p_idx_stat10[v_ccy]),
            (f"{cfg.index_ticker} HHT[10] minus SMA-200[20]", p_idx_h10[v_ccy], p_idx_s200[v_ccy]),
            (f"{cfg.index_ticker} HHT[10] minus Buy & Hold", p_idx_h10[v_ccy], p_idx_bh[v_ccy]),
        ]:
            da, tv, pv = hac_mean_diff_test(pa, pb, lags=20)
            diff_5y.append({"view": v_ccy, "top_n": 1, "comparison": cname, "ann_diff_pct": da, "hac_t": tv, "p_two_sided": pv})

    n_grid = sorted(list({5, 10, 20, len(stocks)}))
    top10_curves_loc: dict[str, pd.Series] = {}
    cmap = {s: i for i, s in enumerate(stocks)}

    for top_n in n_grid:
        members: list[list[str]] = []
        curr_m: list[str] = []
        for t in range(test_5y):
            if t % 63 == 0:
                g = start_5y + t
                curr_m = turn_loc[stocks].iloc[max(0, g - 252) : g].mean(axis=0).sort_values(ascending=False).iloc[:top_n].index.tolist()
            members.append(curr_m)

        def build_mat(sc_df: pd.DataFrame | None, aligned: bool) -> pd.DataFrame:
            W = np.zeros((test_5y, len(stocks)), dtype=np.float64)
            sw = 1.0 / top_n
            if sc_df is None:
                for t in range(test_5y):
                    for s in members[t]:
                        W[t, cmap[s]] = sw
            else:
                iv = sc_df[cfg.index_ticker].values
                sv = sc_df[stocks].values
                for t in range(test_5y):
                    if aligned and iv[t] <= 0.0:
                        continue
                    for s in members[t]:
                        if sv[t, cmap[s]] > 0.0:
                            W[t, cmap[s]] = sw
            return pd.DataFrame(W, index=dates_5y, columns=stocks)

        w_bh_n = build_mat(None, False)
        p_bh_n = eval_weights(w_bh_n, 1)
        p_h10_al = eval_weights(build_mat(hht10_df, True), 10)
        p_h20_al = eval_weights(build_mat(hht20_df, True), 20)
        p_h20_un = eval_weights(build_mat(hht20_df, False), 20)
        p_pln20 = eval_weights(build_mat(pln20_df, True), 20)
        p_s200 = eval_weights(build_mat(sma200, True), 20)
        p_s50 = eval_weights(build_mat(sma50, True), 20)
        p_stat10 = eval_weights(w_bh_n * p_h10_al["exposure"], 1)

        if top_n == 10:
            top10_curves_loc = {
                "Dynamic Top-10 Buy & Hold": p_bh_n[cfg.local_ccy],
                "HHT Aligned [H=10]": p_h10_al[cfg.local_ccy],
                "HHT Unaligned [H=20]": p_h20_un[cfg.local_ccy],
                "SMA-200 Aligned [H=20]": p_s200[cfg.local_ccy],
                "Plain Momentum Aligned [H=20]": p_pln20[cfg.local_ccy],
                f"{cfg.index_ticker} Buy & Hold": p_idx_bh[cfg.local_ccy],
            }

        for sname, pobj in [
            ("Dynamic Top-N Buy & Hold", p_bh_n),
            ("HHT Aligned [H=10]", p_h10_al),
            ("HHT Aligned [H=20]", p_h20_al),
            ("HHT Unaligned [H=20]", p_h20_un),
            ("Plain Momentum Aligned [H=20]", p_pln20),
            ("SMA-200 Aligned [H=20]", p_s200),
            ("SMA-50 Aligned [H=20]", p_s50),
            ("Exposure-Matched Static Mix", p_stat10),
        ]:
            for v_ccy, rf_s in views:
                st = cash_perf_summary(pobj[v_ccy], rf_s)
                nw_idx = newey_west_alpha_test((pobj[v_ccy] - rf_s).values, (p_idx_bh[v_ccy] - rf_s).values, max_lags=20)
                nw_own = newey_west_alpha_test((pobj[v_ccy] - rf_s).values, (p_bh_n[v_ccy] - rf_s).values, max_lags=20)
                summary_5y.append({
                    "view": v_ccy, "universe": f"Dynamic Top-{top_n}", "top_n": top_n, "strategy": sname,
                    "exposure_pct": pobj["exposure"] * 100.0, "turnover_pct": pobj["turnover"] * 100.0,
                    **st, "ann_alpha_vs_idx_pct": nw_idx["ann_alpha_pct"], "beta_vs_idx": nw_idx["beta"],
                    "t_alpha_hac": nw_idx["t_alpha_hac"], "p_alpha_hac": nw_idx["p_alpha_hac"],
                    "ann_alpha_vs_own_bh_pct": nw_own["ann_alpha_pct"], "t_alpha_own_bh": nw_own["t_alpha_hac"], "p_alpha_own_bh": nw_own["p_alpha_hac"],
                })

        for v_ccy, _ in views:
            for cname, pa, pb in [
                ("HHT[10] Aligned minus Static Mix", p_h10_al[v_ccy], p_stat10[v_ccy]),
                ("HHT[20] Aligned minus SMA-200[20]", p_h20_al[v_ccy], p_s200[v_ccy]),
                ("HHT[20] Aligned minus Plain Mom[20]", p_h20_al[v_ccy], p_pln20[v_ccy]),
            ]:
                da, tv, pv = hac_mean_diff_test(pa, pb, lags=20)
                diff_5y.append({"view": v_ccy, "top_n": top_n, "comparison": cname, "ann_diff_pct": da, "hac_t": tv, "p_two_sided": pv})

    sum5y_df = pd.DataFrame(summary_5y)
    diff5y_df = pd.DataFrame(diff_5y)
    sum5y_df.to_csv(tab_dir / f"{cfg.slug}_5y_cash_aware_summary.csv", index=False)
    diff5y_df.to_csv(tab_dir / f"{cfg.slug}_5y_hac_diff_tests.csv", index=False)

    # Plot Figure 2: 5-Year Wealth & Drawdowns + Figure 3: Statistical Audit
    fig2, axes2 = plt.subplots(2, 2, figsize=(15.5, 9.8))
    style_map = {
        "Dynamic Top-10 Buy & Hold": ("#2b6cb0", "--", 1.5),
        "HHT Aligned [H=10]": ("#1a365d", "-", 2.2),
        "HHT Unaligned [H=20]": ("#2f855a", "-", 1.8),
        "SMA-200 Aligned [H=20]": ("#dd6b20", "-.", 1.5),
        "Plain Momentum Aligned [H=20]": ("#c53030", ":", 1.5),
        f"{cfg.index_ticker} Buy & Hold": ("#000000", ":", 1.5),
    }
    for k, (col, ls, lw) in style_map.items():
        eq = (1.0 + top10_curves_loc[k]).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        axes2[0, 0].plot(eq.index, eq.values, color=col, ls=ls, lw=lw, label=f"{k} ({eq.iloc[-1]-1:+.0%})")
        axes2[1, 0].plot(dd.index, dd.values, color=col, ls=ls, lw=1.3)
    axes2[0, 0].set_title(f"{cfg.display_name} Dynamic Top-10: 5Y Wealth ({cfg.local_ccy}, Net {cfg.base_cost_bps:.0f} bps)", fontweight="bold")
    axes2[0, 0].set_ylabel("Cumulative Wealth (1.0 = Initial)")
    axes2[0, 0].legend(loc="upper left", fontsize=8.0)
    axes2[0, 0].grid(alpha=0.25)
    axes2[1, 0].set_title(f"Underwater Drawdowns ({cfg.local_ccy}, %)", fontweight="bold")
    axes2[1, 0].set_ylabel("Drawdown (%)")
    axes2[1, 0].grid(alpha=0.25)

    # Right side of Fig 2: Non-Overlapping Timing Histogram (Top-Right) & Breadth Scaling own-basket HAC t-stats (Bottom-Right)
    axes2[0, 1].hist(st_pt["hht_nonoverlap_z_h20"], bins=10, alpha=0.65, color="#1a365d", label=f"HHT Direct [H=20] (mean z={st_pt['hht_nonoverlap_z_h20'].mean():+.2f})")
    axes2[0, 1].hist(st_pt["plain_nonoverlap_z_h20"], bins=10, alpha=0.50, color="#c53030", label=f"Plain Mom [H=20] (mean z={st_pt['plain_nonoverlap_z_h20'].mean():+.2f})")
    axes2[0, 1].axvline(0.0, color="black", lw=1.0)
    axes2[0, 1].axvline(1.96, color="#2f855a", ls="--", lw=1.2, label="z = +1.96 (5% two-sided)")
    axes2[0, 1].set_title(f"Non-Overlapping Pesaran-Timmermann z Across {len(st_pt)} Stocks", fontweight="bold")
    axes2[0, 1].set_xlabel("Non-Overlapping PT z-Statistic")
    axes2[0, 1].legend(loc="upper left", fontsize=8.0)
    axes2[0, 1].grid(alpha=0.25)

    loc_sum = sum5y_df[(sum5y_df["view"] == cfg.local_ccy) & (sum5y_df["top_n"] > 1)]
    x_pos = np.arange(len(n_grid))
    w_bar = 0.25
    for b_i, (sn, col) in enumerate([("HHT Aligned [H=10]", "#1a365d"), ("HHT Aligned [H=20]", "#2b6cb0"), ("SMA-200 Aligned [H=20]", "#dd6b20")]):
        t_vals = [float(loc_sum[(loc_sum["top_n"] == n) & (loc_sum["strategy"] == sn)]["t_alpha_own_bh"].iloc[0]) for n in n_grid]
        axes2[1, 1].bar(x_pos + (b_i - 1) * w_bar, t_vals, width=w_bar, color=col, label=sn)
    axes2[1, 1].axhline(1.96, color="#2f855a", ls="--", lw=1.2, label="t = +1.96 (p = 0.05)")
    axes2[1, 1].axhline(0.0, color="black", lw=0.9)
    axes2[1, 1].set_xticks(x_pos)
    axes2[1, 1].set_xticklabels([f"Top-{n}" for n in n_grid])
    axes2[1, 1].set_ylabel("HAC CAPM Alpha t-Stat (vs Own Top-N B&H)")
    axes2[1, 1].set_title("Breadth Scaling: CAPM Alpha t-Stat vs. Own Dynamic Basket", fontweight="bold")
    axes2[1, 1].legend(loc="best", fontsize=8.0)
    axes2[1, 1].grid(alpha=0.25)

    fig2.tight_layout()
    fig2.savefig(fig_dir / f"{cfg.slug}_fig2_5y_wealth_and_audit.png", dpi=155, bbox_inches="tight")
    plt.close(fig2)

    # =========================================================================
    # PART 3: CAUSAL VOLATILITY-TARGETED INDEX FUTURES & HYBRID CORE-OVERLAY
    # =========================================================================
    print(f"[4/4] Running {cfg.futures_name} Volatility-Targeted Futures Overlay & Cost Stress...")
    full_ret_loc = adj_loc.pct_change()
    idx_causal_vol = _causal_blended_vol(full_ret_loc[cfg.index_ticker]).shift(1).iloc[start_5y:]
    ex_idx_loc = ret_loc[cfg.index_ticker] - cash_loc

    sig_h10 = (hht10_df[cfg.index_ticker] > 0).astype(float).rolling(10, min_periods=1).mean()
    sig_h20 = (hht20_df[cfg.index_ticker] > 0).astype(float).rolling(20, min_periods=1).mean()
    sig_s200 = (sma200[cfg.index_ticker] > 0).astype(float).rolling(20, min_periods=1).mean()
    sig_bh = pd.Series(1.0, index=dates_5y)

    duty_h10 = sig_h10.expanding(min_periods=20).mean().clip(lower=0.30, upper=1.0).fillna(0.45)
    duty_h20 = sig_h20.expanding(min_periods=20).mean().clip(lower=0.30, upper=1.0).fillna(0.45)
    duty_s200 = sig_s200.expanding(min_periods=20).mean().clip(lower=0.40, upper=1.0).fillna(0.65)

    w_fut = {
        f"{cfg.index_ticker} Buy & Hold (1.0x)": sig_bh,
        f"Vol-Managed {cfg.index_ticker} Always-Long (20% Vol, Cap 2.5x)": (0.20 / idx_causal_vol).clip(upper=2.5),
        f"{cfg.index_ticker} HHT [H=10] Unlevered (1.0x Max)": sig_h10,
        f"{cfg.index_ticker} HHT [H=10] Fixed 1.5x Futures": (1.5 * sig_h10).clip(upper=1.5),
        f"{cfg.index_ticker} HHT [H=10] Fixed 2.0x Futures": (2.0 * sig_h10).clip(upper=2.0),
        f"{cfg.index_ticker} HHT [H=10] Vol-Target 15% (Cap 2.0x)": (sig_h10 * (0.15 / (idx_causal_vol * np.sqrt(duty_h10)))).clip(upper=2.0),
        f"{cfg.index_ticker} HHT [H=10] Vol-Target 20% (Cap 2.5x)": (sig_h10 * (0.20 / (idx_causal_vol * np.sqrt(duty_h10)))).clip(upper=2.5),
        f"{cfg.index_ticker} HHT [H=20] Vol-Target 20% (Cap 2.5x)": (sig_h20 * (0.20 / (idx_causal_vol * np.sqrt(duty_h20)))).clip(upper=2.5),
        f"{cfg.index_ticker} SMA-200 [H=20] Vol-Target 20% (Cap 2.5x)": (sig_s200 * (0.20 / (idx_causal_vol * np.sqrt(duty_s200)))).clip(upper=2.5),
    }

    # Hybrid Dynamic Top-20 Aligned + Index Futures Overlay
    m20: list[list[str]] = []
    cm20: list[str] = []
    for t in range(test_5y):
        if t % 63 == 0:
            g = start_5y + t
            cm20 = turn_loc[stocks].iloc[max(0, g - 252) : g].mean(axis=0).sort_values(ascending=False).iloc[:20].index.tolist()
        m20.append(cm20)
    W20 = np.zeros((test_5y, len(stocks)))
    iv10, sv10 = hht10_df[cfg.index_ticker].values, hht10_df[stocks].values
    for t in range(test_5y):
        if iv10[t] > 0:
            for s in m20[t]:
                if sv10[t, cmap[s]] > 0:
                    W20[t, cmap[s]] = 1.0 / 20.0
    w20_df = pd.DataFrame(W20, index=dates_5y, columns=stocks).rolling(10, min_periods=1).mean()
    st_ex_loc = (w20_df * (ret_loc[stocks].sub(cash_loc, axis=0))).sum(axis=1)
    st_turn = (w20_df - w20_df.shift(1).fillna(0.0)).abs().sum(axis=1)
    fut_ov_w = (sig_h10 * (0.14 / (idx_causal_vol * np.sqrt(duty_h10)))).clip(upper=1.25)

    def eval_fut(w_s: pd.Series, cost_bps: float) -> tuple[pd.Series, pd.Series]:
        turn = (w_s - w_s.shift(1).fillna(0.0)).abs()
        r_s = cash_loc + w_s * ex_idx_loc - turn * (cost_bps / 1e4)
        return r_s, turn

    r_bh_f, _ = eval_fut(sig_bh, cfg.base_cost_bps)
    fut_rows, fut_cost_rows, fut_diff_rows = [], [], []
    fut_series_loc: dict[str, pd.Series] = {}

    for label, w_s in w_fut.items():
        r_s, turn_s = eval_fut(w_s, cfg.base_cost_bps)
        st = cash_perf_summary(r_s, cash_loc)
        nw = newey_west_alpha_test((r_s - cash_loc).values, (r_bh_f - cash_loc).values, max_lags=20)
        fut_rows.append({
            "strategy": label, **st,
            "avg_notional_pct": float(w_s.mean() * 100.0),
            "max_notional_pct": float(w_s.max() * 100.0),
            "avg_daily_turn_pct": float(turn_s.mean() * 100.0),
            "ann_alpha_pct": nw["ann_alpha_pct"], "beta": nw["beta"],
            "t_alpha_hac": nw["t_alpha_hac"], "p_alpha_hac": nw["p_alpha_hac"],
        })
        fut_series_loc[label] = r_s

        r_3, _ = eval_fut(w_s, 3.0)
        r_10, _ = eval_fut(w_s, 10.0)
        s3 = cash_perf_summary(r_3, cash_loc)
        s10 = cash_perf_summary(r_10, cash_loc)
        fut_cost_rows.append({
            "strategy": label,
            "cagr_3bps": s3["cagr_pct"], "cagr_5bps": st["cagr_pct"], "cagr_10bps": s10["cagr_pct"],
            "sharpe_3bps": s3["excess_sharpe"], "sharpe_5bps": st["excess_sharpe"], "sharpe_10bps": s10["excess_sharpe"],
        })

    hyb_lbl = f"Hybrid: Top-20 Aligned + {cfg.index_ticker} Futures Overlay"
    tot_w_hyb = w20_df.sum(axis=1) + fut_ov_w
    tot_t_hyb = st_turn + (fut_ov_w - fut_ov_w.shift(1).fillna(0.0)).abs()
    r_hyb = cash_loc + st_ex_loc + fut_ov_w * ex_idx_loc - tot_t_hyb * (cfg.base_cost_bps / 1e4)
    st_hyb = cash_perf_summary(r_hyb, cash_loc)
    nw_hyb = newey_west_alpha_test((r_hyb - cash_loc).values, (r_bh_f - cash_loc).values, max_lags=20)
    fut_rows.append({
        "strategy": hyb_lbl, **st_hyb,
        "avg_notional_pct": float(tot_w_hyb.mean() * 100.0),
        "max_notional_pct": float(tot_w_hyb.max() * 100.0),
        "avg_daily_turn_pct": float(tot_t_hyb.mean() * 100.0),
        "ann_alpha_pct": nw_hyb["ann_alpha_pct"], "beta": nw_hyb["beta"],
        "t_alpha_hac": nw_hyb["t_alpha_hac"], "p_alpha_hac": nw_hyb["p_alpha_hac"],
    })
    fut_series_loc[hyb_lbl] = r_hyb

    for cname, ka, kb in [
        ("HHT[10] Vol-Target 20% minus Buy & Hold", f"{cfg.index_ticker} HHT [H=10] Vol-Target 20% (Cap 2.5x)", f"{cfg.index_ticker} Buy & Hold (1.0x)"),
        ("HHT[10] Vol-Target 20% minus Vol-Managed Always-Long", f"{cfg.index_ticker} HHT [H=10] Vol-Target 20% (Cap 2.5x)", f"Vol-Managed {cfg.index_ticker} Always-Long (20% Vol, Cap 2.5x)"),
        ("HHT[10] Vol-Target 20% minus SMA-200 Vol-Target 20%", f"{cfg.index_ticker} HHT [H=10] Vol-Target 20% (Cap 2.5x)", f"{cfg.index_ticker} SMA-200 [H=20] Vol-Target 20% (Cap 2.5x)"),
        ("HHT[10] Fixed 2.0x minus Buy & Hold", f"{cfg.index_ticker} HHT [H=10] Fixed 2.0x Futures", f"{cfg.index_ticker} Buy & Hold (1.0x)"),
        ("Hybrid Top-20 + Futures minus Buy & Hold", hyb_lbl, f"{cfg.index_ticker} Buy & Hold (1.0x)"),
    ]:
        da, tv, pv = hac_mean_diff_test(fut_series_loc[ka], fut_series_loc[kb], lags=20)
        fut_diff_rows.append({"view": cfg.local_ccy, "comparison": cname, "ann_return_diff_pct": da, "hac_t": tv, "p_two_sided": pv})

    fut_df = pd.DataFrame(fut_rows)
    fut_cost_df = pd.DataFrame(fut_cost_rows)
    fut_diff_df = pd.DataFrame(fut_diff_rows)
    fut_df.to_csv(tab_dir / f"{cfg.slug}_voltarget_futures_summary.csv", index=False)
    fut_cost_df.to_csv(tab_dir / f"{cfg.slug}_voltarget_cost_stress.csv", index=False)
    fut_diff_df.to_csv(tab_dir / f"{cfg.slug}_voltarget_hac_diffs.csv", index=False)

    # Plot Figure 3: Futures Overlay Wealth, Drawdowns, Frontier & Dynamic Leverage
    fig3, axes3 = plt.subplots(2, 2, figsize=(16.0, 10.6))
    p_keys = [
        (f"{cfg.index_ticker} HHT [H=10] Vol-Target 20% (Cap 2.5x)", "#1a365d", "-", 2.2),
        (hyb_lbl, "#2f855a", "-", 2.0),
        (f"{cfg.index_ticker} HHT [H=10] Fixed 2.0x Futures", "#2b6cb0", "-", 1.6),
        (f"Vol-Managed {cfg.index_ticker} Always-Long (20% Vol, Cap 2.5x)", "#805ad5", "--", 1.4),
        (f"{cfg.index_ticker} SMA-200 [H=20] Vol-Target 20% (Cap 2.5x)", "#c05621", "--", 1.4),
        (f"{cfg.index_ticker} Buy & Hold (1.0x)", "#000000", ":", 1.5),
    ]
    for key, col, ls, lw in p_keys:
        eq = (1.0 + fut_series_loc[key]).cumprod()
        dd = (eq / eq.cummax() - 1.0) * 100.0
        axes3[0, 0].plot(eq.index, eq.values, color=col, ls=ls, lw=lw, label=f"{key} ({eq.iloc[-1]-1:+.0%})")
        axes3[1, 0].plot(dd.index, dd.values, color=col, ls=ls, lw=1.3 if lw < 2 else 1.6)
    axes3[0, 0].set_title(f"{cfg.futures_name} Overlay: 5Y Cumulative Wealth ({cfg.local_ccy}, Net {cfg.base_cost_bps:.0f} bps)", fontweight="bold")
    axes3[0, 0].set_ylabel("Cumulative Wealth (1.0 = Initial)")
    axes3[0, 0].legend(loc="upper left", fontsize=7.6)
    axes3[0, 0].grid(alpha=0.25)
    axes3[1, 0].set_title(f"Underwater Drawdown Profile ({cfg.local_ccy}, %)", fontweight="bold")
    axes3[1, 0].set_ylabel("Drawdown (%)")
    axes3[1, 0].grid(alpha=0.25)

    # Risk-Return Frontier with alternating vertical label offsets sorted by CAGR to prevent overlap
    fut_sorted = fut_df.sort_values("cagr_pct").reset_index(drop=True)
    for r_i, row in fut_sorted.iterrows():
        nm = row["strategy"]
        is_hht = "HHT" in nm or "Hybrid" in nm
        col = "#1a365d" if "Vol-Target 20%" in nm and "HHT [H=10]" in nm else ("#2f855a" if "Hybrid" in nm else ("#2b6cb0" if is_hht else "#c53030"))
        mk = "o" if is_hht else "s"
        axes3[0, 1].scatter(row["vol_pct"], row["cagr_pct"], s=82, color=col, marker=mk, zorder=4)
        short = (
            nm.replace(f"{cfg.index_ticker} ", "")
            .replace(" (Cap 2.5x)", "")
            .replace(" (Cap 2.0x)", "")
            .replace(f"Vol-Managed {cfg.index_ticker} ", "Vol-Managed ")
            .replace(f"Hybrid: Top-20 Aligned + {cfg.index_ticker} ", "Hybrid Top-20 + ")
        )
        dy = 6 if (r_i % 2 == 1) else -9
        axes3[0, 1].annotate(short, (row["vol_pct"], row["cagr_pct"]), xytext=(6, dy), textcoords="offset points", fontsize=7.5)

    rf_ann = float(cash_loc.mean() * 252.0 * 100.0)
    bh_sr = float(fut_df.iloc[0]["excess_sharpe"])
    hht_sr = float(fut_df[fut_df["strategy"].str.contains(r"HHT \[H=10\] Unlevered")]["excess_sharpe"].iloc[0])
    v_max = max(26.0, float(fut_df["vol_pct"].max()) + 6.0)
    v_ray = np.linspace(4.0, v_max - 2.0, 50)
    axes3[0, 1].plot(v_ray, rf_ann + bh_sr * v_ray, color="black", ls="--", lw=1.1, alpha=0.6, label=f"Buy & Hold Sharpe Ray ({bh_sr:.2f})")
    axes3[0, 1].plot(v_ray, rf_ann + hht_sr * v_ray, color="#1a365d", ls=":", lw=1.2, alpha=0.7, label=f"HHT [H=10] Sharpe Ray ({hht_sr:.2f})")
    axes3[0, 1].set_xlim(4.0, v_max)
    axes3[0, 1].set_xlabel("Realized Annualized Volatility (%)")
    axes3[0, 1].set_ylabel(f"Net CAGR (%, {cfg.local_ccy})")
    axes3[0, 1].set_title(f"Risk-Return Efficiency Frontier ({cfg.local_ccy}, 2021-12 to 2026-12)", fontweight="bold")
    axes3[0, 1].legend(loc="upper left", fontsize=8.0)
    axes3[0, 1].grid(alpha=0.25)

    w_vt20 = w_fut[f"{cfg.index_ticker} HHT [H=10] Vol-Target 20% (Cap 2.5x)"]
    ax_l = axes3[1, 1]
    ax_l.fill_between(w_vt20.index, 0, w_vt20.values, color="#2b6cb0", alpha=0.35, label="HHT [H=10] Vol-Target 20% Leverage (x)")
    ax_l.plot(w_vt20.index, w_vt20.rolling(10, min_periods=1).mean().values, color="#1a365d", lw=1.2)
    ax_l.axhline(1.0, color="black", ls=":", lw=1.0, label="1.0x Unlevered Reference")
    ax_l.set_ylabel("Futures Notional Leverage (x)", color="#1a365d")
    ax_l.set_ylim(0, 2.75)
    ax_v = ax_l.twinx()
    ax_v.plot(idx_causal_vol.index, idx_causal_vol.values * 100.0, color="#e53e3e", lw=1.0, alpha=0.7, label=f"Causal {cfg.index_ticker} Vol (%)")
    ax_v.set_ylabel(f"Causal {cfg.index_ticker} Volatility (%)", color="#e53e3e")
    ax_v.grid(False)
    ax_l.set_title(f"Dynamic Futures Leverage vs. Causal {cfg.index_ticker} Volatility", fontweight="bold")
    ax_l.legend(loc="upper left", fontsize=7.8)
    ax_v.legend(loc="upper right", fontsize=7.8)
    ax_l.grid(alpha=0.25)

    fig3.tight_layout()
    fig3.savefig(fig_dir / f"{cfg.slug}_fig3_voltarget_futures_overlay.png", dpi=155, bbox_inches="tight")
    plt.close(fig3)

    cols_p = ["strategy", "cagr_pct", "vol_pct", "excess_sharpe", "max_dd_pct", "calmar", "avg_notional_pct", "ann_alpha_pct", "t_alpha_hac", "p_alpha_hac"]
    print(f"\n--- {cfg.display_name} FUTURES OVERLAY SUMMARY ({cfg.local_ccy}, NET {cfg.base_cost_bps:.0f} BPS) ---")
    print(fut_df[cols_p].to_string(index=False, float_format=lambda v: f"{v:7.2f}"))
    print(f"Completed {cfg.display_name} full study in {time.perf_counter() - t0_global:.1f}s.")

    return {"tables": tab_dir, "figures": fig_dir}
