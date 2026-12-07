"""
Comprehensive Leak-Free Multi-Day HHT Trend Study on the Nikkei 225 (^N225) & Liquid TSE Constituents.

Covers:
  1. Hilbert Spectral Analysis & Multiscale Reconstruction on ^N225 (Fig. 1, 2, 3, 7 of Leung & Zhao 2021)
  2. 5-Year (1,250-day) Dynamic Breadth & Cash-Aware Risk-Filter Study across ^N225 + 32 TSE Blue Chips:
     - Compares HHT Direct Phase [H=10, H=20] against Plain Momentum, SMA-200, SMA-50,
       Dynamic Top-N Buy & Hold, ^N225 Buy & Hold, AND Exposure-Matched Static Equity/Cash Mixes
     - Pays realistic interest on uninvested cash (BOJ overnight call rate in JPY; 13w T-bills in USD)
     - Reports NON-OVERLAPPING Pesaran-Timmermann z-statistics and Newey-West HAC t-tests (5 bps TSE cost)
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hht_runner import extract_multi_ticker_direct_scores

DATA_DIR = ROOT / "data" / "nikkei225"
OUT_DIR = ROOT / "results" / "nikkei225" / "tables"
FIG_DIR = ROOT / "results" / "nikkei225" / "figures"
CACHE_DIR = DATA_DIR / "cache"

INDEX_TK = "^N225"
COST_BPS = 5.0  # Institutional Tokyo Stock Exchange commission + half-spread (5 bps one-way)


def non_overlapping_pt_z(actual_fwd: np.ndarray, pred_score: np.ndarray, horizon: int) -> tuple[float, float]:
    """
    Compute raw directional hit rate (%) and NON-OVERLAPPING Pesaran-Timmermann z-statistic
    by averaging PT z-scores across all `horizon` non-overlapping sub-grids `k::horizon`.
    Prevents the ~sqrt(horizon) inflation caused by overlapping multi-day forward returns.
    """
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
    mdd = float((eq / eq.cummax() - 1.0).min())
    calmar = cagr / abs(mdd) if mdd < -1e-10 else np.nan
    return {
        "total_return_pct": float((eq.iloc[-1] - 1.0) * 100.0),
        "cagr_pct": cagr * 100.0,
        "vol_pct": vol * 100.0,
        "excess_sharpe": ex_sr,
        "max_dd_pct": mdd * 100.0,
        "calmar": calmar,
    }


def plot_nikkei_spectral_figure(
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

    # Top-Left: ^N225 Price vs Zero-Lag CEEMD Low-Pass Reconstructions
    ax0 = fig.add_subplot(gs[0, 0])
    rec5 = np.exp(low_pass_reconstruct(hht_res, n_last_components=5))
    rec3 = np.exp(low_pass_reconstruct(hht_res, n_last_components=3))
    ax0.plot(dates, np.exp(hht_res.x), color="#4a5568", alpha=0.65, lw=1.0, label="Nikkei 225 (^N225)")
    ax0.plot(dates, rec5, color="#dd6b20", lw=1.25, label="CEEMD Low-Pass (Last 5 Comp.)")
    ax0.plot(dates, rec3, color="#1a365d", lw=1.65, label="CEEMD Low-Pass (Last 3 Comp.)")
    ax0.set_title("Nikkei 225 (^N225) — Zero-Lag CEEMD Multiscale Reconstruction", fontweight="bold")
    ax0.set_ylabel("Index Level (JPY)")
    ax0.legend(loc="upper left", fontsize=8.5)
    ax0.grid(alpha=0.25)

    # Top-Right: Complex IMF 4 & IMF 5 (Zoomed last 500 pre-test days to show quadrature phase clearly)
    ax1 = fig.add_subplot(gs[0, 1])
    z_slice = slice(-500, None)
    ax1.plot(dates[z_slice], hht_res.imfs[3, z_slice], color="#2b6cb0", lw=1.4, label="Re: IMF 4 c_4(t)")
    ax1.plot(dates[z_slice], hht_res.c_hat[3, z_slice], color="#e53e3e", ls="--", lw=1.2, label="Im: Hilbert ĉ_4(t)")
    ax1.plot(dates[z_slice], hht_res.imfs[4, z_slice], color="#2f855a", lw=1.6, label="Re: IMF 5 c_5(t)")
    ax1.axhline(0.0, color="black", lw=0.8)
    ax1.set_title("Nikkei 225 Complex IMFs (500-Day Zoom: Quadrature Phase Lead/Lag)", fontweight="bold")
    ax1.set_ylabel("Log-Amplitude")
    ax1.legend(loc="upper right", fontsize=8.2)
    ax1.grid(alpha=0.25)

    # Bottom-Left: Energy-Frequency Spectrum of ^N225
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
    slope_n225, ic_n225 = np.polyfit(lf_cat, le_cat, 1)
    f_grid = np.logspace(np.min(lf_cat), np.max(lf_cat), 100)
    ax2.plot(f_grid, 10.0 ** (ic_n225 + slope_n225 * np.log10(f_grid)), color="black", lw=1.6, label=f"Slope: {slope_n225:.3f}")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlabel("Instantaneous Frequency f(t) [cycles/day]")
    ax2.set_ylabel("Instantaneous Energy E(t)")
    ax2.set_title("Nikkei 225 Hilbert Energy-Frequency Spectrum (Fig. 7 Style)", fontweight="bold")
    ax2.legend(loc="upper right", fontsize=8.0, markerscale=2.0)
    ax2.grid(alpha=0.25)

    # Bottom-Right: Power-Law Slopes across ^N225 & Top-5 Liquid TSE Giants
    ax3 = fig.add_subplot(gs[1, 1])
    slopes = {INDEX_TK: float(slope_n225)}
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
    ax3.set_title("Multiscale Spectral Slopes: ^N225 & Top-5 TSE Liquid Stocks", fontweight="bold")
    ax3.legend(loc="lower left", fontsize=8.5)
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)
    return slopes


def main() -> None:
    import src  # noqa: F401
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from src.hht import compute_hht
    from src.trend_models import newey_west_alpha_test

    t0_global = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    adj_jpy = pd.read_csv(DATA_DIR / "nikkei_adj_close_jpy.csv", index_col=0, parse_dates=True)
    turn_jpy = pd.read_csv(DATA_DIR / "nikkei_turnover_jpy.csv", index_col=0, parse_dates=True)
    usdjpy = pd.read_csv(DATA_DIR / "usdjpy.csv", index_col=0, parse_dates=True).iloc[:, 0]
    adj_usd = adj_jpy.div(usdjpy, axis=0)

    log_jpy = np.log(adj_jpy)
    idx = adj_jpy.index
    stocks = [c for c in adj_jpy.columns if c != INDEX_TK]

    # Cash rates: BOJ uncollateralized overnight call rate (JPY) & US 13-week T-bills (USD)
    boj = pd.read_csv(ROOT / "data" / "rates" / "boj_policy_rate.csv", parse_dates=["effective_date"]).set_index("effective_date")["policy_rate_pct"]
    jpy_rate = boj.reindex(idx.union(boj.index)).ffill().reindex(idx)
    tb = pd.read_csv(ROOT / "data" / "rates" / "us_tbill_13w.csv", index_col=0, parse_dates=True).iloc[:, 0]
    usd_rate = tb.reindex(idx.union(tb.index)).ffill().reindex(idx).bfill()

    test_5y = 1250
    start_5y = len(idx) - test_5y
    dates_5y = idx[start_5y:]
    all_tks = [INDEX_TK] + stocks

    pre_turn = turn_jpy[stocks].iloc[max(0, start_5y - 252) : start_5y].mean(axis=0).sort_values(ascending=False)
    top5_pre = pre_turn.iloc[:5].index.tolist()

    print(f"Nikkei Dataset: {len(idx)} TSE trading days ({idx[0].date()} -> {idx[-1].date()}), {len(stocks)} stocks")
    print(f"Pre-Test Top-5 Liquid TSE Stocks (JPY Turnover): {top5_pre}")

    print("\n[1/3] Generating Nikkei 225 Pre-Test CEEMD + Hilbert Spectrum Figure...")
    n225_pre_hht = compute_hht(log_jpy[INDEX_TK].iloc[:start_5y].values, n_imfs=6, n_trials=15, noise_ratio=0.15, freq_smooth_method="lowess", seed=42)
    slopes = plot_nikkei_spectral_figure(idx[:start_5y], n225_pre_hht, log_jpy.iloc[:start_5y], top5_pre, FIG_DIR / "nikkei_fig1_ceemd_and_spectrum.png")
    print("  Spectral slopes:", {k: round(v, 3) for k, v in slopes.items()})

    scores_cache = CACHE_DIR / "nikkei_5y_jpy_direct_scores.npz"
    if scores_cache.exists():
        ld = np.load(scores_cache)
        cols_s = list(ld["cols"])
        hht10_df = pd.DataFrame(ld["hht10"], index=dates_5y, columns=cols_s)
        hht20_df = pd.DataFrame(ld["hht20"], index=dates_5y, columns=cols_s)
        pln10_df = pd.DataFrame(ld["pln10"], index=dates_5y, columns=cols_s)
        pln20_df = pd.DataFrame(ld["pln20"], index=dates_5y, columns=cols_s)
        print("\n[3/4] Loaded cached 5-year causal Nikkei HHT Direct scores.")
    else:
        print(f"\n[3/4] Extracting {test_5y} strictly causal 5-year HHT windows across {len(all_tks)} Nikkei series...")
        s_map = {tk: log_jpy[tk].values for tk in all_tks}
        raw_s = extract_multi_ticker_direct_scores(s_map, test_start_idx=start_5y, window_size=300, n_trials=6, max_workers=4)
        hht10_df = pd.DataFrame({tk: raw_s[tk][:, 0] for tk in all_tks}, index=dates_5y)
        hht20_df = pd.DataFrame({tk: raw_s[tk][:, 1] for tk in all_tks}, index=dates_5y)
        pln10_df = pd.DataFrame({tk: raw_s[tk][:, 2] for tk in all_tks}, index=dates_5y)
        pln20_df = pd.DataFrame({tk: raw_s[tk][:, 3] for tk in all_tks}, index=dates_5y)
        np.savez_compressed(
            scores_cache,
            hht10=hht10_df.values,
            hht20=hht20_df.values,
            pln10=pln10_df.values,
            pln20=pln20_df.values,
            cols=np.array(all_tks),
        )

    # Non-overlapping Pesaran-Timmermann Timing Audit across ^N225 + all TSE stocks
    pt_rows = []
    v10, v20 = test_5y - 10, test_5y - 20
    origs_5y = np.arange(start_5y - 1, len(idx) - 1)
    for tk in all_tks:
        arr = log_jpy[tk].values
        f10 = np.array([arr[min(len(arr) - 1, o + 10)] - arr[o] for o in origs_5y])[:v10]
        f20 = np.array([arr[min(len(arr) - 1, o + 20)] - arr[o] for o in origs_5y])[:v20]
        h10_hit, h10_z = non_overlapping_pt_z(f10, hht10_df[tk].values[:v10], 10)
        p10_hit, p10_z = non_overlapping_pt_z(f10, pln10_df[tk].values[:v10], 10)
        h20_hit, h20_z = non_overlapping_pt_z(f20, hht20_df[tk].values[:v20], 20)
        p20_hit, p20_z = non_overlapping_pt_z(f20, pln20_df[tk].values[:v20], 20)
        pt_rows.append(
            {
                "ticker": tk,
                "hht_hit_h10_pct": h10_hit,
                "hht_nonoverlap_z_h10": h10_z,
                "plain_nonoverlap_z_h10": p10_z,
                "hht_hit_h20_pct": h20_hit,
                "hht_nonoverlap_z_h20": h20_z,
                "plain_nonoverlap_z_h20": p20_z,
            }
        )
    pt_df = pd.DataFrame(pt_rows)
    pt_df.to_csv(OUT_DIR / "nikkei_5y_nonoverlap_timing.csv", index=False)

    st_only_pt = pt_df[pt_df["ticker"] != INDEX_TK]
    print(
        f"  Non-Overlapping PT z (H=20d): ^N225 = {pt_df.loc[pt_df.ticker==INDEX_TK, 'hht_nonoverlap_z_h20'].iloc[0]:+.2f} | "
        f"Across {len(st_only_pt)} stocks: Mean HHT z = {st_only_pt['hht_nonoverlap_z_h20'].mean():+.2f} "
        f"(z > 1.96: {(st_only_pt['hht_nonoverlap_z_h20'] > 1.96).sum()}/{len(st_only_pt)}) vs "
        f"Mean Plain z = {st_only_pt['plain_nonoverlap_z_h20'].mean():+.2f}"
    )

    # Causal SMA-200 and SMA-50 scores on log_jpy
    sma200 = (log_jpy - log_jpy.rolling(200, min_periods=200).mean()).shift(1).iloc[start_5y:]
    sma50 = (log_jpy - log_jpy.rolling(50, min_periods=50).mean()).shift(1).iloc[start_5y:]

    ret_jpy = adj_jpy.pct_change().iloc[start_5y:]
    ret_usd = adj_usd.pct_change().iloc[start_5y:]
    cash_jpy = ((1.0 + jpy_rate.shift(1) / 100.0) ** (1.0 / 252.0) - 1.0).iloc[start_5y:]
    cash_usd = ((1.0 + usd_rate.shift(1) / 100.0) ** (1.0 / 252.0) - 1.0).iloc[start_5y:]

    def eval_weights(raw_w: pd.DataFrame, h_tranche: int) -> dict:
        w = raw_w.rolling(h_tranche, min_periods=1).mean() if h_tranche > 1 else raw_w
        turn = (w - w.shift(1).fillna(0.0)).abs().sum(axis=1)
        tc = turn * (COST_BPS / 1e4)
        cw = (1.0 - w.sum(axis=1)).clip(lower=0.0)
        rj = (w * ret_jpy[w.columns]).sum(axis=1) + cw * cash_jpy - tc
        ru = (w * ret_usd[w.columns]).sum(axis=1) + cw * cash_usd - tc
        return {"JPY": rj, "USD": ru, "exposure": float(w.sum(axis=1).mean()), "turnover": float(turn.mean())}

    print("\n[4/4] Evaluating Standalone ^N225 & Dynamic Rolling Top-N Portfolios (Cash-Aware, 5 bps cost)...")
    summary_5y = []
    diff_5y = []
    plot_curves_jpy: dict[str, pd.Series] = {}
    plot_curves_usd: dict[str, pd.Series] = {}

    # 1. Standalone ^N225 Index Timing (N = 1: pure index trading!)
    w_n225_bh = pd.DataFrame(1.0, index=dates_5y, columns=[INDEX_TK])
    w_n225_hht10 = pd.DataFrame((hht10_df[INDEX_TK] > 0).astype(float).values, index=dates_5y, columns=[INDEX_TK])
    w_n225_hht20 = pd.DataFrame((hht20_df[INDEX_TK] > 0).astype(float).values, index=dates_5y, columns=[INDEX_TK])
    w_n225_s200 = pd.DataFrame((sma200[INDEX_TK] > 0).astype(float).values, index=dates_5y, columns=[INDEX_TK])
    w_n225_s50 = pd.DataFrame((sma50[INDEX_TK] > 0).astype(float).values, index=dates_5y, columns=[INDEX_TK])

    p_idx_bh = eval_weights(w_n225_bh, 1)
    p_idx_h10 = eval_weights(w_n225_hht10, 10)
    p_idx_h20 = eval_weights(w_n225_hht20, 20)
    p_idx_s200 = eval_weights(w_n225_s200, 20)
    p_idx_s50 = eval_weights(w_n225_s50, 20)
    p_idx_stat20 = eval_weights(w_n225_bh * p_idx_h20["exposure"], 1)

    for sname, pobj in [
        ("^N225 Buy & Hold", p_idx_bh),
        ("^N225 HHT Direct [H=10]", p_idx_h10),
        ("^N225 HHT Direct [H=20]", p_idx_h20),
        ("^N225 SMA-200 [H=20]", p_idx_s200),
        ("^N225 SMA-50 [H=20]", p_idx_s50),
        (f"^N225 Static {p_idx_h20['exposure']*100:.1f}% Eq + Cash", p_idx_stat20),
    ]:
        for view, rf_s in [("JPY", cash_jpy), ("USD", cash_usd)]:
            st = cash_perf_summary(pobj[view], rf_s)
            nw = newey_west_alpha_test((pobj[view] - rf_s).values, (p_idx_bh[view] - rf_s).values, max_lags=20)
            summary_5y.append(
                {
                    "view": view,
                    "universe": "^N225 Index Only",
                    "top_n": 1,
                    "strategy": sname,
                    "exposure_pct": pobj["exposure"] * 100.0,
                    "turnover_pct": pobj["turnover"] * 100.0,
                    **st,
                    "ann_alpha_vs_n225_pct": nw["ann_alpha_pct"],
                    "beta_vs_n225": nw["beta"],
                    "t_alpha_hac": nw["t_alpha_hac"],
                    "p_alpha_hac": nw["p_alpha_hac"],
                }
            )
    for view in ["JPY", "USD"]:
        for cname, pa, pb in [
            ("^N225 HHT[20] minus SMA-200[20]", p_idx_h20[view], p_idx_s200[view]),
            ("^N225 HHT[20] minus Static Mix", p_idx_h20[view], p_idx_stat20[view]),
            ("^N225 HHT[10] minus Buy & Hold", p_idx_h10[view], p_idx_bh[view]),
        ]:
            da, tv, pv = hac_mean_diff_test(pa, pb, lags=20)
            diff_5y.append({"view": view, "top_n": 1, "comparison": cname, "ann_diff_pct": da, "hac_t": tv, "p_two_sided": pv})

    # 2. Dynamic Quarterly Rolling Top-N TSE Constituents + ^N225 Alignment
    n_grid = sorted(list({5, 10, 20, len(stocks)}))
    for top_n in n_grid:
        members = []
        curr_m: list[str] = []
        for t in range(test_5y):
            if t % 63 == 0:
                g = start_5y + t
                curr_m = turn_jpy[stocks].iloc[max(0, g - 252) : g].mean(axis=0).sort_values(ascending=False).iloc[:top_n].index.tolist()
            members.append(curr_m)

        def make_stock_w(score_df: pd.DataFrame, mode: str) -> pd.DataFrame:
            W = np.zeros((test_5y, len(stocks)), dtype=np.float64)
            c_map = {s: i for i, s in enumerate(stocks)}
            iv = score_df[INDEX_TK].values
            sv = score_df[stocks].values
            for t in range(test_5y):
                m = members[t]
                sw = 1.0 / len(m)
                if mode == "bh":
                    for s in m:
                        W[t, c_map[s]] = sw
                elif mode == "aligned":
                    if iv[t] > 0:
                        for s in m:
                            if sv[t, c_map[s]] > 0:
                                W[t, c_map[s]] = sw
                elif mode == "unaligned":
                    for s in m:
                        if sv[t, c_map[s]] > 0:
                            W[t, c_map[s]] = sw
            return pd.DataFrame(W, index=dates_5y, columns=stocks)

        w_bh = make_stock_w(hht20_df, "bh")
        p_bh = eval_weights(w_bh, 1)
        p_h10 = eval_weights(make_stock_w(hht10_df, "aligned"), 10)
        p_h20 = eval_weights(make_stock_w(hht20_df, "aligned"), 20)
        p_un20 = eval_weights(make_stock_w(hht20_df, "unaligned"), 20)
        p_pl20 = eval_weights(make_stock_w(pln20_df, "aligned"), 20)
        p_s200 = eval_weights(make_stock_w(sma200, "aligned"), 20)
        p_s50 = eval_weights(make_stock_w(sma50, "aligned"), 20)
        p_stat = eval_weights(w_bh * p_h20["exposure"], 1)

        for sname, pobj in [
            ("Dynamic Top-N Buy & Hold", p_bh),
            ("HHT Aligned [H=10]", p_h10),
            ("HHT Aligned [H=20]", p_h20),
            ("HHT Unaligned [H=20]", p_un20),
            ("Plain Momentum Aligned [H=20]", p_pl20),
            ("SMA-200 Aligned [H=20]", p_s200),
            ("SMA-50 Aligned [H=20]", p_s50),
            ("Exposure-Matched Static Mix", p_stat),
        ]:
            for view, rf_s in [("JPY", cash_jpy), ("USD", cash_usd)]:
                st = cash_perf_summary(pobj[view], rf_s)
                nw = newey_west_alpha_test((pobj[view] - rf_s).values, (p_idx_bh[view] - rf_s).values, max_lags=20)
                summary_5y.append(
                    {
                        "view": view,
                        "universe": f"Dynamic Top-{top_n}",
                        "top_n": top_n,
                        "strategy": sname,
                        "exposure_pct": pobj["exposure"] * 100.0,
                        "turnover_pct": pobj["turnover"] * 100.0,
                        **st,
                        "ann_alpha_vs_n225_pct": nw["ann_alpha_pct"],
                        "beta_vs_n225": nw["beta"],
                        "t_alpha_hac": nw["t_alpha_hac"],
                        "p_alpha_hac": nw["p_alpha_hac"],
                    }
                )

        for view in ["JPY", "USD"]:
            for cname, pa, pb in [
                ("HHT Aligned[20] minus SMA-200 Aligned[20]", p_h20[view], p_s200[view]),
                ("HHT Aligned[20] minus SMA-50 Aligned[20]", p_h20[view], p_s50[view]),
                ("HHT Aligned[20] minus Static Exposure Mix", p_h20[view], p_stat[view]),
                ("HHT Aligned[20] minus Plain Mom Aligned[20]", p_h20[view], p_pl20[view]),
            ]:
                da, tv, pv = hac_mean_diff_test(pa, pb, lags=20)
                diff_5y.append({"view": view, "top_n": top_n, "comparison": cname, "ann_diff_pct": da, "hac_t": tv, "p_two_sided": pv})

        if top_n == 10:
            plot_curves_jpy = {
                "HHT Aligned [H=20] (Top-10)": p_h20["JPY"],
                "HHT Aligned [H=10] (Top-10)": p_h10["JPY"],
                "Exposure-Matched Static Mix (Top-10)": p_stat["JPY"],
                "SMA-200 Aligned [H=20] (Top-10)": p_s200["JPY"],
                "SMA-50 Aligned [H=20] (Top-10)": p_s50["JPY"],
                "Dynamic Top-10 Buy & Hold": p_bh["JPY"],
                "Nikkei 225 (^N225) Buy & Hold": p_idx_bh["JPY"],
            }
            plot_curves_usd = {
                "HHT Aligned [H=20] (Top-10)": p_h20["USD"],
                "HHT Aligned [H=10] (Top-10)": p_h10["USD"],
                "Exposure-Matched Static Mix (Top-10)": p_stat["USD"],
                "SMA-200 Aligned [H=20] (Top-10)": p_s200["USD"],
                "SMA-50 Aligned [H=20] (Top-10)": p_s50["USD"],
                "Dynamic Top-10 Buy & Hold": p_bh["USD"],
                "Nikkei 225 (^N225) Buy & Hold": p_idx_bh["USD"],
            }

    sum5_df = pd.DataFrame(summary_5y)
    dif5_df = pd.DataFrame(diff_5y)
    sum5_df.to_csv(OUT_DIR / "nikkei_5y_cash_aware_summary.csv", index=False)
    dif5_df.to_csv(OUT_DIR / "nikkei_5y_hac_diff_tests.csv", index=False)

    # =========================================================================
    # GENERATE FIGURES 2 & 3
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15.8, 10.5))
    cols_p = ["#1a365d", "#2b6cb0", "#2f855a", "#c05621", "#dd6b20", "#805ad5", "#000000"]
    for col_i, (vname, cdict) in enumerate([("JPY (BOJ Cash Rate)", plot_curves_jpy), ("USD (US T-Bill Cash)", plot_curves_usd)]):
        for i, (lbl, rs) in enumerate(cdict.items()):
            eq = (1.0 + rs).cumprod()
            dd = (eq / eq.cummax() - 1.0) * 100.0
            ls = "--" if ("Buy & Hold" in lbl or "SMA" in lbl) else ("-." if "Static" in lbl else "-")
            lw = 2.1 if "HHT Aligned [H=20]" in lbl else (1.8 if "Static" in lbl else 1.25)
            axes[0, col_i].plot(eq.index, eq.values, label=f"{lbl} ({eq.iloc[-1]-1:+.1%})", color=cols_p[i % len(cols_p)], ls=ls, lw=lw)
            axes[1, col_i].plot(dd.index, dd.values, color=cols_p[i % len(cols_p)], ls=ls, lw=1.15)
        axes[0, col_i].set_title(f"Nikkei Dynamic Top-10: 5-Year Wealth in {vname} (Net 5 bps)", fontweight="bold")
        axes[0, col_i].set_ylabel("Cumulative Wealth (1.0 = Start)")
        axes[0, col_i].legend(loc="upper left", fontsize=7.8)
        axes[0, col_i].grid(alpha=0.25)
        axes[1, col_i].set_title(f"Underwater Drawdown Profile (%) — {vname}", fontweight="bold")
        axes[1, col_i].set_ylabel("Drawdown (%)")
        axes[1, col_i].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "nikkei_fig2_5y_wealth_and_drawdowns.png", dpi=155, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: Breadth HAC Alpha t-Stats, Non-Overlapping PT Distribution, & HHT minus Benchmark HAC t-Stats
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.3))

    jpy_sub = sum5_df[sum5_df["view"] == "JPY"]
    for strat_lbl, col, mk in [
        ("HHT Aligned [H=20]", "#1a365d", "o"),
        ("HHT Aligned [H=10]", "#2b6cb0", "s"),
        ("SMA-200 Aligned [H=20]", "#c05621", "^"),
        ("Exposure-Matched Static Mix", "#2f855a", "d"),
    ]:
        s_b = jpy_sub[(jpy_sub["strategy"] == strat_lbl) & (jpy_sub["top_n"] > 1)].sort_values("top_n")
        axes[0].plot(s_b["top_n"], s_b["t_alpha_hac"], marker=mk, lw=1.8, color=col, label=strat_lbl)
    axes[0].axhline(1.96, color="#c53030", ls="--", lw=1.2, label="t = +1.96 (p = 0.05)")
    axes[0].axhline(0.0, color="black", lw=0.8)
    axes[0].set_xlabel("Dynamic Rolling Top-N TSE Stocks")
    axes[0].set_ylabel("Newey-West HAC Excess Alpha t-Stat vs ^N225 (JPY)")
    axes[0].set_title("Breadth Scaling: Excess Alpha t-Stat vs ^N225", fontweight="bold")
    axes[0].legend(loc="best", fontsize=7.8)
    axes[0].grid(alpha=0.25)

    bins = np.linspace(-2.5, 2.5, 18)
    axes[1].hist(st_only_pt["hht_nonoverlap_z_h20"], bins=bins, alpha=0.65, color="#2b6cb0", label=f"HHT [H=20] (Mean z={st_only_pt['hht_nonoverlap_z_h20'].mean():+.2f})")
    axes[1].hist(st_only_pt["plain_nonoverlap_z_h20"], bins=bins, alpha=0.50, color="#a0aec0", label=f"Plain 20d (Mean z={st_only_pt['plain_nonoverlap_z_h20'].mean():+.2f})")
    axes[1].axvline(1.96, color="#c53030", ls="--", lw=1.2, label="z = +1.96")
    axes[1].axvline(0.0, color="black", lw=0.8)
    axes[1].set_xlabel("Non-Overlapping Pesaran-Timmermann z-Stat (H=20d)")
    axes[1].set_ylabel("Number of TSE Stocks")
    axes[1].set_title(f"Non-Overlapping Timing z-Scores ({len(st_only_pt)} TSE Stocks)", fontweight="bold")
    axes[1].legend(loc="upper left", fontsize=7.8)
    axes[1].grid(alpha=0.25)

    d_top10 = dif5_df[(dif5_df["view"] == "JPY") & (dif5_df["top_n"].isin([1, 10]))].copy()
    d_top10["lbl"] = "[N=" + d_top10["top_n"].astype(str) + "] " + d_top10["comparison"]
    bar_c = ["#2f855a" if abs(v) >= 1.96 else ("#2b6cb0" if v > 0 else "#a0aec0") for v in d_top10["hac_t"]]
    axes[2].barh(d_top10["lbl"][::-1], d_top10["hac_t"][::-1], color=bar_c[::-1])
    axes[2].axvline(1.96, color="#c53030", ls="--", lw=1.2)
    axes[2].axvline(-1.96, color="#c53030", ls="--", lw=1.2)
    axes[2].axvline(0.0, color="black", lw=0.8)
    axes[2].set_xlabel("Newey-West HAC Paired Difference t-Stat (JPY)")
    axes[2].set_title("HHT vs SMA & Static Exposure Mix (HAC t-Tests)", fontweight="bold")
    axes[2].tick_params(axis="y", labelsize=7.5)
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "nikkei_fig3_statistical_verdict.png", dpi=155, bbox_inches="tight")
    plt.close(fig)

    print("\n=== NIKKEI 5-YEAR JPY SUMMARY (INDEX ONLY & DYNAMIC TOP-10, CASH-AWARE, NET 5 BPS) ===")
    cols_s = ["universe", "strategy", "cagr_pct", "vol_pct", "excess_sharpe", "max_dd_pct", "calmar", "exposure_pct", "t_alpha_hac"]
    print(sum5_df[(sum5_df.view == "JPY") & (sum5_df.top_n.isin([1, 10]))][cols_s].to_string(index=False, float_format=lambda v: f"{v:7.2f}"))

    print("\n=== NIKKEI 5-YEAR USD SUMMARY (INDEX ONLY & DYNAMIC TOP-10, CASH-AWARE, NET 5 BPS) ===")
    print(sum5_df[(sum5_df.view == "USD") & (sum5_df.top_n.isin([1, 10]))][cols_s].to_string(index=False, float_format=lambda v: f"{v:7.2f}"))

    print("\n=== PAIRED HAC RETURN-DIFFERENCE TESTS (JPY & USD, N=1 & N=10) ===")
    print(dif5_df[dif5_df.top_n.isin([1, 10])].to_string(index=False, float_format=lambda v: f"{v:7.3f}"))
    print(f"\nNikkei Study completed in {time.perf_counter() - t0_global:.1f}s.")


if __name__ == "__main__":
    main()
