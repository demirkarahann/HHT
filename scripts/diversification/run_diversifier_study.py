"""
Leak-Free Multi-Regime Screening & Portfolio Optimization of Uncorrelated ETF Diversifiers.

Tests 14 pre-registered liquid US-listed ETFs alongside the frozen S&P 500 + Nikkei 225 HHT core:
  - Type 1 (8 Equity Index ETFs): EWG, FEZ, EWU, INDA, EWY, EWT, EWA, EWZ
  - Type 2 (6 Macro / Uncorrelated ETFs): GLD, TLT, IEF, DBC, DBMF, UUP

Pipeline:
  1. Strictly causal price & rate alignment (2004-11-01 -> present; NaN preserved pre-inception;
     Nikkei TSE scores aligned onto US calendar via align_scores_by_decision_origin).
  2. Causal 300-day HHT Direct Phase extraction (frozen: window=300, n_imfs=6, n_trials=6, noise=0.15).
  3. Stage 1 — Standalone Timing Audit (Non-overlapping PT + Holm-Bonferroni correction across 14 ETFs,
     correlations, and 2008 / 2020 / 2022 crisis drawdowns).
  4. Stage 2 — Cash-Account Portfolio Optimization ($1,000 rules: sum(w_cap) <= 1.0, free cash in SGOV,
     5 bps one-way cost) comparing Core Baselines against Core-Satellite 40/40/20, Equal 33/33/33,
     3-Market Pooled 10-Slot Queue, Idle-Cash Sweeper, and Causal Inverse-Vol Parity.
  5. Stage 3 — Out-of-Sample Walk-Forward Split (Pre-5Y 2006-2021 vs Holdout 5Y 2021-2026 vs Full 20Y + 10 bps).

Usage:
  .\\.venv\\Scripts\\python.exe -u scripts\\diversification\\run_diversifier_study.py
  .\\.venv\\Scripts\\python.exe -u scripts\\diversification\\run_diversifier_study.py --refresh
  .\\.venv\\Scripts\\python.exe -u scripts\\diversification\\run_diversifier_study.py --offline
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
import numpy as np
import pandas as pd

from src.hht_runner import _worker_boundary_direct_scores
from src.market_study import (
    _causal_blended_vol,
    align_scores_by_decision_origin,
    cash_perf_summary,
    extract_yf_ticker_df,
    hac_mean_diff_test,
    non_overlapping_pt_z,
    simulate_cash_etf_portfolio,
)
from src.trend_models import newey_west_alpha_test

COST_BPS = 5.0
WINDOW_SIZE = 300
N_TRIALS = 6

TYPE1_EQUITY_ETFS = ["EWG", "FEZ", "EWU", "INDA", "EWY", "EWT", "EWA", "EWZ"]
TYPE2_MACRO_ETFS = ["GLD", "TLT", "IEF", "DBC", "DBMF", "UUP"]
ALL_CANDIDATES = TYPE1_EQUITY_ETFS + TYPE2_MACRO_ETFS
ETF_META = {
    "EWG": ("Equity: Germany", 1.0),
    "FEZ": ("Equity: Euro Stoxx 50", 1.0),
    "EWU": ("Equity: UK FTSE 100", 1.0),
    "INDA": ("Equity: India", 1.0),
    "EWY": ("Equity: South Korea", 1.0),
    "EWT": ("Equity: Taiwan", 1.0),
    "EWA": ("Equity: Australia", 1.0),
    "EWZ": ("Equity: Brazil", 1.0),
    "GLD": ("Macro: Gold", 2.0),   # UGL 2x ETF exists
    "TLT": ("Macro: 20+Y Treasuries", 2.0),  # UBT 2x ETF exists
    "IEF": ("Macro: 7-10Y Treasuries", 1.0),
    "DBC": ("Macro: Broad Commodities", 1.0),
    "DBMF": ("Macro: Managed Futures CTA", 1.0),
    "UUP": ("Macro: US Dollar Index", 1.0),
}


def _holm_bonferroni(p_vals: list[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise adjusted p-values."""
    m = len(p_vals)
    order = np.argsort(p_vals)
    adj = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p_vals[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return adj.tolist()


def fetch_or_load_diversifier_data(
    data_dir: Path,
    refresh: bool = False,
    offline: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Download or load clean 2004-present US ETFs + ^GSPC + ^N225 (native JPY) + JPY=X + ^IRX."""
    us_csv = data_dir / "diversifier_prices_usd.csv"
    nk_csv = data_dir / "nikkei_full_jpy.csv"
    fx_csv = data_dir / "usdjpy_full.csv"
    tb_csv = data_dir / "us_tbill_full.csv"

    if not refresh and (offline or (us_csv.exists() and nk_csv.exists() and fx_csv.exists() and tb_csv.exists())):
        us_df = pd.read_csv(us_csv, index_col=0, parse_dates=True)
        nk_s = pd.read_csv(nk_csv, index_col=0, parse_dates=True).iloc[:, 0]
        fx_s = pd.read_csv(fx_csv, index_col=0, parse_dates=True).iloc[:, 0]
        irx_s = pd.read_csv(tb_csv, index_col=0, parse_dates=True).iloc[:, 0]
        return us_df, nk_s, fx_s, irx_s

    if offline:
        raise FileNotFoundError(f"Offline mode requested, but {us_csv} does not exist yet.")

    import yfinance as yf

    tickers = ["^GSPC", "^N225", "JPY=X", "^IRX"] + ALL_CANDIDATES
    end_dt = (pd.Timestamp.today() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    print(f"[1/4] Downloading {len(tickers)} series (^GSPC, ^N225, FX, T-Bill + 14 ETFs) since 2004-11-01...")
    raw = yf.download(
        tickers,
        start="2004-11-01",
        end=end_dt,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    def clean_series(tk: str, use_adj: bool = True) -> pd.Series:
        sub = extract_yf_ticker_df(raw, tk)
        if sub is None or sub.empty:
            raise RuntimeError(f"Failed to download {tk} from Yahoo Finance.")
        col = "Adj Close" if (use_adj and "Adj Close" in sub.columns) else "Close"
        s = sub[col].fillna(sub["Close"]) if "Close" in sub.columns else sub[col]
        s.index = pd.to_datetime(s.index).tz_localize(None)
        s = s[s > 0].dropna().sort_index()
        return s[~s.index.duplicated(keep="last")]

    sp_s = clean_series("^GSPC", use_adj=True)
    sp_s = sp_s.loc[sp_s.index >= pd.Timestamp("2004-11-18")]
    us_cal = sp_s.index

    us_cols: dict[str, pd.Series] = {"^GSPC": sp_s}
    for tk in ALL_CANDIDATES:
        s = clean_series(tk, use_adj=True)
        first_dt = s.index.min()
        al = pd.Series(np.nan, index=us_cal, dtype=np.float64)
        s_ff = s.reindex(us_cal.union(s.index)).ffill().reindex(us_cal)
        al.loc[us_cal >= first_dt] = s_ff.loc[us_cal >= first_dt]
        us_cols[tk] = al

    us_df = pd.DataFrame(us_cols, index=us_cal)

    nk_s = clean_series("^N225", use_adj=True)
    nk_s = nk_s.loc[nk_s.index >= pd.Timestamp("2004-11-01")]
    nk_s.name = "^N225"

    fx_raw = clean_series("JPY=X", use_adj=False)
    fx_cal = us_cal.union(nk_s.index).sort_values()
    fx_s = fx_raw.reindex(fx_cal.union(fx_raw.index)).ffill().bfill().reindex(fx_cal)
    fx_s.name = "USDJPY"

    irx_raw = extract_yf_ticker_df(raw, "^IRX")["Close"].dropna().sort_index()
    irx_raw.index = pd.to_datetime(irx_raw.index).tz_localize(None)
    irx_s = irx_raw.reindex(us_cal.union(irx_raw.index)).ffill().reindex(us_cal)
    local_irx = ROOT / "data" / "rates" / "us_tbill_13w.csv"
    if local_irx.exists():
        loc_s = pd.read_csv(local_irx, index_col=0, parse_dates=True).iloc[:, 0]
        loc_s.index = pd.to_datetime(loc_s.index).tz_localize(None)
        irx_s = irx_s.combine_first(loc_s.reindex(us_cal.union(loc_s.index)).ffill().reindex(us_cal))
    irx_s = irx_s.ffill().bfill().clip(lower=0.0)
    irx_s.name = "us_tbill_13w_pct"

    us_df.to_csv(us_csv)
    nk_s.to_csv(nk_csv)
    fx_s.to_csv(fx_csv)
    irx_s.to_csv(tb_csv)

    print(f"  Saved {len(us_df)} US trading days ({us_cal[0].date()} -> {us_cal[-1].date()}); ^N225 {len(nk_s)} TSE days.")
    for tk in ALL_CANDIDATES:
        fv = us_df[tk].first_valid_index()
        print(f"    {tk:5s}: valid from {fv.date()} ({int(us_df[tk].notna().sum())} days)")
    return us_df, nk_s, fx_s, irx_s


def load_or_extract_all_scores(
    us_df: pd.DataFrame,
    nk_s: pd.Series,
    cache_path: Path,
    refresh: bool = False,
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Series]]:
    """
    Extract or load strictly causal 300-day HHT Direct Phase scores for ^GSPC, 14 ETFs (on us_df.index),
    and ^N225 (on native nk_s.index). Preserves NaN prior to (inception + 300) days.
    """
    us_tks = ["^GSPC"] + ALL_CANDIDATES
    if not refresh and cache_path.exists():
        ld = np.load(cache_path)
        if (
            int(ld["n_us"]) == len(us_df)
            and str(ld["last_us_date"]) == str(us_df.index[-1].date())
            and int(ld["n_nk"]) == len(nk_s)
            and str(ld["last_nk_date"]) == str(nk_s.index[-1].date())
            and list(ld["us_cols"]) == us_tks
        ):
            print(f"[2/4] Loaded cached causal HHT scores for 16 series ({len(us_df)} US days, {len(nk_s)} TSE days).")
            us_scores = {
                k: pd.DataFrame(ld[f"us_{k}"], index=us_df.index, columns=us_tks)
                for k in ["hht10", "hht20", "pln10", "pln20"]
            }
            nk_scores = {
                k: pd.Series(ld[f"nk_{k}"], index=nk_s.index)
                for k in ["hht10", "hht20", "pln10", "pln20"]
            }
            return us_scores, nk_scores

    t0 = time.perf_counter()
    from concurrent.futures import ProcessPoolExecutor

    workers = min(8, os.cpu_count() or 4)
    print(f"[2/4] Extracting strictly causal 300-day HHT windows across 16 series (single pool, workers={workers})...")

    us_mats = {k: np.full((len(us_df), len(us_tks)), np.nan, dtype=np.float64) for k in ["hht10", "hht20", "pln10", "pln20"]}

    # Reuse verified GLD cache when dates match exactly
    gld_cache = ROOT / "data" / "gold" / "cache" / "gold_full_direct_scores.npz"
    gld_csv = ROOT / "data" / "gold" / "gold_prices_usd.csv"
    reused_gld = False
    if not refresh and gld_cache.exists() and gld_csv.exists():
        g_df = pd.read_csv(gld_csv, index_col=0, parse_dates=True)
        ld_g = np.load(gld_cache)
        if len(g_df) == len(us_df) and bool((g_df.index == us_df.index).all()) and int(ld_g["hht10"].shape[0]) == len(us_df) - 301:
            g_col = us_tks.index("GLD")
            for k in ["hht10", "hht20", "pln10", "pln20"]:
                us_mats[k][301:, g_col] = ld_g[k][:, 0]
            reused_gld = True
            print("  Reused verified GLD scores from data/gold/cache/gold_full_direct_scores.npz.")

    # Single lightweight ProcessPoolExecutor reused across all US tickers + ^N225
    nk_vecs = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for tk in us_tks:
            if tk == "GLD" and reused_gld:
                continue
            t_tk = time.perf_counter()
            fv = us_df[tk].first_valid_index()
            fpos = int(us_df.index.get_indexer([fv])[0])
            arr = np.log(us_df[tk].iloc[fpos:].values)
            origins = list(range(300, len(arr) - 1))
            tasks = [(arr[orig - WINDOW_SIZE + 1 : orig + 1], N_TRIALS, 5000 + i) for i, orig in enumerate(origins)]
            rows = np.asarray(list(pool.map(_worker_boundary_direct_scores, tasks, chunksize=32)), dtype=np.float64)
            ci = us_tks.index(tk)
            for j, k in enumerate(["hht10", "hht20", "pln10", "pln20"]):
                us_mats[k][fpos + 301 :, ci] = rows[:, j]
            print(f"  {tk:<6s} ({len(origins)} windows, {time.perf_counter() - t_tk:.1f}s)")

        t_nk = time.perf_counter()
        nk_arr = np.log(nk_s.values)
        nk_origins = list(range(300, len(nk_arr) - 1))
        nk_tasks = [(nk_arr[orig - WINDOW_SIZE + 1 : orig + 1], N_TRIALS, 5000 + i) for i, orig in enumerate(nk_origins)]
        nk_raw = np.asarray(list(pool.map(_worker_boundary_direct_scores, nk_tasks, chunksize=32)), dtype=np.float64)
        for j, k in enumerate(["hht10", "hht20", "pln10", "pln20"]):
            arr_out = np.full(len(nk_s), np.nan, dtype=np.float64)
            arr_out[301:] = nk_raw[:, j]
            nk_vecs[k] = arr_out
        print(f"  ^N225  ({len(nk_origins)} windows, {time.perf_counter() - t_nk:.1f}s)")

    np.savez_compressed(
        cache_path,
        us_hht10=us_mats["hht10"],
        us_hht20=us_mats["hht20"],
        us_pln10=us_mats["pln10"],
        us_pln20=us_mats["pln20"],
        nk_hht10=nk_vecs["hht10"],
        nk_hht20=nk_vecs["hht20"],
        nk_pln10=nk_vecs["pln10"],
        nk_pln20=nk_vecs["pln20"],
        us_cols=np.array(us_tks),
        n_us=np.array(len(us_df)),
        last_us_date=np.array(str(us_df.index[-1].date())),
        n_nk=np.array(len(nk_s)),
        last_nk_date=np.array(str(nk_s.index[-1].date())),
    )
    print(f"  Extraction & caching completed in {time.perf_counter() - t0:.1f}s.")

    us_scores = {k: pd.DataFrame(us_mats[k], index=us_df.index, columns=us_tks) for k in ["hht10", "hht20", "pln10", "pln20"]}
    nk_scores = {k: pd.Series(nk_vecs[k], index=nk_s.index) for k in ["hht10", "hht20", "pln10", "pln20"]}
    return us_scores, nk_scores


def _crisis_cum_ret(r_s: pd.Series, start_dt: str, end_dt: str) -> float:
    sub = r_s.loc[start_dt:end_dt].dropna()
    if len(sub) < 10:
        return np.nan
    return float(((1.0 + sub).prod() - 1.0) * 100.0)


def run_stage1_standalone_audit(
    us_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    r_cash: pd.Series,
    us_scores: dict[str, pd.DataFrame],
    core_5050_r: pd.Series,
    dates_5y: pd.DatetimeIndex,
    dates_20y: pd.DatetimeIndex,
) -> pd.DataFrame:
    """Stage 1: Standalone directional timing (with Holm-Bonferroni), net performance, crisis & correlation audit."""
    from scipy import stats

    rows: list[dict] = []
    for wlbl, d_slice in [("5Y", dates_5y), ("Full_Inception", dates_20y)]:
        p_h10_list, p_h20_list, row_idxs = [], [], []
        for tk in ALL_CANDIDATES:
            # Valid evaluation dates where HHT score & price are both present
            valid_mask = us_scores["hht10"][tk].loc[d_slice].notna() & ret_df[tk].loc[d_slice].notna()
            dw = d_slice[valid_mask]
            if len(dw) < 252:
                continue

            # Non-overlapping Pesaran-Timmermann on target slice `dw`
            pos_start = int(us_df.index.get_indexer([dw[0]])[0])
            log_arr = np.log(us_df[tk].values)
            origs = np.arange(pos_start - 1, pos_start - 1 + len(dw))
            f10 = np.array([log_arr[min(len(log_arr) - 1, o + 10)] - log_arr[o] for o in origs])[: len(dw) - 10]
            f20 = np.array([log_arr[min(len(log_arr) - 1, o + 20)] - log_arr[o] for o in origs])[: len(dw) - 20]
            hit10, z10 = non_overlapping_pt_z(f10, us_scores["hht10"][tk].loc[dw].values[: len(dw) - 10], 10)
            hit20, z20 = non_overlapping_pt_z(f20, us_scores["hht20"][tk].loc[dw].values[: len(dw) - 20], 20)
            p10 = float(2.0 * (1.0 - stats.norm.cdf(abs(z10))))
            p20 = float(2.0 * (1.0 - stats.norm.cdf(abs(z20))))

            # Signals & strategies on `dw`
            r_a = ret_df[tk].loc[dw]
            r_c = r_cash.loc[dw]
            r_sp_w = ret_df["^GSPC"].loc[dw]

            s_h10 = (us_scores["hht10"][tk].loc[dw] > 0.0).astype(float).rolling(10, min_periods=1).mean()
            s_h20 = (us_scores["hht20"][tk].loc[dw] > 0.0).astype(float).rolling(20, min_periods=1).mean()

            log_full = np.log(us_df[tk])
            sma200_dev = (log_full - log_full.rolling(200, min_periods=200).mean()).shift(1).loc[dw]
            s_sma = (sma200_dev > 0.0).astype(float).rolling(20, min_periods=1).mean()

            cvol = _causal_blended_vol(ret_df[tk]).shift(1).loc[dw].fillna(0.18)
            w_vm15 = (0.15 / cvol).clip(upper=1.0)  # Strictly <= 1.0x unlevered ETF cap!
            w_bh = pd.Series(1.0, index=dw)
            w_stat = pd.Series(float(s_h10.mean()), index=dw)

            r_bh, _, _ = simulate_cash_etf_portfolio([(w_bh, r_a, 1.0)], r_c)
            r_h10, _, _ = simulate_cash_etf_portfolio([(s_h10, r_a, 1.0)], r_c)
            r_h20, _, _ = simulate_cash_etf_portfolio([(s_h20, r_a, 1.0)], r_c)
            r_sma, _, _ = simulate_cash_etf_portfolio([(s_sma, r_a, 1.0)], r_c)
            r_vm15, _, _ = simulate_cash_etf_portfolio([(w_vm15, r_a, 1.0)], r_c)
            r_stat, _, _ = simulate_cash_etf_portfolio([(w_stat, r_a, 1.0)], r_c)

            st_bh = cash_perf_summary(r_bh, r_c)
            st_h10 = cash_perf_summary(r_h10, r_c)
            st_h20 = cash_perf_summary(r_h20, r_c)
            st_sma = cash_perf_summary(r_sma, r_c)
            st_vm = cash_perf_summary(r_vm15, r_c)

            nw_h10 = newey_west_alpha_test((r_h10 - r_c).values, (r_bh - r_c).values, max_lags=20)
            _, t_stat_diff, p_stat_diff = hac_mean_diff_test(r_h10, r_stat, lags=20)

            corr_sp = float(r_a.corr(r_sp_w))
            corr_core_bh = float(r_a.corr(core_5050_r.reindex(dw)))
            corr_core_h10 = float(r_h10.corr(core_5050_r.reindex(dw)))

            row = {
                "window": wlbl,
                "ticker": tk,
                "category": ETF_META[tk][0],
                "span": f"{dw[0].date()} -> {dw[-1].date()}",
                "n_days": len(dw),
                "h10_hit_pct": hit10,
                "h10_pt_z": z10,
                "h10_pt_p": p10,
                "h20_hit_pct": hit20,
                "h20_pt_z": z20,
                "h20_pt_p": p20,
                "bh_cagr_pct": st_bh["cagr_pct"],
                "bh_sharpe": st_bh["excess_sharpe"],
                "bh_maxdd_pct": st_bh["max_dd_pct"],
                "hht10_exp_pct": float(s_h10.mean() * 100.0),
                "hht10_cagr_pct": st_h10["cagr_pct"],
                "hht10_sharpe": st_h10["excess_sharpe"],
                "hht10_maxdd_pct": st_h10["max_dd_pct"],
                "hht10_alpha_t": nw_h10["t_alpha_hac"],
                "hht10_vs_static_t": t_stat_diff,
                "hht10_vs_static_p": p_stat_diff,
                "hht20_sharpe": st_h20["excess_sharpe"],
                "sma200_cagr_pct": st_sma["cagr_pct"],
                "sma200_sharpe": st_sma["excess_sharpe"],
                "sma200_maxdd_pct": st_sma["max_dd_pct"],
                "vm15_cagr_pct": st_vm["cagr_pct"],
                "vm15_sharpe": st_vm["excess_sharpe"],
                "corr_bh_vs_sp500": corr_sp,
                "corr_bh_vs_2mkt_core": corr_core_bh,
                "corr_hht10_vs_2mkt_core": corr_core_h10,
                "bh_2008_gfc_pct": _crisis_cum_ret(r_a, "2007-10-09", "2009-03-09"),
                "bh_2020_covid_pct": _crisis_cum_ret(r_a, "2020-02-19", "2020-03-23"),
                "bh_2022_bear_pct": _crisis_cum_ret(r_a, "2022-01-03", "2022-10-12"),
            }
            row_idxs.append(len(rows))
            rows.append(row)
            p_h10_list.append(p10)
            p_h20_list.append(p20)

        holm10 = _holm_bonferroni(p_h10_list)
        holm20 = _holm_bonferroni(p_h20_list)
        for ri, hp10, hp20 in zip(row_idxs, holm10, holm20):
            rows[ri]["h10_holm_p"] = hp10
            rows[ri]["h20_holm_p"] = hp20

    return pd.DataFrame(rows)


def _eval_portfolio_row(
    window_label: str,
    portfolio_name: str,
    candidate: str,
    architecture: str,
    legs: list[tuple[pd.Series, pd.Series, float]],
    r_cash: pd.Series,
    r_sp_bh: pd.Series,
    r_base_5050: pd.Series,
    r_base_pool: pd.Series,
    sr_5050: float,
    sr_pool: float,
    cap_5050: float,
    cap_pool: float,
    cost_bps: float = COST_BPS,
) -> tuple[dict, pd.Series]:
    r_p, cap_pct, not_pct = simulate_cash_etf_portfolio(legs, r_cash, cost_bps=cost_bps)
    st = cash_perf_summary(r_p, r_cash)
    nw_sp = newey_west_alpha_test((r_p - r_cash).values, (r_sp_bh - r_cash).values, max_lags=20)
    da_50, t_50, p_50 = hac_mean_diff_test(r_p, r_base_5050, lags=20)
    da_pl, t_pl, p_pl = hac_mean_diff_test(r_p, r_base_pool, lags=20)
    row = {
        "window": window_label,
        "span": f"{r_cash.index[0].date()} -> {r_cash.index[-1].date()}",
        "n_days": len(r_cash),
        "cost_bps": cost_bps,
        "portfolio": portfolio_name,
        "candidate": candidate,
        "architecture": architecture,
        "cap_deployed_pct": cap_pct,
        "notional_exposure_pct": not_pct,
        **st,
        "delta_sharpe_vs_5050": st["excess_sharpe"] - sr_5050,
        "delta_sharpe_vs_pooled": st["excess_sharpe"] - sr_pool,
        "delta_cap_pct_vs_5050": cap_pct - cap_5050,
        "delta_cap_pct_vs_pooled": cap_pct - cap_pool,
        "ann_alpha_vs_sp500_pct": nw_sp["ann_alpha_pct"],
        "beta_vs_sp500": nw_sp["beta"],
        "t_alpha_vs_sp500": nw_sp["t_alpha_hac"],
        "diff_vs_5050_ann_pct": da_50,
        "t_vs_5050": t_50,
        "p_vs_5050": p_50,
        "diff_vs_pooled_ann_pct": da_pl,
        "t_vs_pooled": t_pl,
        "p_vs_pooled": p_pl,
        "gfc_2008_pct": _crisis_cum_ret(r_p, "2007-10-09", "2009-03-09"),
        "covid_2020_pct": _crisis_cum_ret(r_p, "2020-02-19", "2020-03-23"),
        "bear_2022_pct": _crisis_cum_ret(r_p, "2022-01-03", "2022-10-12"),
    }
    return row, r_p


def evaluate_portfolio_suite_on_window(
    window_label: str,
    dates_w: pd.DatetimeIndex,
    us_df: pd.DataFrame,
    ret_df: pd.DataFrame,
    r_cash_full: pd.Series,
    sp_on_full: pd.Series,
    nk_on_full: pd.Series,
    us_scores: dict[str, pd.DataFrame],
    candidates: list[str],
    cost_bps: float = COST_BPS,
) -> tuple[pd.DataFrame, dict[str, pd.Series]]:
    """
    Evaluate Core Baselines + 5 Portfolio Optimization Architectures across `candidates`
    on `dates_w` (strictly respecting candidate inception dates!).
    """
    r_c = r_cash_full.loc[dates_w]
    r_sp = ret_df["^GSPC"].loc[dates_w]
    r_nk = ret_df["^N225_USD"].loc[dates_w]

    sp_on = sp_on_full.loc[dates_w]
    nk_on = nk_on_full.loc[dates_w]
    w_sp_10 = sp_on.rolling(10, min_periods=1).mean()
    w_nk_10 = nk_on.rolling(10, min_periods=1).mean()

    q2_sp = pd.Series(np.where((sp_on > 0) & (nk_on > 0), 0.5, np.where(sp_on > 0, 1.0, 0.0)), index=dates_w).rolling(10, min_periods=1).mean()
    q2_nk = pd.Series(np.where((sp_on > 0) & (nk_on > 0), 0.5, np.where(nk_on > 0, 1.0, 0.0)), index=dates_w).rolling(10, min_periods=1).mean()

    cvol_sp = _causal_blended_vol(ret_df["^GSPC"]).shift(1).loc[dates_w].fillna(0.16)
    cvol_nk = _causal_blended_vol(ret_df["^N225_USD"]).shift(1).loc[dates_w].fillna(0.20)
    iv2_sp_share = (1.0 / cvol_sp) / ((1.0 / cvol_sp) + (1.0 / cvol_nk))
    iv2_nk_share = 1.0 - iv2_sp_share

    # Baselines
    r_base_5050, cap_5050, _ = simulate_cash_etf_portfolio([(0.5 * w_sp_10, r_sp, 2.0), (0.5 * w_nk_10, r_nk, 2.0)], r_c, cost_bps)
    r_base_pool, cap_pool, _ = simulate_cash_etf_portfolio([(q2_sp, r_sp, 2.0), (q2_nk, r_nk, 2.0)], r_c, cost_bps)
    sr_5050 = cash_perf_summary(r_base_5050, r_c)["excess_sharpe"]
    sr_pool = cash_perf_summary(r_base_pool, r_c)["excess_sharpe"]

    rows: list[dict] = []
    curves: dict[str, pd.Series] = {}

    baseline_specs = [
        ("BASE: S&P 500 Only — Fixed 2x (SSO)", "NONE", "Baseline", [(w_sp_10, r_sp, 2.0)]),
        ("BASE: 2-Market 50/50 (S&P + Nikkei, 2x)", "NONE", "Baseline", [(0.5 * w_sp_10, r_sp, 2.0), (0.5 * w_nk_10, r_nk, 2.0)]),
        ("BASE: 2-Market Pooled 10-Slot (S&P + Nikkei, 2x)", "NONE", "Baseline", [(q2_sp, r_sp, 2.0), (q2_nk, r_nk, 2.0)]),
        ("BASE: 2-Market Inverse-Vol Parity (S&P + Nikkei, 2x)", "NONE", "Baseline", [(iv2_sp_share * w_sp_10, r_sp, 2.0), (iv2_nk_share * w_nk_10, r_nk, 2.0)]),
    ]
    for pname, cand, arch, legs in baseline_specs:
        row, rp = _eval_portfolio_row(
            window_label, pname, cand, arch, legs, r_c, r_sp, r_base_5050, r_base_pool, sr_5050, sr_pool, cap_5050, cap_pool, cost_bps
        )
        rows.append(row)
        curves[pname] = rp

    # Evaluate each candidate only if it has full coverage across `dates_w`
    for tk in candidates:
        if us_scores["hht10"][tk].loc[dates_w].isna().any() or ret_df[tk].loc[dates_w].isna().any():
            continue

        r_x = ret_df[tk].loc[dates_w]
        x_hht_on = (us_scores["hht10"][tk].loc[dates_w] > 0.0).astype(float)
        w_x_h10 = x_hht_on.rolling(10, min_periods=1).mean()

        log_full = np.log(us_df[tk])
        sma200_dev = (log_full - log_full.rolling(200, min_periods=200).mean()).shift(1).loc[dates_w]
        x_sma_on = (sma200_dev > 0.0).astype(float)
        w_x_sma20 = x_sma_on.rolling(20, min_periods=1).mean()

        cvol_x = _causal_blended_vol(ret_df[tk]).shift(1).loc[dates_w].fillna(0.15)
        w_x_vm15 = (0.15 / cvol_x).clip(upper=1.0)
        w_x_always = pd.Series(1.0, index=dates_w)

        lev_avail = ETF_META[tk][1]
        is_macro = tk in TYPE2_MACRO_ETFS

        # Build candidate signal rules to test inside architectures
        sig_modes: list[tuple[str, pd.Series, pd.Series | None, float]] = [
            ("HHT[10] 1x", w_x_h10, x_hht_on, 1.0),
        ]
        if lev_avail > 1.0:
            sig_modes.append(("HHT[10] 2x", w_x_h10, x_hht_on, lev_avail))
        if is_macro:
            sig_modes.extend([
                ("SMA200[20] 1x", w_x_sma20, x_sma_on, 1.0),
                ("VolMgr15% 1x", w_x_vm15, None, 1.0),
                ("AlwaysOn 1x", w_x_always, None, 1.0),
            ])
        else:
            sig_modes.append(("SMA200[20] 1x", w_x_sma20, x_sma_on, 1.0))

        for mname, w_x, raw_x_on, lev_x in sig_modes:
            # 1. Core-Satellite 40/40/20
            pname = f"40/40/20 Core-Sat + {tk} ({mname})"
            legs = [(0.40 * w_sp_10, r_sp, 2.0), (0.40 * w_nk_10, r_nk, 2.0), (0.20 * w_x, r_x, lev_x)]
            row, rp = _eval_portfolio_row(
                window_label, pname, tk, f"Core-Sat 40/40/20 ({mname})", legs, r_c, r_sp, r_base_5050, r_base_pool, sr_5050, sr_pool, cap_5050, cap_pool, cost_bps
            )
            rows.append(row)
            curves[pname] = rp

            # 2. Equal 33/33/33
            pname = f"Equal 33/33/33 + {tk} ({mname})"
            legs = [(w_sp_10 / 3.0, r_sp, 2.0), (w_nk_10 / 3.0, r_nk, 2.0), (w_x / 3.0, r_x, lev_x)]
            row, rp = _eval_portfolio_row(
                window_label, pname, tk, f"Equal 33/33/33 ({mname})", legs, r_c, r_sp, r_base_5050, r_base_pool, sr_5050, sr_pool, cap_5050, cap_pool, cost_bps
            )
            rows.append(row)
            curves[pname] = rp

            # 3. 3-Market Pooled 10-Slot Queue (only for binary-timed rules)
            if raw_x_on is not None:
                k3 = sp_on + nk_on + raw_x_on
                q3_sp = pd.Series(np.where(k3 > 0, sp_on / np.maximum(k3, 1.0), 0.0), index=dates_w).rolling(10, min_periods=1).mean()
                q3_nk = pd.Series(np.where(k3 > 0, nk_on / np.maximum(k3, 1.0), 0.0), index=dates_w).rolling(10, min_periods=1).mean()
                q3_x = pd.Series(np.where(k3 > 0, raw_x_on / np.maximum(k3, 1.0), 0.0), index=dates_w).rolling(10, min_periods=1).mean()
                pname = f"3-Mkt Pooled Queue + {tk} ({mname})"
                legs = [(q3_sp, r_sp, 2.0), (q3_nk, r_nk, 2.0), (q3_x, r_x, lev_x)]
                row, rp = _eval_portfolio_row(
                    window_label, pname, tk, f"3-Mkt Pooled ({mname})", legs, r_c, r_sp, r_base_5050, r_base_pool, sr_5050, sr_pool, cap_5050, cap_pool, cost_bps
                )
                rows.append(row)
                curves[pname] = rp

            # 4. Idle-Cash Sweepers (priority to Core 50/50 and Core Pooled; 40% cap & uncapped)
            if lev_x == 1.0:
                idle_5050 = (1.0 - (0.5 * w_sp_10 + 0.5 * w_nk_10)).clip(lower=0.0)
                idle_pool = (1.0 - (q2_sp + q2_nk)).clip(lower=0.0)
                for core_lbl, w_c1, w_c2, idle_s in [
                    ("50/50", 0.5 * w_sp_10, 0.5 * w_nk_10, idle_5050),
                    ("Pooled", q2_sp, q2_nk, idle_pool),
                ]:
                    for cap_lbl, cap_lim in [("Cap40", 0.40), ("Uncap", 1.00)]:
                        w_sw = np.minimum(cap_lim, idle_s) * w_x
                        pname = f"CashSweep[{core_lbl},{cap_lbl}] + {tk} ({mname})"
                        legs = [(w_c1, r_sp, 2.0), (w_c2, r_nk, 2.0), (w_sw, r_x, 1.0)]
                        row, rp = _eval_portfolio_row(
                            window_label, pname, tk, f"CashSweep {core_lbl} {cap_lbl} ({mname})", legs, r_c, r_sp, r_base_5050, r_base_pool, sr_5050, sr_pool, cap_5050, cap_pool, cost_bps
                        )
                        rows.append(row)
                        curves[pname] = rp

            # 5. Causal Inverse-Volatility Parity (each sleeve's inverse-vol share capped at 0.50 so low-vol bonds don't crowd out equities)
            iv_raw = pd.DataFrame({
                "sp": 1.0 / (cvol_sp * 2.0),  # effective volatility of 2x SSO
                "nk": 1.0 / (cvol_nk * 2.0),  # effective volatility of 2x EZJ
                "x": 1.0 / (cvol_x * lev_x),
            })
            iv_share = iv_raw.div(iv_raw.sum(axis=1), axis=0).clip(upper=0.50)
            iv_share = iv_share.div(iv_share.sum(axis=1), axis=0)
            pname = f"InvVol Parity + {tk} ({mname})"
            legs = [
                (iv_share["sp"] * w_sp_10, r_sp, 2.0),
                (iv_share["nk"] * w_nk_10, r_nk, 2.0),
                (iv_share["x"] * w_x, r_x, lev_x),
            ]
            row, rp = _eval_portfolio_row(
                window_label, pname, tk, f"InvVol Parity ({mname})", legs, r_c, r_sp, r_base_5050, r_base_pool, sr_5050, sr_pool, cap_5050, cap_pool, cost_bps
            )
            rows.append(row)
            curves[pname] = rp

    return pd.DataFrame(rows), curves


def _plot_diversifier_figure(
    st1_5y: pd.DataFrame,
    opt_5y: pd.DataFrame,
    wf_df: pd.DataFrame,
    curves_20y: dict[str, pd.Series],
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.8))

    # Top-Left: Standalone 5Y Candidate HHT[10] vs VolMgr/SMA Sharpe & PT z
    s1 = st1_5y.sort_values("h10_pt_z", ascending=True)
    y_pos = np.arange(len(s1))
    cols_pt = ["#2f855a" if p < 0.05 else ("#2b6cb0" if z > 0 else "#c53030") for z, p in zip(s1["h10_pt_z"], s1["h10_holm_p"])]
    axes[0, 0].barh(y_pos, s1["h10_pt_z"], color=cols_pt)
    axes[0, 0].axvline(1.96, color="#2f855a", ls="--", lw=1.2, label="z = +1.96 (unadj p = 0.05)")
    axes[0, 0].axvline(0.0, color="black", lw=0.9)
    axes[0, 0].set_yticks(y_pos)
    axes[0, 0].set_yticklabels(s1["ticker"], fontsize=8.5)
    axes[0, 0].set_xlabel("Non-Overlapping Pesaran-Timmermann z (H=10, 5Y)")
    axes[0, 0].set_title("Stage 1: Standalone HHT [H=10] Timing Skill Across 14 ETFs", fontweight="bold")
    axes[0, 0].legend(loc="lower right", fontsize=8.0)
    axes[0, 0].grid(alpha=0.25)

    # Top-Right: 5Y Portfolio Frontier (Capital Deployed % vs Excess Sharpe)
    b_df = opt_5y[opt_5y["architecture"] == "Baseline"]
    other_df = opt_5y[opt_5y["architecture"] != "Baseline"]
    axes[0, 1].scatter(other_df["cap_deployed_pct"], other_df["excess_sharpe"], s=26, alpha=0.55, color="#718096", label="Candidate Portfolios (5Y)")
    top_other = other_df.sort_values("excess_sharpe", ascending=False).head(6)
    axes[0, 1].scatter(top_other["cap_deployed_pct"], top_other["excess_sharpe"], s=65, color="#2f855a", zorder=4, label="Top 5Y Sharpe Combos")
    axes[0, 1].scatter(b_df["cap_deployed_pct"], b_df["excess_sharpe"], s=95, marker="D", color="#c53030", zorder=5, label="2-Mkt Core Baselines")
    for _, r in b_df.iterrows():
        lbl = r["portfolio"].replace("BASE: ", "").replace(" (S&P + Nikkei, 2x)", "")
        axes[0, 1].annotate(lbl, (r["cap_deployed_pct"], r["excess_sharpe"]), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    axes[0, 1].set_xlabel("Average Capital Deployed (% of $1,000 outside SGOV)")
    axes[0, 1].set_ylabel("5-Year Excess Sharpe Ratio")
    axes[0, 1].set_title("Stage 2: Capital Utilization vs. Excess Sharpe (5Y, Net 5 bps)", fontweight="bold")
    axes[0, 1].legend(loc="lower right", fontsize=8.0)
    axes[0, 1].grid(alpha=0.25)

    # Bottom-Left: Full 20-Year Cumulative Wealth of Baselines + Top 20Y Validated Portfolios
    full20 = wf_df[(wf_df["window"] == "Full_20Y") & (wf_df["cost_bps"] == COST_BPS)]
    top20 = full20[full20["architecture"] != "Baseline"].sort_values("excess_sharpe", ascending=False).head(3)["portfolio"].tolist()
    plot_list = [
        "BASE: S&P 500 Only — Fixed 2x (SSO)",
        "BASE: 2-Market 50/50 (S&P + Nikkei, 2x)",
        "BASE: 2-Market Pooled 10-Slot (S&P + Nikkei, 2x)",
    ] + top20
    palette = ["#000000", "#2b6cb0", "#805ad5", "#2f855a", "#dd6b20", "#d69e2e"]
    for i, pname in enumerate(plot_list):
        if pname in curves_20y:
            eq = (1.0 + curves_20y[pname]).cumprod()
            ls = "--" if pname.startswith("BASE:") else "-"
            lw = 1.6 if pname.startswith("BASE:") else 2.1
            short = pname.replace("BASE: ", "").replace(" (S&P + Nikkei, 2x)", "")
            axes[1, 0].plot(eq.index, eq.values, color=palette[i % len(palette)], ls=ls, lw=lw, label=f"{short} ({eq.iloc[-1]:.1f}x)")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_title("Stage 3: 20-Year Walk-Forward Wealth (2006-2026, Log Scale)", fontweight="bold")
    axes[1, 0].set_ylabel("Cumulative Wealth (1.0 = Start)")
    axes[1, 0].legend(loc="upper left", fontsize=7.3)
    axes[1, 0].grid(alpha=0.25)

    # Bottom-Right: Walk-Forward Sharpe Consistency (Pre-5Y 2006-2021 vs Holdout 5Y 2021-2026)
    pre = wf_df[(wf_df["window"] == "Pre_5Y") & (wf_df["cost_bps"] == COST_BPS)][["portfolio", "excess_sharpe"]].rename(columns={"excess_sharpe": "sr_pre"})
    h5 = wf_df[(wf_df["window"] == "Holdout_5Y") & (wf_df["cost_bps"] == COST_BPS)][["portfolio", "excess_sharpe", "architecture"]].rename(columns={"excess_sharpe": "sr_5y"})
    m = pd.merge(pre, h5, on="portfolio")
    m_base = m[m["architecture"] == "Baseline"]
    m_cand = m[m["architecture"] != "Baseline"]
    axes[1, 1].scatter(m_cand["sr_pre"], m_cand["sr_5y"], s=28, alpha=0.55, color="#2b6cb0", label="Candidate Combos")
    axes[1, 1].scatter(m_base["sr_pre"], m_base["sr_5y"], s=95, marker="D", color="#c53030", zorder=5, label="Baselines")
    sr5050_pre = float(m_base[m_base["portfolio"].str.contains("50/50")]["sr_pre"].iloc[0])
    sr5050_5y = float(m_base[m_base["portfolio"].str.contains("50/50")]["sr_5y"].iloc[0])
    axes[1, 1].axvline(sr5050_pre, color="#c53030", ls=":", lw=1.1, label="50/50 Core Sharpe Threshold")
    axes[1, 1].axhline(sr5050_5y, color="#c53030", ls=":", lw=1.1)
    axes[1, 1].set_xlabel("Pre-5Y Discovery Excess Sharpe (2006-2021)")
    axes[1, 1].set_ylabel("Holdout 5Y Excess Sharpe (2021-2026)")
    axes[1, 1].set_title("Walk-Forward Consistency (Top-Right Quadrant Beats 50/50 in Both!)", fontweight="bold")
    axes[1, 1].legend(loc="lower right", fontsize=8.0)
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Screen & optimize 14 uncorrelated/equity ETFs with S&P 500 + Nikkei 225 HHT.")
    parser.add_argument("--refresh", action="store_true", help="Force re-download from Yahoo Finance & recompute HHT scores.")
    parser.add_argument("--offline", action="store_true", help="Use cached data/diversification CSVs only.")
    args = parser.parse_args()

    data_dir = ROOT / "data" / "diversification"
    cache_dir = data_dir / "cache"
    tab_dir = ROOT / "results" / "diversification" / "tables"
    fig_dir = ROOT / "results" / "diversification" / "figures"
    for d in [data_dir, cache_dir, tab_dir, fig_dir]:
        d.mkdir(parents=True, exist_ok=True)

    us_df, nk_s, fx_s, irx_pct = fetch_or_load_diversifier_data(data_dir, refresh=args.refresh, offline=args.offline)
    us_scores, nk_scores = load_or_extract_all_scores(us_df, nk_s, cache_dir / "diversifier_full_direct_scores.npz", refresh=args.refresh)

    # Full-calendar daily returns BEFORE any window slicing (prevents Day-0 loss)
    ret_df = us_df.pct_change()
    nk_usd_native = nk_s / fx_s.reindex(nk_s.index).ffill().bfill()
    nk_usd_full = nk_usd_native.reindex(us_df.index.union(nk_usd_native.index)).ffill().reindex(us_df.index)
    ret_df["^N225_USD"] = nk_usd_full.pct_change()
    r_cash_full = (1.0 + irx_pct.shift(1).bfill() / 100.0) ** (1.0 / 252.0) - 1.0

    # Strictly causal Nikkei active signal on US calendar via decision-origin alignment
    nk_valid_idx = nk_scores["hht10"].dropna().index
    nk_full_pos = int(nk_s.index.get_indexer([nk_valid_idx[0]])[0])
    nk_aligned_score = align_scores_by_decision_origin(
        nk_scores["hht10"].iloc[nk_full_pos:].values,
        nk_s.index,
        us_df.index[301:],
        us_df.index,
    )

    sp_on_full = (us_scores["hht10"]["^GSPC"] > 0.0).astype(float)
    nk_on_full = pd.Series(0.0, index=us_df.index)
    nk_on_full.loc[us_df.index[301:]] = (nk_aligned_score > 0.0).astype(float)

    # Frozen 5Y benchmark dates (2021-12-09 -> 2026-12-02) + exact frozen S&P/Nikkei caches when present
    sp_csv = ROOT / "data" / "sp500" / "sp500_adj_close_usd.csv"
    sp_npz = ROOT / "data" / "sp500" / "cache" / "sp500_5y_direct_scores.npz"
    nk_csv_froz = ROOT / "data" / "nikkei225" / "nikkei_adj_close_jpy.csv"
    nk_npz_froz = ROOT / "data" / "nikkei225" / "cache" / "nikkei_5y_jpy_direct_scores.npz"

    if sp_csv.exists() and sp_npz.exists() and nk_csv_froz.exists() and nk_npz_froz.exists():
        sp_froz_idx = pd.read_csv(sp_csv, index_col=0, parse_dates=True).index
        ld_sp = np.load(sp_npz)
        t_5y = int(ld_sp["hht10"].shape[0])
        dates_5y = sp_froz_idx[-t_5y:]
        if dates_5y.isin(us_df.index).all():
            sp_on_5y = pd.Series((ld_sp["hht10"][:, list(ld_sp["cols"]).index("^GSPC")] > 0.0).astype(float), index=dates_5y)
            nk_froz_idx = pd.read_csv(nk_csv_froz, index_col=0, parse_dates=True).index
            ld_nk = np.load(nk_npz_froz)
            nk_froz_sc = align_scores_by_decision_origin(
                ld_nk["hht10"][:, list(ld_nk["cols"]).index("^N225")],
                nk_froz_idx,
                dates_5y,
                us_df.index,
            )
            nk_on_5y = (nk_froz_sc > 0.0).astype(float)
        else:
            dates_5y = us_df.index[-1250:]
            sp_on_5y = sp_on_full.loc[dates_5y]
            nk_on_5y = nk_on_full.loc[dates_5y]
    else:
        dates_5y = us_df.index[-1250:]
        sp_on_5y = sp_on_full.loc[dates_5y]
        nk_on_5y = nk_on_full.loc[dates_5y]

    # Build 20-year 2-Market 50/50 Core return series for Stage 1 correlation audit
    dates_20y = us_df.index[301:]
    core_5050_r, _, _ = simulate_cash_etf_portfolio(
        [
            (0.5 * sp_on_full.loc[dates_20y].rolling(10, min_periods=1).mean(), ret_df["^GSPC"].loc[dates_20y], 2.0),
            (0.5 * nk_on_full.loc[dates_20y].rolling(10, min_periods=1).mean(), ret_df["^N225_USD"].loc[dates_20y], 2.0),
        ],
        r_cash_full.loc[dates_20y],
    )

    print("[3/4] Running Stage 1 Standalone Timing, Crisis & Correlation Audit across 14 ETFs...")
    st1_df = run_stage1_standalone_audit(us_df, ret_df, r_cash_full, us_scores, core_5050_r, dates_5y, dates_20y)
    st1_df.to_csv(tab_dir / "candidate_standalone_audit.csv", index=False)

    print("[4/4] Running Stage 2 (5Y Optimization) & Stage 3 (Pre-5Y vs Holdout-5Y vs 20Y Walk-Forward + 10 bps Stress)...")
    # Overwrite 5Y slice of sp_on / nk_on with frozen 5Y signals for exact baseline reproduction
    sp_on_eval = sp_on_full.copy()
    nk_on_eval = nk_on_full.copy()
    sp_on_eval.loc[dates_5y] = sp_on_5y
    nk_on_eval.loc[dates_5y] = nk_on_5y

    opt_5y_df, _ = evaluate_portfolio_suite_on_window(
        "5Y", dates_5y, us_df, ret_df, r_cash_full, sp_on_eval, nk_on_eval, us_scores, ALL_CANDIDATES, cost_bps=COST_BPS
    )
    opt_5y_df.to_csv(tab_dir / "portfolio_optimization_5y.csv", index=False)

    # Stage 3: Walk-Forward (Pre-5Y 2006-2021 vs Holdout 5Y 2021-2026 vs Full 20Y + 10 bps)
    # Full-20Y candidates have data from 2006-02; staggered ETFs (DBC 2006, UUP 2007, INDA 2012, DBMF 2019) evaluated on their own pre-5Y span too!
    pre_end_pos = int(us_df.index.get_indexer([dates_5y[0]])[0])
    dates_pre20y = us_df.index[301:pre_end_pos]
    full20_cands = [tk for tk in ALL_CANDIDATES if not us_scores["hht10"][tk].loc[dates_pre20y].isna().any()]
    staggered_cands = [tk for tk in ALL_CANDIDATES if tk not in full20_cands]

    wf_parts: list[pd.DataFrame] = []
    pre20_df, _ = evaluate_portfolio_suite_on_window(
        "Pre_5Y", dates_pre20y, us_df, ret_df, r_cash_full, sp_on_full, nk_on_full, us_scores, full20_cands, cost_bps=COST_BPS
    )
    full20_df, curves_20y = evaluate_portfolio_suite_on_window(
        "Full_20Y", dates_20y, us_df, ret_df, r_cash_full, sp_on_full, nk_on_full, us_scores, full20_cands, cost_bps=COST_BPS
    )
    full20_10bps_df, _ = evaluate_portfolio_suite_on_window(
        "Full_20Y", dates_20y, us_df, ret_df, r_cash_full, sp_on_full, nk_on_full, us_scores, full20_cands, cost_bps=10.0
    )
    h5_tagged = opt_5y_df.copy()
    h5_tagged["window"] = "Holdout_5Y"
    wf_parts.extend([pre20_df, h5_tagged, full20_df, full20_10bps_df])

    # Staggered ETFs evaluated on their own longest pre-5Y and full-inception spans
    for tk in staggered_cands:
        valid_dates = us_df.index[us_scores["hht10"][tk].notna() & ret_df[tk].notna()]
        d_pre_tk = valid_dates[valid_dates < dates_5y[0]]
        if len(d_pre_tk) >= 120:
            p_tk, _ = evaluate_portfolio_suite_on_window(
                f"Pre_5Y_{tk}", d_pre_tk, us_df, ret_df, r_cash_full, sp_on_full, nk_on_full, us_scores, [tk], cost_bps=COST_BPS
            )
            wf_parts.append(p_tk)
        if len(valid_dates) >= 252:
            f_tk, _ = evaluate_portfolio_suite_on_window(
                f"Full_Inc_{tk}", valid_dates, us_df, ret_df, r_cash_full, sp_on_full, nk_on_full, us_scores, [tk], cost_bps=COST_BPS
            )
            wf_parts.append(f_tk)

    wf_df = pd.concat(wf_parts, ignore_index=True)
    wf_df.to_csv(tab_dir / "portfolio_walkforward_20y_validation.csv", index=False)

    st1_5y = st1_df[st1_df["window"] == "5Y"]
    _plot_diversifier_figure(st1_5y, opt_5y_df, wf_df, curves_20y, fig_dir / "diversifier_portfolio_study.png")

    # Console Summary Reports
    print("\n" + "=" * 108)
    print("  STAGE 1: STANDALONE CANDIDATE AUDIT (5Y: 2021-12-09 -> 2026-12-02)")
    print("=" * 108)
    c1 = ["ticker", "category", "h10_pt_z", "h10_holm_p", "h20_pt_z", "h20_holm_p", "bh_sharpe", "hht10_sharpe", "sma200_sharpe", "vm15_sharpe", "corr_bh_vs_sp500", "corr_hht10_vs_2mkt_core"]
    print(st1_5y[c1].sort_values("h10_pt_z", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    print("\n" + "=" * 108)
    print("  STAGE 1B: FULL-INCEPTION (~20Y) TIMING & CRISIS DRAWDOWNS")
    print("=" * 108)
    st1_20 = st1_df[st1_df["window"] == "Full_Inception"]
    c1b = ["ticker", "span", "h10_pt_z", "h10_holm_p", "bh_cagr_pct", "bh_sharpe", "hht10_sharpe", "sma200_sharpe", "vm15_sharpe", "bh_2008_gfc_pct", "bh_2020_covid_pct", "bh_2022_bear_pct"]
    print(st1_20[c1b].sort_values("h10_pt_z", ascending=False).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n" + "=" * 108)
    print("  STAGE 2: 5-YEAR PORTFOLIO OPTIMIZATION LEADERBOARD (TOP 20 BY SHARPE + BASELINES)")
    print("=" * 108)
    base_5y = opt_5y_df[opt_5y_df["architecture"] == "Baseline"]
    top_5y = opt_5y_df[opt_5y_df["architecture"] != "Baseline"].sort_values("excess_sharpe", ascending=False).head(20)
    c2 = ["portfolio", "cap_deployed_pct", "notional_exposure_pct", "cagr_pct", "vol_pct", "excess_sharpe", "max_dd_pct", "delta_sharpe_vs_5050", "t_vs_5050", "p_vs_5050"]
    print(pd.concat([base_5y, top_5y])[c2].to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n" + "=" * 108)
    print("  STAGE 3: WALK-FORWARD VALIDATED WINNERS (BEAT 50/50 SHARPE IN BOTH PRE-5Y [2006-21] & HOLDOUT-5Y [2021-26])")
    print("=" * 108)
    pre_s = pre20_df.set_index("portfolio")
    h5_s = opt_5y_df.set_index("portfolio")
    f20_s = full20_df.set_index("portfolio")
    f20_10 = full20_10bps_df.set_index("portfolio")
    sr50_pre = float(pre_s.loc["BASE: 2-Market 50/50 (S&P + Nikkei, 2x)", "excess_sharpe"])
    sr50_5y = float(h5_s.loc["BASE: 2-Market 50/50 (S&P + Nikkei, 2x)", "excess_sharpe"])
    common_p = [p for p in pre_s.index if p in h5_s.index]
    wf_rows = []
    for p in common_p:
        sr_p_pre = float(pre_s.loc[p, "excess_sharpe"])
        sr_p_5y = float(h5_s.loc[p, "excess_sharpe"])
        if p.startswith("BASE:") or (sr_p_pre > sr50_pre and sr_p_5y > sr50_5y):
            wf_rows.append({
                "portfolio": p,
                "cap_20y_pct": float(f20_s.loc[p, "cap_deployed_pct"]),
                "not_20y_pct": float(f20_s.loc[p, "notional_exposure_pct"]),
                "cagr_20y_pct": float(f20_s.loc[p, "cagr_pct"]),
                "sr_pre_15y": sr_p_pre,
                "sr_hold_5y": sr_p_5y,
                "sr_full_20y": float(f20_s.loc[p, "excess_sharpe"]),
                "sr_20y_10bps": float(f20_10.loc[p, "excess_sharpe"]),
                "mdd_20y_pct": float(f20_s.loc[p, "max_dd_pct"]),
                "t_vs_5050_20y": float(f20_s.loc[p, "t_vs_5050"]),
            })
    wf_win_df = pd.DataFrame(wf_rows).sort_values("sr_full_20y", ascending=False)
    print(wf_win_df.head(25).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print("\n--- STAGGERED ETFs (DBC 2006+, UUP 2007+, INDA 2012+, DBMF 2019+) WALK-FORWARD CHECK ---")
    for tk in staggered_cands:
        sub_pre = wf_df[wf_df["window"] == f"Pre_5Y_{tk}"]
        sub_f = wf_df[wf_df["window"] == f"Full_Inc_{tk}"]
        if sub_pre.empty or sub_f.empty:
            continue
        b_pre = float(sub_pre.loc[sub_pre["portfolio"] == "BASE: 2-Market 50/50 (S&P + Nikkei, 2x)", "excess_sharpe"].iloc[0])
        b_5y = sr50_5y
        ps = sub_pre.set_index("portfolio")
        fs = sub_f.set_index("portfolio")
        wins = []
        for p in ps.index:
            if p.startswith("BASE:"):
                continue
            if p in h5_s.index and float(ps.loc[p, "excess_sharpe"]) > b_pre and float(h5_s.loc[p, "excess_sharpe"]) > b_5y:
                wins.append({
                    "portfolio": p,
                    "span": str(fs.loc[p, "span"]),
                    "cap_pct": float(fs.loc[p, "cap_deployed_pct"]),
                    "sr_pre": float(ps.loc[p, "excess_sharpe"]),
                    "sr_5y": float(h5_s.loc[p, "excess_sharpe"]),
                    "sr_full": float(fs.loc[p, "excess_sharpe"]),
                    "cagr_full": float(fs.loc[p, "cagr_pct"]),
                    "mdd_full": float(fs.loc[p, "max_dd_pct"]),
                })
        print(f"  {tk} (Pre-5Y 50/50 Sharpe = {b_pre:.2f}, Holdout 5Y = {b_5y:.2f}): {len(wins)} combos beat 50/50 in both")
        if wins:
            print(pd.DataFrame(wins).sort_values("sr_full", ascending=False).head(5).to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    print(f"\nSaved tables -> {tab_dir}")
    print(f"Saved figure -> {fig_dir / 'diversifier_portfolio_study.png'}")


if __name__ == "__main__":
    main()
