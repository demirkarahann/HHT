"""
Leak-Free Multi-Day HHT Direct Phase Evaluation on Gold (GLD, COMEX GC=F, Real UGL 2x ETF).

Applies the EXACT frozen zero-parameter HHT Direct Phase protocol (window=300, n_imfs=6,
n_trials=6, noise_ratio=0.15, H=10 & H=20) — zero parameter tuning on Gold — across:
  1. Apples-to-apples 5-Year OOS Window (last 1,250 trading days, matching S&P 500 / Nikkei 225 / DAX 40)
  2. Full ~20-Year Multi-Regime Stress Test (2006 -> present: 2008 GFC, 2011-2015 bear market,
     2016-2019 range, 2020 COVID, and 2022-2026 rally), plus Real UGL (2x Gold ETF) validation
  3. Non-Overlapping Pesaran-Timmermann directional timing audit & Newey-West HAC alpha tests
  4. 5-Year 3-Asset Portfolio Diversification Test (S&P 500 + Nikkei 225 + Gold)

Usage:
  .\\.venv\\Scripts\\python.exe scripts\\gold\\run_gold_study.py
  .\\.venv\\Scripts\\python.exe scripts\\gold\\run_gold_study.py --refresh
  .\\.venv\\Scripts\\python.exe scripts\\gold\\run_gold_study.py --offline
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
import numpy as np
import pandas as pd

from src.hht_runner import extract_multi_ticker_direct_scores
from src.market_study import (
    _causal_blended_vol,
    align_scores_by_decision_origin,
    cash_perf_summary,
    extract_yf_ticker_df,
    hac_mean_diff_test,
    non_overlapping_pt_z,
)
from src.trend_models import newey_west_alpha_test

COST_BPS = 5.0
WINDOW_SIZE = 300
N_TRIALS = 6
FULL_START_IDX = 301  # ~Early 2006 after 300-day causal GLD warm-up


def fetch_or_load_gold_data(
    data_dir: Path,
    refresh: bool = False,
    offline: bool = False,
) -> tuple[pd.DataFrame, pd.Series]:
    """Download or load clean daily Gold (GLD, GC=F, UGL) & US 13w T-bill yields."""
    prices_csv = data_dir / "gold_prices_usd.csv"
    tbill_csv = data_dir / "us_tbill_full.csv"

    if not refresh and (offline or (prices_csv.exists() and tbill_csv.exists())):
        df = pd.read_csv(prices_csv, index_col=0, parse_dates=True)
        irx = pd.read_csv(tbill_csv, index_col=0, parse_dates=True).iloc[:, 0]
        return df, irx

    if offline:
        raise FileNotFoundError(f"Offline mode requested, but {prices_csv} does not exist yet.")

    import yfinance as yf

    end_dt = (pd.Timestamp.today() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    print("[1/4] Downloading Gold (GLD, GC=F, UGL) & US 13w T-Bill (^IRX) history since 2004...")
    raw = yf.download(
        ["GLD", "GC=F", "UGL", "^IRX"],
        start="2004-11-01",
        end=end_dt,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    gld_df = extract_yf_ticker_df(raw, "GLD")
    if gld_df is None or gld_df.empty:
        raise RuntimeError("Failed to download GLD from Yahoo Finance.")
    gld_raw = gld_df["Adj Close"].fillna(gld_df["Close"]) if "Adj Close" in gld_df.columns else gld_df["Close"]
    gld_raw.index = pd.to_datetime(gld_raw.index).tz_localize(None)
    gld_s = gld_raw[gld_raw > 0].dropna().sort_index()
    gld_s = gld_s[~gld_s.index.duplicated(keep="last")]
    gld_s = gld_s.loc[gld_s.index >= pd.Timestamp("2004-11-18")]
    cal = gld_s.index

    # COMEX Front-Month Futures aligned causally onto GLD calendar (no bfill or 10x GLD scale mixing)
    gcf_df = extract_yf_ticker_df(raw, "GC=F")
    gcf_raw = (
        gcf_df["Adj Close"].fillna(gcf_df["Close"])
        if (gcf_df is not None and "Adj Close" in gcf_df.columns)
        else (gcf_df["Close"] if gcf_df is not None else pd.Series(dtype=float))
    )
    gcf_raw.index = pd.to_datetime(gcf_raw.index).tz_localize(None)
    gcf_raw = gcf_raw[gcf_raw > 0].dropna().sort_index()
    gcf_s = gcf_raw.reindex(cal.union(gcf_raw.index)).ffill().reindex(cal)
    if gcf_s.isna().any():
        first_valid = gcf_s.first_valid_index()
        if first_valid is None:
            raise RuntimeError("Failed to download valid GC=F prices.")
        cal = cal[cal >= first_valid]
        gld_s = gld_s.loc[cal]
        gcf_s = gcf_s.loc[cal]

    # ProShares Ultra Gold 2x ETF (launched Dec 2008): preserve NaN prior to launch
    ugl_df = extract_yf_ticker_df(raw, "UGL")
    ugl_s = pd.Series(np.nan, index=cal, dtype=float)
    if ugl_df is not None and not ugl_df.empty:
        ugl_raw = ugl_df["Adj Close"].fillna(ugl_df["Close"]) if "Adj Close" in ugl_df.columns else ugl_df["Close"]
        ugl_raw.index = pd.to_datetime(ugl_raw.index).tz_localize(None)
        ugl_raw = ugl_raw[ugl_raw > 0].dropna().sort_index()
        if len(ugl_raw) > 0:
            first_ugl = ugl_raw.index.min()
            ugl_al = ugl_raw.reindex(cal.union(ugl_raw.index)).ffill().reindex(cal)
            ugl_s.loc[cal >= first_ugl] = ugl_al.loc[cal >= first_ugl]

    # US 13w T-Bill yield (%)
    irx_df = extract_yf_ticker_df(raw, "^IRX")
    irx_s = pd.Series(np.nan, index=cal, dtype=float)
    if irx_df is not None and not irx_df.empty:
        irx_raw = irx_df["Close"].dropna().sort_index()
        irx_raw.index = pd.to_datetime(irx_raw.index).tz_localize(None)
        irx_s = irx_raw.reindex(cal.union(irx_raw.index)).ffill().reindex(cal)
    local_irx = ROOT / "data" / "rates" / "us_tbill_13w.csv"
    if local_irx.exists():
        loc_s = pd.read_csv(local_irx, index_col=0, parse_dates=True).iloc[:, 0]
        loc_s.index = pd.to_datetime(loc_s.index).tz_localize(None)
        irx_s = irx_s.combine_first(loc_s.reindex(cal.union(loc_s.index)).ffill().reindex(cal))
    irx_s = irx_s.ffill().bfill().clip(lower=0.0)
    irx_s.name = "us_tbill_13w_pct"

    out_df = pd.DataFrame({"GLD": gld_s, "GC=F": gcf_s, "UGL": ugl_s}, index=cal)
    out_df.to_csv(prices_csv)
    irx_s.to_csv(tbill_csv)
    print(f"  Saved {len(out_df)} trading days ({cal[0].date()} -> {cal[-1].date()}): GLD {gld_s.iloc[0]:.2f} -> {gld_s.iloc[-1]:.2f}")
    return out_df, irx_s


def load_or_extract_gold_scores(
    df: pd.DataFrame,
    cache_path: Path,
    refresh: bool = False,
) -> dict[str, pd.DataFrame]:
    """Compute or load cached strictly causal 300-day HHT Direct Phase scores on Gold."""
    dates_eval = df.index[FULL_START_IDX:]
    if not refresh and cache_path.exists():
        ld = np.load(cache_path)
        if int(ld["n_total"]) == len(df) and str(ld["last_date"]) == str(df.index[-1].date()) and ld["hht10"].shape[0] == len(dates_eval):
            cols = list(ld["cols"])
            print(f"[2/4] Loaded cached causal Gold HHT Direct Phase scores ({len(dates_eval)} days).")
            return {
                k: pd.DataFrame(ld[k], index=dates_eval, columns=cols)
                for k in ["hht10", "hht20", "pln10", "pln20"]
            }

    print(f"[2/4] Extracting {len(dates_eval)} strictly causal HHT windows on GLD & GC=F (window=300, ~20Y)...")
    t0 = time.perf_counter()
    series_map = {
        "GLD": np.log(df["GLD"].values),
        "GC=F": np.log(df["GC=F"].values),
    }
    raw_s = extract_multi_ticker_direct_scores(
        series_map,
        test_start_idx=FULL_START_IDX,
        window_size=WINDOW_SIZE,
        n_trials=N_TRIALS,
        max_workers=6,
    )
    cols = ["GLD", "GC=F"]
    res = {
        "hht10": pd.DataFrame({tk: raw_s[tk][:, 0] for tk in cols}, index=dates_eval),
        "hht20": pd.DataFrame({tk: raw_s[tk][:, 1] for tk in cols}, index=dates_eval),
        "pln10": pd.DataFrame({tk: raw_s[tk][:, 2] for tk in cols}, index=dates_eval),
        "pln20": pd.DataFrame({tk: raw_s[tk][:, 3] for tk in cols}, index=dates_eval),
    }
    np.savez_compressed(
        cache_path,
        hht10=res["hht10"].values,
        hht20=res["hht20"].values,
        pln10=res["pln10"].values,
        pln20=res["pln20"].values,
        cols=np.array(cols),
        n_total=np.array(len(df)),
        last_date=np.array(str(df.index[-1].date())),
    )
    print(f"  Extraction & caching finished in {time.perf_counter() - t0:.1f}s.")
    return res


def _run_cash_strategy(
    w_asset: pd.Series,
    r_asset: pd.Series,
    r_cash: pd.Series,
    cost_bps: float = COST_BPS,
    is_futures_notional: bool = False,
) -> pd.Series:
    """
    Strictly causal cash-aware portfolio return:
      - Spot / 1x ETF (`is_futures_notional=False`): invests `w` in asset + `(1-w)` in T-bills.
      - Futures / 2x Overlay (`is_futures_notional=True`): collateral in T-bills + `w` notional excess return.
    """
    turn = (w_asset - w_asset.shift(1).fillna(0.0)).abs()
    if is_futures_notional:
        return r_cash + w_asset * (r_asset - r_cash) - turn * (cost_bps / 1e4)
    return w_asset * r_asset + (1.0 - w_asset) * r_cash - turn * (cost_bps / 1e4)


def _evaluate_gold_window(
    label: str,
    dates_w: pd.DatetimeIndex,
    r_gld_full: pd.Series,
    r_ugl_full: pd.Series,
    cash_full: pd.Series,
    raw_active: dict[str, pd.Series],
    idx_causal_vol_full: pd.Series,
) -> tuple[list[dict], list[dict], dict[str, pd.Series]]:
    """Compute complete performance, CAPM alpha, and paired HAC diff tests on a window slice."""
    r_gld = r_gld_full.loc[dates_w]
    r_ugl = r_ugl_full.loc[dates_w]
    r_cash = cash_full.loc[dates_w]
    cvol = idx_causal_vol_full.loc[dates_w]

    w_bh = pd.Series(1.0, index=dates_w)
    w_h10 = raw_active["hht10"].loc[dates_w].rolling(10, min_periods=1).mean()
    w_h20 = raw_active["hht20"].loc[dates_w].rolling(20, min_periods=1).mean()
    w_p10 = raw_active["pln10"].loc[dates_w].rolling(10, min_periods=1).mean()
    w_p20 = raw_active["pln20"].loc[dates_w].rolling(20, min_periods=1).mean()
    w_s200 = raw_active["sma200"].loc[dates_w].rolling(20, min_periods=1).mean()
    w_s50 = raw_active["sma50"].loc[dates_w].rolling(20, min_periods=1).mean()
    duty = w_h10.expanding(min_periods=20).mean().clip(lower=0.30, upper=1.0).fillna(0.45)

    w_stat10 = pd.Series(float(w_h10.mean()), index=dates_w)
    w_f2x = 2.0 * w_h10
    w_vm20 = (0.20 / cvol).clip(upper=2.5)
    w_vt20 = (w_h10 * (0.20 / (cvol * np.sqrt(duty)))).clip(upper=2.5)

    specs = [
        ("GLD Buy & Hold (1.0x)", w_bh, r_gld, False),
        ("GLD HHT Direct [H=10] (1x + T-Bills)", w_h10, r_gld, False),
        ("GLD HHT Direct [H=20] (1x + T-Bills)", w_h20, r_gld, False),
        ("GLD Plain Momentum [H=10]", w_p10, r_gld, False),
        ("GLD Plain Momentum [H=20]", w_p20, r_gld, False),
        ("GLD SMA-200 [H=20]", w_s200, r_gld, False),
        ("GLD SMA-50 [H=20]", w_s50, r_gld, False),
        ("Exposure-Matched Static Gold + T-Bills", w_stat10, r_gld, False),
        ("Vol-Managed GLD Always-Long (20% Vol, Cap 2.5x)", w_vm20, r_gld, True),
        ("GLD HHT [H=10] Fixed 2.0x (Futures / 2x)", w_f2x, r_gld, True),
        ("GLD HHT [H=10] Vol-Target 20% (Cap 2.5x)", w_vt20, r_gld, True),
    ]

    curves: dict[str, pd.Series] = {}
    rows: list[dict] = []

    # Benchmark Buy & Hold first so CAPM alphas reference it directly
    r_bh = _run_cash_strategy(w_bh, r_gld, r_cash, cost_bps=COST_BPS, is_futures_notional=False)
    for name, w_s, asset_r, is_fut in specs:
        r_p = _run_cash_strategy(w_s, asset_r, r_cash, cost_bps=COST_BPS, is_futures_notional=is_fut)
        curves[name] = r_p
        st = cash_perf_summary(r_p, r_cash)
        nw = newey_west_alpha_test((r_p - r_cash).values, (r_bh - r_cash).values, max_lags=20)
        turn_s = (w_s - w_s.shift(1).fillna(0.0)).abs()
        rows.append({
            "window": label,
            "span": f"{dates_w[0].date()} -> {dates_w[-1].date()}",
            "n_days": len(dates_w),
            "strategy": name,
            "avg_exposure_pct": float(w_s.mean() * 100.0),
            "avg_daily_turn_pct": float(turn_s.mean() * 100.0),
            **st,
            "ann_alpha_vs_gld_pct": nw["ann_alpha_pct"],
            "beta_vs_gld": nw["beta"],
            "t_alpha_hac": nw["t_alpha_hac"],
            "p_alpha_hac": nw["p_alpha_hac"],
        })

    # Real UGL (2x Gold ETF) + SGOV T-Bills over valid UGL history
    valid_ugl_idx = r_ugl.dropna().index
    if len(valid_ugl_idx) >= 252:
        w_u = raw_active["hht10"].loc[valid_ugl_idx].rolling(10, min_periods=1).mean()
        c_u = r_cash.loc[valid_ugl_idx]
        r_gld_u = r_gld.loc[valid_ugl_idx]

        # If UGL covers a shorter span (e.g., Full_20Y starting Dec 2008), include matched-span Fixed 2.0x
        if len(valid_ugl_idx) < len(dates_w):
            w_f2x_u = 2.0 * w_u
            r_f2x_u = _run_cash_strategy(w_f2x_u, r_gld_u, c_u, cost_bps=COST_BPS, is_futures_notional=True)
            st_f2x_u = cash_perf_summary(r_f2x_u, c_u)
            nw_f2x_u = newey_west_alpha_test((r_f2x_u - c_u).values, (r_gld_u - c_u).values, max_lags=20)
            turn_f2x_u = (w_f2x_u - w_f2x_u.shift(1).fillna(0.0)).abs()
            rows.append({
                "window": label,
                "span": f"{valid_ugl_idx[0].date()} -> {valid_ugl_idx[-1].date()}",
                "n_days": len(valid_ugl_idx),
                "strategy": "GLD HHT [H=10] Fixed 2.0x (Matched UGL Span)",
                "avg_exposure_pct": float(w_f2x_u.mean() * 100.0),
                "avg_daily_turn_pct": float(turn_f2x_u.mean() * 100.0),
                **st_f2x_u,
                "ann_alpha_vs_gld_pct": nw_f2x_u["ann_alpha_pct"],
                "beta_vs_gld": nw_f2x_u["beta"],
                "t_alpha_hac": nw_f2x_u["t_alpha_hac"],
                "p_alpha_hac": nw_f2x_u["p_alpha_hac"],
            })

        r_ugl_p = _run_cash_strategy(w_u, r_ugl.loc[valid_ugl_idx], c_u, cost_bps=COST_BPS, is_futures_notional=False)
        curves["Real UGL (2x Gold ETF) HHT [H=10]"] = r_ugl_p
        st_u = cash_perf_summary(r_ugl_p, c_u)
        nw_u = newey_west_alpha_test((r_ugl_p - c_u).values, (r_gld_u - c_u).values, max_lags=20)
        turn_u = (w_u - w_u.shift(1).fillna(0.0)).abs()
        rows.append({
            "window": label,
            "span": f"{valid_ugl_idx[0].date()} -> {valid_ugl_idx[-1].date()}",
            "n_days": len(valid_ugl_idx),
            "strategy": "Real UGL (2x Gold ETF) HHT [H=10] + T-Bills",
            "avg_exposure_pct": float(2.0 * w_u.mean() * 100.0),
            "avg_daily_turn_pct": float(turn_u.mean() * 100.0),
            **st_u,
            "ann_alpha_vs_gld_pct": nw_u["ann_alpha_pct"],
            "beta_vs_gld": nw_u["beta"],
            "t_alpha_hac": nw_u["t_alpha_hac"],
            "p_alpha_hac": nw_u["p_alpha_hac"],
        })

    # Paired HAC mean-difference tests (uniform max_lags=20 matching src/market_study.py)
    diffs: list[dict] = []
    for cname, pa, pb in [
        ("HHT[10] minus Static Mix", curves["GLD HHT Direct [H=10] (1x + T-Bills)"], curves["Exposure-Matched Static Gold + T-Bills"]),
        ("HHT[10] minus Plain Mom[10]", curves["GLD HHT Direct [H=10] (1x + T-Bills)"], curves["GLD Plain Momentum [H=10]"]),
        ("HHT[20] minus Plain Mom[20]", curves["GLD HHT Direct [H=20] (1x + T-Bills)"], curves["GLD Plain Momentum [H=20]"]),
        ("HHT[20] minus SMA-200[20]", curves["GLD HHT Direct [H=20] (1x + T-Bills)"], curves["GLD SMA-200 [H=20]"]),
        ("HHT[10] minus GLD Buy & Hold", curves["GLD HHT Direct [H=10] (1x + T-Bills)"], curves["GLD Buy & Hold (1.0x)"]),
    ]:
        da, tv, pv = hac_mean_diff_test(pa, pb, lags=20)
        diffs.append({"window": label, "comparison": cname, "ann_diff_pct": da, "hac_t": tv, "p_two_sided": pv})

    return rows, diffs, curves


def _evaluate_3market_combo_5y(
    df_gold: pd.DataFrame,
    scores_gold: dict[str, pd.DataFrame],
    cash_gold: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, pd.Series]] | tuple[None, None, dict]:
    """Compare 2-Market (S&P + Nikkei) vs 3-Market (S&P + Nikkei + Gold) 2x ETF portfolios over 5Y."""
    sp_npz = ROOT / "data" / "sp500" / "cache" / "sp500_5y_direct_scores.npz"
    nk_npz = ROOT / "data" / "nikkei225" / "cache" / "nikkei_5y_jpy_direct_scores.npz"
    if not (sp_npz.exists() and nk_npz.exists()):
        return None, None, {}

    sp_adj = pd.read_csv(ROOT / "data" / "sp500" / "sp500_adj_close_usd.csv", index_col=0, parse_dates=True)
    nk_adj = pd.read_csv(ROOT / "data" / "nikkei225" / "nikkei_adj_close_jpy.csv", index_col=0, parse_dates=True)
    fx_jpy = pd.read_csv(ROOT / "data" / "nikkei225" / "usdjpy.csv", index_col=0, parse_dates=True).iloc[:, 0]

    ld_sp = np.load(sp_npz)
    ld_nk = np.load(nk_npz)
    t_5y = int(ld_sp["hht10"].shape[0])
    full_us = sp_adj.index
    dates_5y = full_us[-t_5y:]

    sp_h10 = align_scores_by_decision_origin(
        ld_sp["hht10"][:, list(ld_sp["cols"]).index("^GSPC")],
        sp_adj.index,
        dates_5y,
        full_us,
    )
    nk_h10 = align_scores_by_decision_origin(
        ld_nk["hht10"][:, list(ld_nk["cols"]).index("^N225")],
        nk_adj.index,
        dates_5y,
        full_us,
    )
    g_h10 = align_scores_by_decision_origin(
        scores_gold["hht10"]["GLD"].values,
        df_gold.index,
        dates_5y,
        full_us,
    )

    # Asset daily USD returns computed on full US calendar BEFORE slicing dates_5y so Day-0 is preserved
    r_sp = sp_adj["^GSPC"].pct_change().loc[dates_5y]
    nk_usd_raw = nk_adj["^N225"] / fx_jpy.reindex(nk_adj.index).ffill().bfill()
    nk_usd_full = nk_usd_raw.reindex(full_us.union(nk_usd_raw.index)).ffill().reindex(full_us)
    r_nk = nk_usd_full.pct_change().loc[dates_5y].fillna(0.0)
    gld_full = df_gold["GLD"].reindex(full_us.union(df_gold.index)).ffill().reindex(full_us)
    r_gld = gld_full.pct_change().loc[dates_5y].fillna(0.0)
    r_cash = cash_gold.reindex(full_us.union(cash_gold.index)).ffill().reindex(full_us).bfill().loc[dates_5y]

    sp_on = (sp_h10 > 0.0).astype(float)
    nk_on = (nk_h10 > 0.0).astype(float)
    gl_on = (g_h10 > 0.0).astype(float)

    w_sp_10 = sp_on.rolling(10, min_periods=1).mean()
    w_nk_10 = nk_on.rolling(10, min_periods=1).mean()
    w_gl_10 = gl_on.rolling(10, min_periods=1).mean()

    # 2-Market Pooled 10-Slot Queue
    q2_sp = pd.Series(np.where((sp_on > 0) & (nk_on > 0), 0.5, np.where(sp_on > 0, 1.0, 0.0)), index=dates_5y).rolling(10, min_periods=1).mean()
    q2_nk = pd.Series(np.where((sp_on > 0) & (nk_on > 0), 0.5, np.where(nk_on > 0, 1.0, 0.0)), index=dates_5y).rolling(10, min_periods=1).mean()

    # 3-Market Pooled 10-Slot Queue
    k3 = sp_on + nk_on + gl_on
    q3_sp = pd.Series(np.where(k3 > 0, sp_on / np.maximum(k3, 1.0), 0.0), index=dates_5y).rolling(10, min_periods=1).mean()
    q3_nk = pd.Series(np.where(k3 > 0, nk_on / np.maximum(k3, 1.0), 0.0), index=dates_5y).rolling(10, min_periods=1).mean()
    q3_gl = pd.Series(np.where(k3 > 0, gl_on / np.maximum(k3, 1.0), 0.0), index=dates_5y).rolling(10, min_periods=1).mean()

    def sim_multi_2x(ws: list[tuple[pd.Series, pd.Series]]) -> tuple[pd.Series, float]:
        tot_ex = pd.Series(0.0, index=dates_5y)
        tot_turn = pd.Series(0.0, index=dates_5y)
        avg_exp = 0.0
        for w_base, r_a in ws:
            w2 = 2.0 * w_base
            tot_ex = tot_ex + w2 * (r_a - r_cash)
            tot_turn = tot_turn + (w2 - w2.shift(1).fillna(0.0)).abs()
            avg_exp += float(w2.mean() * 100.0)
        return r_cash + tot_ex - tot_turn * (COST_BPS / 1e4), avg_exp

    portfolios = [
        ("S&P 500 Only — Fixed 2x (SSO)", [(w_sp_10, r_sp)]),
        ("Gold Only (GLD) — Fixed 2x", [(w_gl_10, r_gld)]),
        ("2-Market 50/50 (S&P + Nikkei, 2x)", [(0.5 * w_sp_10, r_sp), (0.5 * w_nk_10, r_nk)]),
        ("2-Market Pooled 10-Slot Queue (S&P + Nikkei, 2x)", [(q2_sp, r_sp), (q2_nk, r_nk)]),
        ("3-Market Equal 33/33/33 (S&P + Nikkei + Gold, 2x)", [(w_sp_10 / 3.0, r_sp), (w_nk_10 / 3.0, r_nk), (w_gl_10 / 3.0, r_gld)]),
        ("3-Market Pooled 10-Slot Queue (S&P + Nikkei + Gold, 2x)", [(q3_sp, r_sp), (q3_nk, r_nk), (q3_gl, r_gld)]),
    ]

    rows = []
    curves = {}
    for pname, legs in portfolios:
        r_p, avg_exp = sim_multi_2x(legs)
        curves[pname] = r_p
        st = cash_perf_summary(r_p, r_cash)
        nw = newey_west_alpha_test((r_p - r_cash).values, (r_sp - r_cash).values, max_lags=20)
        rows.append({
            "portfolio": pname,
            "avg_exposure_pct": avg_exp,
            **st,
            "ann_alpha_vs_sp500_pct": nw["ann_alpha_pct"],
            "beta_vs_sp500": nw["beta"],
            "t_alpha_vs_sp500_hac": nw["t_alpha_hac"],
            "p_alpha_vs_sp500_hac": nw["p_alpha_hac"],
        })

    # Unlevered 1x HHT daily return correlation matrix
    r_1x_sp = _run_cash_strategy(w_sp_10, r_sp, r_cash, cost_bps=COST_BPS)
    r_1x_nk = _run_cash_strategy(w_nk_10, r_nk, r_cash, cost_bps=COST_BPS)
    r_1x_gl = _run_cash_strategy(w_gl_10, r_gld, r_cash, cost_bps=COST_BPS)
    corr_df = pd.DataFrame({
        "SP500_HHT_1x": r_1x_sp,
        "Nikkei_USD_HHT_1x": r_1x_nk,
        "Gold_GLD_HHT_1x": r_1x_gl,
        "SP500_BuyHold": r_sp,
    }).corr()

    return pd.DataFrame(rows), corr_df, curves


def _plot_gold_figure(
    curves_20y: dict[str, pd.Series],
    curves_5y: dict[str, pd.Series],
    combo_curves: dict[str, pd.Series],
    perf_df: pd.DataFrame,
    diffs_df: pd.DataFrame,
    out_path: Path,
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(16.0, 10.2))

    # Top-Left: Full ~20Y Cumulative Wealth (Log scale)
    s20 = [
        ("GLD HHT [H=10] Fixed 2.0x (Futures / 2x)", "#805ad5", "-", 2.0),
        ("GLD HHT Direct [H=10] (1x + T-Bills)", "#1a365d", "-", 2.2),
        ("GLD HHT Direct [H=20] (1x + T-Bills)", "#2b6cb0", "-", 1.6),
        ("GLD SMA-200 [H=20]", "#dd6b20", "-.", 1.4),
        ("GLD Plain Momentum [H=10]", "#c53030", ":", 1.4),
        ("GLD Buy & Hold (1.0x)", "#000000", "--", 1.5),
    ]
    for lbl, col, ls, lw in s20:
        if lbl in curves_20y:
            eq = (1.0 + curves_20y[lbl]).cumprod()
            dd = (eq / eq.cummax() - 1.0) * 100.0
            axes[0, 0].plot(eq.index, eq.values, color=col, ls=ls, lw=lw, label=f"{lbl} ({eq.iloc[-1]:.2f}x)")
            axes[1, 0].plot(dd.index, dd.values, color=col, ls=ls, lw=1.25)
    axes[0, 0].set_yscale("log")
    axes[0, 0].set_title("Gold (GLD): Full ~20-Year Out-of-Sample Wealth (Log Scale, Net 5 bps)", fontweight="bold")
    axes[0, 0].set_ylabel("Cumulative Wealth (1.0 = Start)")
    axes[0, 0].legend(loc="upper left", fontsize=7.8)
    axes[0, 0].grid(alpha=0.25)

    axes[1, 0].set_title("Full ~20-Year Underwater Drawdowns (%)", fontweight="bold")
    axes[1, 0].set_ylabel("Drawdown (%)")
    axes[1, 0].grid(alpha=0.25)

    # Top-Right: 5Y Wealth (Gold Standalone 1x/UGL vs 2-Market & 3-Market 2x Combos)
    s5_gold = [
        ("GLD Buy & Hold (1.0x)", "#000000", "--", 1.5),
        ("GLD HHT Direct [H=10] (1x + T-Bills)", "#1a365d", "-", 2.0),
        ("Real UGL (2x Gold ETF) HHT [H=10]", "#d69e2e", "-", 2.0),
    ]
    for lbl, col, ls, lw in s5_gold:
        if lbl in curves_5y:
            eq = (1.0 + curves_5y[lbl]).cumprod()
            axes[0, 1].plot(eq.index, eq.values, color=col, ls=ls, lw=lw, label=f"{lbl} ({eq.iloc[-1]-1:+.0%})")
    for lbl, col, ls, lw in [
        ("2-Market Pooled 10-Slot Queue (S&P + Nikkei, 2x)", "#2b6cb0", "-", 1.8),
        ("3-Market Pooled 10-Slot Queue (S&P + Nikkei + Gold, 2x)", "#2f855a", "-", 2.3),
    ]:
        if lbl in combo_curves:
            eq = (1.0 + combo_curves[lbl]).cumprod()
            axes[0, 1].plot(eq.index, eq.values, color=col, ls=ls, lw=lw, label=f"{lbl} ({eq.iloc[-1]-1:+.0%})")
    axes[0, 1].set_title("5-Year (1,250d) Gold HHT, Real UGL (2x) & 3-Market Portfolio Combo", fontweight="bold")
    axes[0, 1].set_ylabel("Cumulative Wealth (1.0 = Start)")
    axes[0, 1].legend(loc="upper left", fontsize=7.6)
    axes[0, 1].grid(alpha=0.25)

    # Bottom-Right: Newey-West HAC t-Statistics across 5Y & 20Y
    bar_labels = [
        "CAPM Alpha\nHHT[10]",
        "CAPM Alpha\nHHT[20]",
        "vs Static Mix\nHHT[10]",
        "vs Plain Mom\nHHT[10]",
        "vs SMA-200\nHHT[20]",
    ]
    x = np.arange(len(bar_labels))
    w = 0.34
    for i, (wlbl, col) in enumerate([("5Y", "#1a365d"), ("Full_20Y", "#d69e2e")]):
        p_sub = perf_df[perf_df["window"] == wlbl]
        d_sub = diffs_df[diffs_df["window"] == wlbl]
        t_vals = [
            float(p_sub[p_sub["strategy"] == "GLD HHT Direct [H=10] (1x + T-Bills)"]["t_alpha_hac"].iloc[0]),
            float(p_sub[p_sub["strategy"] == "GLD HHT Direct [H=20] (1x + T-Bills)"]["t_alpha_hac"].iloc[0]),
            float(d_sub[d_sub["comparison"] == "HHT[10] minus Static Mix"]["hac_t"].iloc[0]),
            float(d_sub[d_sub["comparison"] == "HHT[10] minus Plain Mom[10]"]["hac_t"].iloc[0]),
            float(d_sub[d_sub["comparison"] == "HHT[20] minus SMA-200[20]"]["hac_t"].iloc[0]),
        ]
        axes[1, 1].bar(x + (i - 0.5) * w, t_vals, width=w, color=col, label=wlbl.replace("_", " "))
    axes[1, 1].axhline(1.96, color="#c53030", ls="--", lw=1.3, label="t = +1.96 (p = 0.05)")
    axes[1, 1].axhline(0.0, color="black", lw=0.9)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels(bar_labels, fontsize=8.5)
    axes[1, 1].set_ylabel("Newey-West HAC t-Statistic")
    axes[1, 1].set_title("Gold HHT Statistical Edge Audit (5-Year vs Full ~20-Year)", fontweight="bold")
    axes[1, 1].legend(loc="best", fontsize=8.5)
    axes[1, 1].grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_path, dpi=155, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free HHT study on Gold (GLD, GC=F, UGL).")
    parser.add_argument("--refresh", action="store_true", help="Force re-download from Yahoo Finance & recompute cache.")
    parser.add_argument("--offline", action="store_true", help="Use saved data/gold CSVs only.")
    args = parser.parse_args()

    data_dir = ROOT / "data" / "gold"
    cache_dir = data_dir / "cache"
    tab_dir = ROOT / "results" / "gold" / "tables"
    fig_dir = ROOT / "results" / "gold" / "figures"
    for d in [data_dir, cache_dir, tab_dir, fig_dir]:
        d.mkdir(parents=True, exist_ok=True)

    df, irx_pct = fetch_or_load_gold_data(data_dir, refresh=args.refresh, offline=args.offline)
    scores = load_or_extract_gold_scores(df, cache_dir / "gold_full_direct_scores.npz", refresh=args.refresh)

    dates_full = scores["hht10"].index
    log_gld = np.log(df["GLD"])
    r_gld_full = df["GLD"].pct_change().loc[dates_full]
    r_ugl_full = df["UGL"].pct_change().loc[dates_full]
    cash_full = ((1.0 + irx_pct.shift(1).bfill() / 100.0) ** (1.0 / 252.0) - 1.0).loc[dates_full]

    # Causal rolling signals computed strictly over full history before window slicing
    sma200_dev = (log_gld - log_gld.rolling(200, min_periods=200).mean()).shift(1).loc[dates_full]
    sma50_dev = (log_gld - log_gld.rolling(50, min_periods=50).mean()).shift(1).loc[dates_full]

    raw_active = {
        "hht10": (scores["hht10"]["GLD"] > 0.0).astype(float),
        "hht20": (scores["hht20"]["GLD"] > 0.0).astype(float),
        "pln10": (scores["pln10"]["GLD"] > 0.0).astype(float),
        "pln20": (scores["pln20"]["GLD"] > 0.0).astype(float),
        "sma200": (sma200_dev > 0.0).astype(float),
        "sma50": (sma50_dev > 0.0).astype(float),
    }
    cvol_full = _causal_blended_vol(df["GLD"].pct_change()).shift(1).loc[dates_full]

    # Align 5Y window to the frozen cross-market S&P 500 1,250-day benchmark when available
    sp_csv = ROOT / "data" / "sp500" / "sp500_adj_close_usd.csv"
    sp_npz = ROOT / "data" / "sp500" / "cache" / "sp500_5y_direct_scores.npz"
    if sp_csv.exists() and sp_npz.exists():
        sp_idx = pd.read_csv(sp_csv, index_col=0, parse_dates=True).index
        sp_5y_dates = sp_idx[-int(np.load(sp_npz)["hht10"].shape[0]) :]
        dates_5y = sp_5y_dates if sp_5y_dates.isin(dates_full).all() else dates_full[-1250:]
    else:
        dates_5y = dates_full[-1250:]

    # 3. Non-Overlapping Pesaran-Timmermann Audit (GLD & GC=F across 5Y & Full 20Y)
    from scipy import stats

    print("[3/4] Running Non-Overlapping Pesaran-Timmermann Timing & Performance Audits (5Y & ~20Y)...")
    pt_rows = []
    for wlbl, d_slice in [("5Y", dates_5y), ("Full_20Y", dates_full)]:
        s_pos = df.index.get_indexer([d_slice[0]])[0]
        n_w = len(d_slice)
        origs = np.arange(s_pos - 1, s_pos - 1 + n_w)
        for tk in ["GLD", "GC=F"]:
            log_arr = np.log(df[tk].values)
            for h_days, h_key, p_key in [(10, "hht10", "pln10"), (20, "hht20", "pln20")]:
                valid = n_w - h_days
                fwd = np.array([log_arr[min(len(log_arr) - 1, o + h_days)] - log_arr[o] for o in origs])[:valid]
                h_hit, h_z = non_overlapping_pt_z(fwd, scores[h_key][tk].loc[d_slice].values[:valid], h_days)
                p_hit, p_z = non_overlapping_pt_z(fwd, scores[p_key][tk].loc[d_slice].values[:valid], h_days)
                pt_rows.append({
                    "window": wlbl,
                    "ticker": tk,
                    "horizon": h_days,
                    "hht_hit_pct": h_hit,
                    "hht_nonoverlap_pt_z": h_z,
                    "hht_two_sided_p": float(2.0 * (1.0 - stats.norm.cdf(abs(h_z)))),
                    "plain_hit_pct": p_hit,
                    "plain_nonoverlap_pt_z": p_z,
                    "plain_two_sided_p": float(2.0 * (1.0 - stats.norm.cdf(abs(p_z)))),
                })

    r5, d5, c5 = _evaluate_gold_window("5Y", dates_5y, r_gld_full, r_ugl_full, cash_full, raw_active, cvol_full)
    r20, d20, c20 = _evaluate_gold_window("Full_20Y", dates_full, r_gld_full, r_ugl_full, cash_full, raw_active, cvol_full)

    pt_df = pd.DataFrame(pt_rows)
    perf_df = pd.DataFrame(r5 + r20)
    diffs_df = pd.DataFrame(d5 + d20)

    pt_df.to_csv(tab_dir / "gold_timing_audit.csv", index=False)
    perf_df.to_csv(tab_dir / "gold_cash_aware_summary.csv", index=False)
    diffs_df.to_csv(tab_dir / "gold_hac_diff_tests.csv", index=False)

    # 4. 3-Market Combo (S&P 500 + Nikkei 225 + Gold) & Publication Chart
    print("[4/4] Evaluating 3-Market Portfolio Diversification (S&P 500 + Nikkei 225 + Gold) & Saving Figure...")
    combo_df, corr_df, combo_curves = _evaluate_3market_combo_5y(df, scores, cash_full)
    if combo_df is not None:
        combo_df.to_csv(tab_dir / "gold_portfolio_combo_5y.csv", index=False)
        corr_df.to_csv(tab_dir / "gold_portfolio_correlations_5y.csv")

    _plot_gold_figure(c20, c5, combo_curves, perf_df, diffs_df, fig_dir / "gold_hht_study.png")

    print("\n" + "=" * 96)
    print("  GOLD (GLD) TIMING AUDIT — NON-OVERLAPPING PESARAN-TIMMERMANN (FROZEN PARAMETERS)")
    print("=" * 96)
    print(pt_df.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    for wlbl in ["5Y", "Full_20Y"]:
        print(f"\n=== GOLD ({wlbl}) PERFORMANCE SUMMARY (NET {COST_BPS:.0f} BPS, US T-BILL CASH) ===")
        sub = perf_df[perf_df["window"] == wlbl][
            ["span", "n_days", "strategy", "avg_exposure_pct", "cagr_pct", "vol_pct", "excess_sharpe", "max_dd_pct", "ann_alpha_vs_gld_pct", "t_alpha_hac", "p_alpha_hac"]
        ]
        print(sub.to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print(f"\n  Paired HAC Mean Diffs ({wlbl}):")
        print(diffs_df[diffs_df["window"] == wlbl][["comparison", "ann_diff_pct", "hac_t", "p_two_sided"]].to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    if combo_df is not None:
        print("\n=== 5-YEAR 3-MARKET PORTFOLIO COMBO (S&P 500 + NIKKEI 225 USD + GOLD GLD, 2x) ===")
        print(combo_df[["portfolio", "avg_exposure_pct", "cagr_pct", "vol_pct", "excess_sharpe", "max_dd_pct", "ann_alpha_vs_sp500_pct", "t_alpha_vs_sp500_hac", "p_alpha_vs_sp500_hac"]].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
        print("\n=== 5-YEAR DAILY RETURN CORRELATIONS (1x HHT STRATEGIES) ===")
        print(corr_df.to_string(float_format=lambda v: f"{v:.3f}"))

    print(f"\nSaved Gold CSVs -> {tab_dir}")
    print(f"Saved Gold PNG  -> {fig_dir / 'gold_hht_study.png'}")


if __name__ == "__main__":
    main()
