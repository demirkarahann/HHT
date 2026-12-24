r"""
Live Daily HHT Trading Signal & Position-Sizing Generator.

Computes strictly causal Multi-Day HHT Direct Phase [H=10 & H=20] signals up through the
latest market close and outputs actionable daily recommendations across:
  1. Unlevered Index / ETF Sleeve (e.g., SPY / VOO, 1321.T, EXS1.DE + T-Bill / Money-Market Cash)
  2. Volatility-Targeted & Fixed-Leverage Index Futures Sleeve (CME MES/ES, OSE NK225m, Eurex FDAX)
  3. Dynamic Top-20 Liquid Stocks Trend-Aligned Sleeve (Dual-Lock: Index Uptrend AND Stock Uptrend)

Outputs exact target weights (%), yesterday's weights (%), today's net trade action
(BUY / SCALE IN, HOLD, TRIM / SCALE OUT, or STAY IN CASH), and dollar/local-currency sizing.

Usage:
  .\.venv\Scripts\python.exe scripts\live_daily_signals.py
  .\.venv\Scripts\python.exe scripts\live_daily_signals.py --capital 25000 --markets sp500 nikkei225 dax40
  .\.venv\Scripts\python.exe scripts\live_daily_signals.py --offline
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import sys
import zlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.hht import compute_hht
from src.us_de_data import DAX_CANDIDATES, DAX_INDEX, SP500_CANDIDATES, SP500_INDEX
from src.nikkei_data import NIKKEI_CANDIDATES, NIKKEI_INDEX


@dataclass
class LiveMarketSpec:
    slug: str
    name: str
    index_ticker: str
    etf_proxy: str
    cash_proxy: str
    futures_proxy: str
    ccy: str
    ccy_symbol: str
    candidates: list[str]
    local_adj_csv: Path
    local_turn_csv: Path
    fx_ticker: str | None
    local_fx_csv: Path | None
    edge_tier: str


MARKETS: dict[str, LiveMarketSpec] = {
    "sp500": LiveMarketSpec(
        slug="sp500",
        name="USA — S&P 500",
        index_ticker=SP500_INDEX,
        etf_proxy="SPY / VOO",
        cash_proxy="SGOV / BIL (US 13w T-Bills)",
        futures_proxy="CME Micro E-mini S&P (MES) / E-mini (ES)",
        ccy="USD",
        ccy_symbol="$",
        candidates=SP500_CANDIDATES[:32],
        local_adj_csv=ROOT / "data" / "sp500" / "sp500_adj_close_usd.csv",
        local_turn_csv=ROOT / "data" / "sp500" / "sp500_turnover_usd.csv",
        fx_ticker=None,
        local_fx_csv=None,
        edge_tier="PRIMARY EDGE (p < 0.005 across all strict tests)",
    ),
    "nikkei225": LiveMarketSpec(
        slug="nikkei225",
        name="Japan — Nikkei 225",
        index_ticker=NIKKEI_INDEX,
        etf_proxy="1321.T (NEXT FUNDS Nikkei 225) / DXJ",
        cash_proxy="JPY Money Market / BOJ Call Rate",
        futures_proxy="OSE Nikkei 225 mini (NK225m) / Large",
        ccy="JPY",
        ccy_symbol="¥",
        candidates=NIKKEI_CANDIDATES[:32],
        local_adj_csv=ROOT / "data" / "nikkei225" / "nikkei_adj_close_jpy.csv",
        local_turn_csv=ROOT / "data" / "nikkei225" / "nikkei_turnover_jpy.csv",
        fx_ticker="JPY=X",
        local_fx_csv=ROOT / "data" / "nikkei225" / "usdjpy.csv",
        edge_tier="CONFIRMED EDGE (p = 0.014 - 0.029 timing & Sharpe)",
    ),
    "dax40": LiveMarketSpec(
        slug="dax40",
        name="Germany — DAX 40",
        index_ticker=DAX_INDEX,
        etf_proxy="EXS1.DE (iShares Core DAX)",
        cash_proxy="XEON.DE (€STR / ECB Deposit Rate)",
        futures_proxy="Eurex Mini-DAX (FDXM) / FDAX",
        ccy="EUR",
        ccy_symbol="€",
        candidates=DAX_CANDIDATES[:32],
        local_adj_csv=ROOT / "data" / "dax40" / "dax_adj_close_eur.csv",
        local_turn_csv=ROOT / "data" / "dax40" / "dax_turnover_eur.csv",
        fx_ticker="EUR=X",
        local_fx_csv=ROOT / "data" / "dax40" / "usdeur.csv",
        edge_tier="SECONDARY / DEFENSIVE (Stock timing p = 0.005, Index alpha ns)",
    ),
}


def _worker_detailed_hht_window(args: tuple[np.ndarray, int]) -> tuple[float, float, float, float]:
    """
    Compute exact frozen causal 300-day CEEMD + Hilbert Direct Phase components on `x_win`:
      Returns (score_h10, score_h20, vel_10, quad_lead).
    """
    x_win, seed = args
    res = compute_hht(
        x_win,
        n_imfs=6,
        n_trials=6,
        noise_ratio=0.15,
        freq_smooth_method="savgol",
        seed=seed,
    )
    x_low4 = np.sum(res.imfs[3:, :], axis=0) + res.residual
    vol = float(np.std(np.diff(x_win))) + 1e-6

    ch3_s = float(np.std(res.c_hat[2])) + 1e-6
    ch4_s = float(np.std(res.c_hat[3])) + 1e-6
    quad = -0.35 * float(res.c_hat[2, -1] / ch3_s) - 0.35 * float(res.c_hat[3, -1] / ch4_s)

    vel_10 = float(x_low4[-1] - x_low4[-11]) / (vol * np.sqrt(10.0))
    vel_15 = float(x_low4[-1] - x_low4[-16]) / (vol * np.sqrt(15.0))
    return vel_10 + quad, vel_15 + quad, vel_10, quad


def _deterministic_window_seed(ticker: str, dt: pd.Timestamp) -> int:
    """Calendar-anchored deterministic seed so historical CEEMD scores never drift across daily runs."""
    key = f"{ticker}:{pd.Timestamp(dt).strftime('%Y-%m-%d')}".encode("utf-8")
    return int(zlib.crc32(key) & 0x7FFFFFFF)


def _load_historical_duty_cycle(spec: LiveMarketSpec, default: float = 0.36) -> float:
    """
    Load exact 5-year causal H=10 duty cycle from cached study scores when available.
    Entered only via sqrt(duty_ref) and bounded to [0.30, 0.65] alongside the 2.0x ETF cap
    (2.5x futures cap) so aging static caches cannot distort live sizing.
    """
    cache_dir = ROOT / "data" / spec.slug / "cache"
    candidates = [
        cache_dir / f"{spec.slug}_5y_direct_scores.npz",
        cache_dir / "nikkei_5y_jpy_direct_scores.npz",
    ]
    for cp in candidates:
        if cp.exists():
            try:
                ld = np.load(cp)
                cols = list(ld["cols"])
                if spec.index_ticker in cols:
                    sc = ld["hht10"][:, cols.index(spec.index_ticker)]
                    sig10 = pd.Series((sc > 0.0).astype(float)).rolling(10, min_periods=1).mean()
                    return float(np.clip(sig10.mean(), 0.30, 0.65))
            except Exception:
                pass
    return default


def _intraday_bar_status(
    slug: str,
    latest_date_str: str,
    data_source: str,
    utc_now: datetime | None = None,
) -> str | None:
    """Flag when Yahoo Finance's latest bar reflects a still-open intraday exchange session."""
    if not data_source.startswith("LIVE"):
        return None
    now_u = utc_now or datetime.now(timezone.utc)
    if slug == "sp500" and latest_date_str == str(now_u.date()):
        if now_u.hour < 19:
            return "EARLY INTRADAY BAR (US session still open — re-run near 23:30 TR / 15:30 ET close before trading)"
        if now_u.hour < 21:
            return "LIVE PRE-CLOSE BAR (near US market close)"
    elif slug == "nikkei225":
        jst = now_u + timedelta(hours=9)
        if latest_date_str == str(jst.date()) and (jst.hour, jst.minute) < (15, 30):
            return "INTRADAY BAR (Tokyo session still open — closes 15:30 JST / 09:30 TR)"
    elif slug == "dax40" and latest_date_str == str(now_u.date()) and (now_u.hour, now_u.minute) < (16, 35):
        return "INTRADAY BAR (Frankfurt XETRA session may still be open)"
    return None


def _compute_pooled_queue_weights(sp_s: pd.Series, nk_s: pd.Series) -> tuple[float, float, float, float]:
    """
    Align S&P 500 and Nikkei 225 active-signal series on their sorted union calendar
    so a newly closed Tokyo Day-T signal is never truncated before NYSE opens on Day T.
    Returns (q_sp_now, q_sp_prev, q_nk_now, q_nk_prev).
    """
    union_idx = sp_s.index.union(nk_s.index).sort_values()
    sp_al = sp_s.reindex(union_idx).ffill().fillna(0.0).values
    nk_al = nk_s.reindex(union_idx).ffill().fillna(0.0).values
    q_sp = np.where((sp_al > 0) & (nk_al > 0), 0.5, np.where(sp_al > 0, 1.0, 0.0))
    q_nk = np.where((sp_al > 0) & (nk_al > 0), 0.5, np.where(nk_al > 0, 1.0, 0.0))
    return (
        float(np.mean(q_sp[-10:])),
        float(np.mean(q_sp[-11:-1])),
        float(np.mean(q_nk[-10:])),
        float(np.mean(q_nk[-11:-1])),
    )


def _extract_ticker_df(raw: pd.DataFrame, ticker: str | None) -> pd.DataFrame | None:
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


def _fetch_market_panel(spec: LiveMarketSpec, offline: bool, index_only: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, float, str]:
    fx_rate = 1.0
    if spec.local_fx_csv is not None and spec.local_fx_csv.exists():
        fx_rate = float(pd.read_csv(spec.local_fx_csv, index_col=0, parse_dates=True).iloc[-1, 0])

    if not offline:
        try:
            import yfinance as yf
            start_dt = pd.Timestamp.today() - pd.Timedelta(days=650)
            end_dt = pd.Timestamp.today() + pd.Timedelta(days=2)
            base_tks = [spec.index_ticker] if index_only else ([spec.index_ticker] + spec.candidates)
            tks = base_tks + ([spec.fx_ticker] if spec.fx_ticker else [])
            raw = yf.download(
                tks,
                start=start_dt.strftime("%Y-%m-%d"),
                end=end_dt.strftime("%Y-%m-%d"),
                auto_adjust=False,
                progress=False,
                group_by="ticker",
                threads=True,
            )
            idx_df = _extract_ticker_df(raw, spec.index_ticker)
            if idx_df is not None and not idx_df.empty:
                if spec.fx_ticker:
                    fx_df = _extract_ticker_df(raw, spec.fx_ticker)
                    if fx_df is not None and "Close" in fx_df.columns:
                        fx_s = fx_df["Close"].dropna()
                        if len(fx_s) > 0:
                            fx_rate = float(fx_s.iloc[-1])
                idx_raw = (
                    idx_df["Adj Close"].fillna(idx_df["Close"])
                    if "Adj Close" in idx_df.columns
                    else idx_df["Close"]
                )
                idx_s = idx_raw.dropna()
                if len(idx_s) >= 330:
                    idx_s.index = pd.to_datetime(idx_s.index).tz_localize(None)
                    cal = idx_s[idx_s > 0].sort_index().index
                    cal = cal[~cal.duplicated(keep="last")]
                    adj_d = {spec.index_ticker: idx_s.reindex(cal)}
                    close_d = {spec.index_ticker: idx_df["Close"].tz_localize(None).reindex(cal).ffill()}
                    vol_d = {spec.index_ticker: idx_df["Volume"].tz_localize(None).reindex(cal).fillna(0.0)}
                    if not index_only:
                        for tk in spec.candidates:
                            df = _extract_ticker_df(raw, tk)
                            if df is None or df.empty:
                                continue
                            df.index = pd.to_datetime(df.index).tz_localize(None)
                            df = df[~df.index.duplicated(keep="last")].sort_index()
                            s_raw = df["Adj Close"].fillna(df["Close"]) if "Adj Close" in df.columns else df["Close"]
                            sa = s_raw.reindex(cal)
                            # Require >=95% coverage and valid initial history so ffill() is strictly causal on recent windows
                            if sa.notna().mean() >= 0.95 and sa.iloc[:-325].notna().any() and (sa.dropna() > 0).all():
                                adj_d[tk] = sa.ffill().bfill()
                                close_d[tk] = df["Close"].reindex(cal).ffill().bfill()
                                vol_d[tk] = df["Volume"].reindex(cal).ffill().fillna(0.0)
                    adj_df = pd.DataFrame(adj_d, index=cal)
                    turn_df = pd.DataFrame(close_d, index=cal) * pd.DataFrame(vol_d, index=cal)
                    return adj_df, turn_df, fx_rate, "LIVE Yahoo Finance"
        except Exception as exc:
            print(f"  [Info] Live download unavailable for {spec.slug} ({exc.__class__.__name__}); using saved local dataset.")

    adj_df = pd.read_csv(spec.local_adj_csv, index_col=0, parse_dates=True).iloc[-450:]
    turn_df = pd.read_csv(spec.local_turn_csv, index_col=0, parse_dates=True).iloc[-450:]
    if index_only:
        adj_df = adj_df[[spec.index_ticker]]
        turn_df = turn_df[[spec.index_ticker]]
    return adj_df, turn_df, fx_rate, f"LOCAL CSV ({spec.local_adj_csv.name})"


def _compute_gold_overlay_metrics(gld_s: pd.Series) -> dict:
    """
    Compute strictly causal today (`now`, up to `iloc[-1]`) and yesterday (`prev`, up to `iloc[-2]`)
    GLD cash-sweep sizing fractions for VolMgr 15% (1x cap) and SMA-200 [H=20] (1x).
    """
    s = gld_s.dropna()
    s = s[s > 0].sort_index()
    s = s[~s.index.duplicated(keep="last")]
    if len(s) < 225:
        raise ValueError(f"Need >= 225 GLD bars for 200-day SMA + 20-day tranches, got {len(s)}")

    rets = s.pct_change()
    v21 = rets.rolling(21, min_periods=21).std(ddof=1) * np.sqrt(252.0)
    v63 = rets.rolling(63, min_periods=63).std(ddof=1) * np.sqrt(252.0)
    cvol = (0.55 * v21 + 0.45 * v63).clip(lower=0.10)
    vol_now = float(cvol.iloc[-1])
    vol_prev = float(cvol.iloc[-2])

    vm15_now = float(np.clip(0.15 / vol_now, 0.0, 1.0))
    vm15_prev = float(np.clip(0.15 / vol_prev, 0.0, 1.0))

    log_g = np.log(s)
    sma200_line = log_g.rolling(200, min_periods=200).mean()
    sma200_on = (log_g > sma200_line).astype(float)
    sma20_now = float(sma200_on.iloc[-20:].mean())
    sma20_prev = float(sma200_on.iloc[-21:-1].mean())
    above_sma200_now = bool(log_g.iloc[-1] > sma200_line.iloc[-1])
    sma200_px_now = float(np.exp(sma200_line.iloc[-1]))

    return {
        "latest_date": str(pd.Timestamp(s.index[-1]).date()),
        "close": round(float(s.iloc[-1]), 2),
        "day_ret_pct": round(float(rets.iloc[-1] * 100.0), 2) if pd.notna(rets.iloc[-1]) else 0.0,
        "causal_vol_pct": round(vol_now * 100.0, 1),
        "cvol_now": vol_now,
        "cvol_prev": vol_prev,
        "vm15_now": vm15_now,
        "vm15_prev": vm15_prev,
        "sma20_now": sma20_now,
        "sma20_prev": sma20_prev,
        "above_sma200_now": above_sma200_now,
        "sma200_px_now": round(sma200_px_now, 2),
    }


def _fetch_gold_overlay(offline: bool) -> dict:
    """Download latest GLD history (or load local CSV) and compute cash-sweep overlay metrics."""
    if not offline:
        try:
            import yfinance as yf
            start_dt = (pd.Timestamp.today() - pd.Timedelta(days=450)).strftime("%Y-%m-%d")
            end_dt = (pd.Timestamp.today() + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
            raw = yf.download(
                ["GLD"],
                start=start_dt,
                end=end_dt,
                auto_adjust=False,
                progress=False,
                group_by="ticker",
                threads=False,
            )
            g_df = _extract_ticker_df(raw, "GLD")
            if g_df is not None and not g_df.empty:
                col = "Adj Close" if "Adj Close" in g_df.columns else "Close"
                s = g_df[col].fillna(g_df["Close"]) if "Close" in g_df.columns else g_df[col]
                s.index = pd.to_datetime(s.index).tz_localize(None)
                s = s[s > 0].dropna().sort_index()
                s = s[~s.index.duplicated(keep="last")]
                if len(s) >= 225:
                    return {**_compute_gold_overlay_metrics(s), "data_source": "LIVE Yahoo Finance"}
        except Exception as exc:
            print(f"  [Info] Live download unavailable for GLD ({exc.__class__.__name__}); using saved local dataset.")

    for csv_path in [
        ROOT / "data" / "gold" / "gold_prices_usd.csv",
        ROOT / "data" / "diversification" / "diversifier_prices_usd.csv",
    ]:
        if csv_path.exists():
            df_g = pd.read_csv(csv_path, index_col=0, parse_dates=True)
            if "GLD" in df_g.columns:
                s = df_g["GLD"].dropna().iloc[-350:]
                if len(s) >= 225:
                    return {**_compute_gold_overlay_metrics(s), "data_source": f"LOCAL CSV ({csv_path.name})"}
    raise FileNotFoundError("Unable to load GLD history from Yahoo Finance or local CSVs.")


def _compute_gold_cash_sweep_allocations(
    capital_usd: float,
    sp_now: float,
    sp_prev: float,
    nk_now: float,
    nk_prev: float,
    g_mult_now: float,
    g_mult_prev: float,
) -> dict[str, float]:
    """
    Compute exact dollar allocations for 50/50 Core (SSO + EZJ) + Idle-Cash Sweep into 1x GLD + residual SGOV.
    S&P and Nikkei get 100% first priority; leftover idle cash is swept into GLD at `g_mult`.
    """
    us_now = capital_usd * (0.5 * sp_now)
    us_prev = capital_usd * (0.5 * sp_prev)
    jp_now = capital_usd * (0.5 * nk_now)
    jp_prev = capital_usd * (0.5 * nk_prev)
    idle_now = max(0.0, capital_usd - us_now - jp_now)
    idle_prev = max(0.0, capital_usd - us_prev - jp_prev)
    gld_now = idle_now * float(np.clip(g_mult_now, 0.0, 1.0))
    gld_prev = idle_prev * float(np.clip(g_mult_prev, 0.0, 1.0))
    cash_now = max(0.0, capital_usd - us_now - jp_now - gld_now)
    eff_exp = 2.0 * (0.5 * sp_now + 0.5 * nk_now) + (gld_now / capital_usd if capital_usd > 0 else 0.0)
    return {
        "us_now": us_now,
        "us_prev": us_prev,
        "jp_now": jp_now,
        "jp_prev": jp_prev,
        "gld_now": gld_now,
        "gld_prev": gld_prev,
        "cash_now": cash_now,
        "eff_exp": eff_exp,
    }


def _compute_pooled_gold_sweep_allocations(
    capital_usd: float,
    q_sp_now: float,
    q_sp_prev: float,
    q_nk_now: float,
    q_nk_prev: float,
    g_mult_now: float,
    g_mult_prev: float,
) -> dict[str, float]:
    """
    Compute exact dollar allocations for Pooled 10-Slot Queue (SSO + EZJ) + Idle-Cash Sweep into 1x GLD + SGOV.
    Equity queue positions get 100% first priority; remaining idle cash is swept into GLD at `g_mult`.
    """
    us_now = capital_usd * float(np.clip(q_sp_now, 0.0, 1.0))
    us_prev = capital_usd * float(np.clip(q_sp_prev, 0.0, 1.0))
    jp_now = capital_usd * float(np.clip(q_nk_now, 0.0, 1.0))
    jp_prev = capital_usd * float(np.clip(q_nk_prev, 0.0, 1.0))
    idle_now = max(0.0, capital_usd - us_now - jp_now)
    idle_prev = max(0.0, capital_usd - us_prev - jp_prev)
    gld_now = idle_now * float(np.clip(g_mult_now, 0.0, 1.0))
    gld_prev = idle_prev * float(np.clip(g_mult_prev, 0.0, 1.0))
    cash_now = max(0.0, capital_usd - us_now - jp_now - gld_now)
    eff_exp = (2.0 * (us_now + jp_now) + gld_now) / capital_usd if capital_usd > 0 else 0.0
    return {
        "us_now": us_now,
        "us_prev": us_prev,
        "jp_now": jp_now,
        "jp_prev": jp_prev,
        "gld_now": gld_now,
        "gld_prev": gld_prev,
        "cash_now": cash_now,
        "eff_exp": eff_exp,
    }


def _compute_invvol_gold_allocations(
    capital_usd: float,
    sp_now: float,
    sp_prev: float,
    nk_now: float,
    nk_prev: float,
    g_mult_now: float,
    g_mult_prev: float,
    vol_sp_now: float,
    vol_sp_prev: float,
    vol_nk_now: float,
    vol_nk_prev: float,
    vol_g_now: float,
    vol_g_prev: float,
) -> dict[str, float]:
    """
    Compute exact dollar allocations for Causal Inverse-Volatility Parity across 2x SSO, 2x EZJ, and 1x GLD.
    Each sleeve's inverse-effective-vol capital share is capped at 0.50 and re-normalized to sum to 1.0.
    """
    def _shares(v_sp: float, v_nk: float, v_g: float) -> tuple[float, float, float]:
        raw = np.array([
            1.0 / (max(float(v_sp), 0.10) * 2.0),
            1.0 / (max(float(v_nk), 0.10) * 2.0),
            1.0 / (max(float(v_g), 0.10) * 1.0),
        ], dtype=float)
        sh = np.minimum(raw / raw.sum(), 0.50)
        sh = sh / sh.sum()
        return float(sh[0]), float(sh[1]), float(sh[2])

    sh_sp_now, sh_nk_now, sh_g_now = _shares(vol_sp_now, vol_nk_now, vol_g_now)
    sh_sp_prev, sh_nk_prev, sh_g_prev = _shares(vol_sp_prev, vol_nk_prev, vol_g_prev)

    us_now = capital_usd * sh_sp_now * float(np.clip(sp_now, 0.0, 1.0))
    us_prev = capital_usd * sh_sp_prev * float(np.clip(sp_prev, 0.0, 1.0))
    jp_now = capital_usd * sh_nk_now * float(np.clip(nk_now, 0.0, 1.0))
    jp_prev = capital_usd * sh_nk_prev * float(np.clip(nk_prev, 0.0, 1.0))
    gld_now = capital_usd * sh_g_now * float(np.clip(g_mult_now, 0.0, 1.0))
    gld_prev = capital_usd * sh_g_prev * float(np.clip(g_mult_prev, 0.0, 1.0))
    cash_now = max(0.0, capital_usd - us_now - jp_now - gld_now)
    eff_exp = (2.0 * (us_now + jp_now) + gld_now) / capital_usd if capital_usd > 0 else 0.0
    return {
        "us_now": us_now,
        "us_prev": us_prev,
        "jp_now": jp_now,
        "jp_prev": jp_prev,
        "gld_now": gld_now,
        "gld_prev": gld_prev,
        "cash_now": cash_now,
        "eff_exp": eff_exp,
    }


def _slice_bar(w_frac: float, total: int = 10) -> str:
    """Visual 10-slice tranche bar, e.g. '██████████ 10/10 (100%)'."""
    active = int(round(float(np.clip(w_frac, 0.0, 1.0)) * total))
    bar = ("█" * active) + ("░" * (total - active))
    return f"{bar} {active}/{total} ({active * 10}%)"


def _score_cushion_note(score: float) -> str:
    """Plain-English explanation of where the wave score sits vs. the 0.00 exit line."""
    if score >= 0.50:
        return "BULLISH — Healthy cushion above 0.00 exit line"
    if score > 0.0:
        return "BULLISH (WATCH) — Close to 0.00 exit line"
    if score > -0.50:
        return "BEARISH — Just crossed below 0.00 (stepping out)"
    return "BEARISH — Firmly defensive (stay in cash)"


def _dollar_trade_note(
    now_amt: float,
    prev_amt: float,
    asset_lbl: str,
    sym: str = "$",
    tol: float = 1.0,
    zero_tol: float = 1.0,
) -> str:
    """Unambiguous dollar-denominated action instruction comparing today vs. yesterday."""
    diff = now_amt - prev_amt
    if now_amt <= zero_tol and prev_amt <= zero_tol:
        return f"OUT — Keep {sym}0 in {asset_lbl} (100% Cash)"
    if prev_amt <= zero_tol and now_amt > zero_tol:
        return f"NEW BUY +{sym}{now_amt:,.0f} of {asset_lbl}"
    if now_amt <= zero_tol and prev_amt > zero_tol:
        return f"SELL ALL -{sym}{prev_amt:,.0f} of {asset_lbl} -> Cash"
    if diff > tol:
        return f"BUY +{sym}{diff:,.0f} {asset_lbl} ({sym}{prev_amt:,.0f} -> {sym}{now_amt:,.0f})"
    if diff < -tol:
        return f"SELL -{sym}{abs(diff):,.0f} {asset_lbl} ({sym}{prev_amt:,.0f} -> {sym}{now_amt:,.0f})"
    return f"NO TRADE — Keep {sym}{now_amt:,.0f} in {asset_lbl}"


def _action_tag(w_now: float, w_prev: float, tol: float = 1e-4) -> str:
    diff = w_now - w_prev
    if w_now <= tol and w_prev <= tol:
        return "STAY IN CASH"
    if w_prev <= tol and w_now > tol:
        return f"NEW BUY (+{w_now*100:.1f}%)"
    if w_now <= tol and w_prev > tol:
        return f"FULL EXIT (-{w_prev*100:.1f}%)"
    if diff > tol:
        return f"SCALE IN (+{diff*100:.1f}%)"
    if diff < -tol:
        return f"TRIM / TAKE PROFIT ({diff*100:.1f}%)"
    return "HOLD"


def _phase_regime_label(score: float, vel: float, quad: float) -> str:
    if score > 0 and vel > 0 and quad >= 0:
        return "Early/Accelerating Uptrend (Strong Buy Wave)"
    if score > 0 and vel > 0 and quad < 0:
        return "Maturing Uptrend (Positive Slope, Approaching Crest)"
    if score > 0 and vel <= 0 and quad > 0:
        return "Early Trough Rebound (Phase Turning Up First)"
    if score <= 0 and vel > 0 and quad < 0:
        return "Topping Roll-Over (Phase-Lead Exit Triggered!)"
    if score <= 0 and vel <= 0 and quad < 0:
        return "Active Downtrend (Defensive Cash)"
    return "Late Downtrend / Bottoming Watch (Stay Defensive)"


def evaluate_live_market(
    spec: LiveMarketSpec,
    pool: ProcessPoolExecutor,
    capital_usd: float,
    offline: bool,
    window_size: int = 300,
    n_tranches_eval: int = 21,  # evaluates last 21 closes so both yesterday & today 10d/20d tranches are exact
    index_only: bool = False,
) -> tuple[dict, pd.DataFrame]:
    adj_df, turn_df, fx_rate, src_label = _fetch_market_panel(spec, offline=offline, index_only=index_only)
    capital = capital_usd * fx_rate
    log_df = np.log(adj_df)
    dates = adj_df.index
    latest_date = dates[-1]
    prev_date = dates[-2]

    stocks_all = [c for c in adj_df.columns if c != spec.index_ticker]
    if index_only or len(stocks_all) == 0:
        top20: list[str] = []
    else:
        # Exclude partial final intraday bar volume from 252-day turnover ranking
        turn_hist = turn_df[stocks_all].iloc[:-1] if len(turn_df) > 252 else turn_df[stocks_all]
        top20 = turn_hist.iloc[-252:].mean(axis=0).sort_values(ascending=False).iloc[:20].index.tolist()
    eval_tickers = [spec.index_ticker] + top20

    # Build causal 300-day windows for the trailing `n_tranches_eval` closes [N - n_tranches_eval .. N - 1]
    N = len(adj_df)
    end_indices = list(range(N - n_tranches_eval, N))
    eval_dates = dates[end_indices]
    tasks = []
    task_map = []
    for tk in eval_tickers:
        arr = log_df[tk].values
        for s_i, end_pos in enumerate(end_indices):
            xw = arr[end_pos - window_size + 1 : end_pos + 1]
            seed_det = _deterministic_window_seed(tk, dates[end_pos])
            tasks.append((xw, seed_det))
            task_map.append((tk, s_i))

    results = list(pool.map(_worker_detailed_hht_window, tasks, chunksize=16))

    s10_mat = {tk: np.zeros(n_tranches_eval) for tk in eval_tickers}
    s20_mat = {tk: np.zeros(n_tranches_eval) for tk in eval_tickers}
    vel_latest: dict[str, float] = {}
    quad_latest: dict[str, float] = {}

    for (tk, s_i), (sc10, sc20, v10, qd) in zip(task_map, results):
        s10_mat[tk][s_i] = sc10
        s20_mat[tk][s_i] = sc20
        if s_i == n_tranches_eval - 1:
            vel_latest[tk] = v10
            quad_latest[tk] = qd

    # Index tranche weights: yesterday ([:-1]) vs today ([-10:] / [-20:])
    idx_on_10 = (s10_mat[spec.index_ticker] > 0.0).astype(float)
    idx_on_20 = (s20_mat[spec.index_ticker] > 0.0).astype(float)

    w_idx10_prev = float(np.mean(idx_on_10[-11:-1]))
    w_idx10_now = float(np.mean(idx_on_10[-10:]))
    w_idx20_prev = float(np.mean(idx_on_20[-21:-1]))
    w_idx20_now = float(np.mean(idx_on_20[-20:]))

    # Causal blended index volatility (21d + 63d) for Vol-Target 20% futures sizing
    idx_rets = adj_df[spec.index_ticker].pct_change()
    idx_day_ret_pct = float(idx_rets.iloc[-1] * 100.0) if pd.notna(idx_rets.iloc[-1]) else 0.0
    v21 = idx_rets.rolling(21, min_periods=21).std(ddof=1) * np.sqrt(252.0)
    v63 = idx_rets.rolling(63, min_periods=63).std(ddof=1) * np.sqrt(252.0)
    c_vol_series = (0.55 * v21 + 0.45 * v63).clip(lower=0.10)
    vol_now = float(c_vol_series.iloc[-1])
    vol_prev = float(c_vol_series.iloc[-2])

    # Load exact historical causal H=10 duty cycle from cached 5Y study (fallback 0.36)
    duty_ref = _load_historical_duty_cycle(spec, default=0.36)
    vt20_now = float(np.clip(w_idx10_now * (0.20 / (vol_now * np.sqrt(duty_ref))), 0.0, 2.5))
    vt20_prev = float(np.clip(w_idx10_prev * (0.20 / (vol_prev * np.sqrt(duty_ref))), 0.0, 2.5))
    f2x_now = 2.0 * w_idx10_now
    f2x_prev = 2.0 * w_idx10_prev

    # Dynamic Top-20 Aligned Stock Sleeve (Dual-Lock: Index > 0 AND Stock > 0, each sleeve max 5%)
    stock_rows = []
    for rank_i, tk in enumerate(top20, start=1):
        st_on_10 = (idx_on_10 > 0.0) & (s10_mat[tk] > 0.0)
        w_st_prev = float(np.mean(st_on_10[-11:-1])) * (1.0 / 20.0)
        w_st_now = float(np.mean(st_on_10[-10:])) * (1.0 / 20.0)
        px = float(adj_df[tk].iloc[-1])
        alloc_amt = capital * w_st_now
        est_shares = alloc_amt / px if px > 0 else 0.0
        stock_rows.append({
            "market": spec.slug,
            "liq_rank": rank_i,
            "ticker": tk,
            "last_close": round(px, 2),
            "hht_score_h10": round(float(s10_mat[tk][-1]), 4),
            "trend_vel_10d": round(float(vel_latest[tk]), 4),
            "hilbert_quad": round(float(quad_latest[tk]), 4),
            "stock_trend_up": bool(s10_mat[tk][-1] > 0.0),
            "aligned_today": bool(st_on_10[-1]),
            "active_tranches_10": int(round(float(np.mean(st_on_10[-10:])) * 10)),
            "prev_weight_pct": round(w_st_prev * 100.0, 2),
            "target_weight_pct": round(w_st_now * 100.0, 2),
            "delta_weight_pct": round((w_st_now - w_st_prev) * 100.0, 2),
            "action": _action_tag(w_st_now, w_st_prev, tol=1e-4),
            "target_amount": round(alloc_amt, 2),
            "est_shares": round(est_shares, 2),
        })

    st_df = pd.DataFrame(stock_rows)
    if st_df.empty:
        tot_st_now = 0.0
        tot_st_prev = 0.0
    else:
        tot_st_now = float(st_df["target_weight_pct"].sum()) / 100.0
        tot_st_prev = float(st_df["prev_weight_pct"].sum()) / 100.0

    idx_score10 = float(s10_mat[spec.index_ticker][-1])
    idx_score20 = float(s20_mat[spec.index_ticker][-1])
    idx_vel = vel_latest[spec.index_ticker]
    idx_quad = quad_latest[spec.index_ticker]

    meta = {
        "spec": spec,
        "index_only": index_only,
        "local_capital": capital,
        "fx_rate": fx_rate,
        "data_source": src_label,
        "intraday_note": _intraday_bar_status(spec.slug, str(latest_date.date()), src_label),
        "latest_date": str(latest_date.date()),
        "prev_date": str(prev_date.date()),
        "index_close": float(adj_df[spec.index_ticker].iloc[-1]),
        "idx_day_ret_pct": idx_day_ret_pct,
        "idx_score_h10": idx_score10,
        "idx_score_h20": idx_score20,
        "idx_vel_10d": idx_vel,
        "idx_quad": idx_quad,
        "regime_label": _phase_regime_label(idx_score10, idx_vel, idx_quad),
        "causal_vol_pct": vol_now * 100.0,
        "cvol_now": vol_now,
        "cvol_prev": vol_prev,
        "idx_on_10_series": pd.Series(idx_on_10, index=eval_dates),
        "unlev_h10_prev_pct": w_idx10_prev * 100.0,
        "unlev_h10_now_pct": w_idx10_now * 100.0,
        "unlev_h10_action": _action_tag(w_idx10_now, w_idx10_prev),
        "unlev_h20_prev_pct": w_idx20_prev * 100.0,
        "unlev_h20_now_pct": w_idx20_now * 100.0,
        "unlev_h20_action": _action_tag(w_idx20_now, w_idx20_prev),
        "vt20_prev_pct": vt20_prev * 100.0,
        "vt20_now_pct": vt20_now * 100.0,
        "vt20_action": _action_tag(vt20_now, vt20_prev),
        "f2x_prev_pct": f2x_prev * 100.0,
        "f2x_now_pct": f2x_now * 100.0,
        "f2x_action": _action_tag(f2x_now, f2x_prev),
        "top20_total_prev_pct": tot_st_prev * 100.0,
        "top20_total_now_pct": tot_st_now * 100.0,
        "top20_cash_now_pct": max(0.0, 100.0 - tot_st_now * 100.0),
    }
    return meta, st_df


def _market_etf_tickers(slug: str) -> tuple[str, str, str]:
    """Return (2x_etf, 1x_etf, cash_etf) display labels for each market slug."""
    if slug == "sp500":
        return "SSO", "SPY/VOO", "SGOV"
    if slug == "nikkei225":
        return "EZJ", "DXJ/1321.T", "SGOV"
    return "2x DAX", "EXS1.DE", "XEON.DE"


def format_report_and_print(
    summaries: list[tuple[dict, pd.DataFrame]],
    capital_usd: float,
    out_dir: Path,
    gold_overlay: dict | None = None,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    ts_now = datetime.now().strftime("%Y-%m-%d %H:%M")

    md_lines = [
        "# Daily HHT Trading Sheet",
        f"**Generated**: `{ts_now}` | **Account Size**: `${capital_usd:,.0f} USD`",
        "",
        "> **How to Read This Sheet (10-Second Guide)**",
        "> - Pick **ONE portfolio row** in **Section 2** below and stick to it. The **USD Dollar** columns already total `${0:,.0f}` across your ETFs and T-Bills (`SGOV`).".format(capital_usd),
        "> - **`NO TRADE — Keep $X`** means **stay invested** at `$X`. **`OUT`** or **`SELL ALL`** means **move to cash (`SGOV`)**.",
        "",
    ]

    print("=" * 100)
    print(f"  DAILY HHT TRADING SHEET  |  Generated: {ts_now}  |  Account Size: ${capital_usd:,.0f} USD")
    print("=" * 100)

    # -------------------------------------------------------------------------
    # SECTION 1: MARKET SIGNAL SCOREBOARD (AT A GLANCE)
    # -------------------------------------------------------------------------
    md_lines.extend([
        "---",
        "## 1. Market Signal Scoreboard (At a Glance)",
        "| Market | Latest Close (1-Day Move) | Data As Of | Signal Status | Active 10-Day Slices | Wave Score (`Exit <= 0.00`) | Plain-English Reading |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ])
    print("\n[1. MARKET SIGNAL SCOREBOARD]")
    print("-" * 100)
    print(f"  {'Market':<20} | {'Close (1d %)':>19} | {'As Of':>10} | {'Status':>8} | {'Active 10d Slices':<24} | {'Score':>7} | {'Reading'}")
    print("-" * 100)

    market_records: list[dict] = []
    portfolio_records: list[dict] = []

    for meta, _ in summaries:
        spec: LiveMarketSpec = meta["spec"]
        score = meta["idx_score_h10"]
        status_str = "IN (ON)" if score > 0 else "CASH (OFF)"
        slices_active = int(round(meta["unlev_h10_now_pct"] / 10.0))
        slice_str = _slice_bar(meta["unlev_h10_now_pct"] / 100.0)
        cushion = _score_cushion_note(score)
        close_str = f"{meta['index_close']:,.2f} ({meta['idx_day_ret_pct']:+.2f}%)"
        print(
            f"  {spec.name:<20} | {close_str:>19} | {meta['latest_date']:>10} | "
            f"{status_str:>8} | {slice_str:<24} | {score:+7.3f} | {cushion}"
        )
        md_lines.append(
            f"| **{spec.name}** (`{spec.index_ticker}`) | `{close_str} {spec.ccy}` | `{meta['latest_date']}` | "
            f"**{status_str}** | `{slice_str}` | `{score:+.3f}` | {cushion} |"
        )
        market_records.append({
            "slug": spec.slug,
            "name": spec.name,
            "index_ticker": spec.index_ticker,
            "ccy": spec.ccy,
            "ccy_symbol": spec.ccy_symbol,
            "latest_date": meta["latest_date"],
            "index_close": round(float(meta["index_close"]), 2),
            "idx_day_ret_pct": round(float(meta["idx_day_ret_pct"]), 2),
            "idx_score_h10": round(float(score), 3),
            "idx_vel_10d": round(float(meta["idx_vel_10d"]), 2),
            "idx_quad": round(float(meta["idx_quad"]), 2),
            "causal_vol_pct": round(float(meta["causal_vol_pct"]), 1),
            "slices_active_10": slices_active,
            "slice_bar": slice_str,
            "status": status_str,
            "reading": cushion,
            "unlev_h10_prev_pct": round(float(meta["unlev_h10_prev_pct"]), 1),
            "unlev_h10_now_pct": round(float(meta["unlev_h10_now_pct"]), 1),
            "unlev_h20_now_pct": round(float(meta["unlev_h20_now_pct"]), 1),
            "unlev_h20_action": meta["unlev_h20_action"],
            "vt20_prev_pct": round(float(meta["vt20_prev_pct"]), 1),
            "vt20_now_pct": round(float(meta["vt20_now_pct"]), 1),
            "f2x_now_pct": round(float(meta["f2x_now_pct"]), 1),
            "data_source": meta["data_source"],
            "intraday_note": meta.get("intraday_note"),
        })
    intraday_notes = [f"{m['spec'].name}: {m['intraday_note']}" for m, _ in summaries if m.get("intraday_note")]
    if gold_overlay is not None:
        g_sma_status = "ABOVE" if gold_overlay["above_sma200_now"] else "BELOW"
        g_sma_slices = int(round(gold_overlay["sma20_now"] * 20.0))
        g_line = (
            f"Gold (GLD, {gold_overlay['latest_date']}): ${gold_overlay['close']:,.2f} ({gold_overlay['day_ret_pct']:+.2f}%) | "
            f"Vol {gold_overlay['causal_vol_pct']:.1f}% | VolMgr15% Sweep={gold_overlay['vm15_now']*100:.1f}% | "
            f"SMA-200 (${gold_overlay['sma200_px_now']:,.2f}): {g_sma_status} ({g_sma_slices}/20 = {gold_overlay['sma20_now']*100:.0f}%)"
        )
        print("  " + g_line)
        md_lines.append(
            f"> **Gold Cash-Sweep Overlay (`GLD`, `{gold_overlay['latest_date']}`)**: "
            f"`${gold_overlay['close']:,.2f}` (`{gold_overlay['day_ret_pct']:+.2f}%`) | "
            f"Vol `{gold_overlay['causal_vol_pct']:.1f}%` | **VolMgr 15% Sweep**: `{gold_overlay['vm15_now']*100:.1f}%` of idle cash | "
            f"`SMA-200` (`${gold_overlay['sma200_px_now']:,.2f}`): **{g_sma_status}** (`{g_sma_slices}/20 = {gold_overlay['sma20_now']*100:.0f}%`)."
        )
    if intraday_notes:
        print("  [Session Timing] " + " | ".join(intraday_notes))
        md_lines.append("> **Session Timing Note**: " + " | ".join(intraday_notes))
    md_lines.append("")

    # -------------------------------------------------------------------------
    # SECTION 2: $X USD ETF PORTFOLIO MENU (PICK ONE ROW TO FOLLOW)
    # -------------------------------------------------------------------------
    meta_by_slug = {m["spec"].slug: m for m, _ in summaries}
    md_lines.extend([
        "---",
        f"## 2. Your `${capital_usd:,.0f} USD` ETF Portfolio Menu *(Pick ONE Row to Follow)*",
    ])
    print(f"\n[2. YOUR ${capital_usd:,.0f} USD ETF PORTFOLIO MENU — PICK ONE ROW TO FOLLOW]")
    print("-" * 100)

    if "sp500" in meta_by_slug and "nikkei225" in meta_by_slug:
        msp = meta_by_slug["sp500"]
        mnk = meta_by_slug["nikkei225"]
        sp_now = msp["unlev_h10_now_pct"] / 100.0
        sp_prev = msp["unlev_h10_prev_pct"] / 100.0
        nk_now = mnk["unlev_h10_now_pct"] / 100.0
        nk_prev = mnk["unlev_h10_prev_pct"] / 100.0

        # Pooled 10-Slot Queue aligned on sorted union calendar (preserves closed Tokyo signal before NYSE open)
        q_sp_now, q_sp_prev, q_nk_now, q_nk_prev = _compute_pooled_queue_weights(
            msp["idx_on_10_series"], mnk["idx_on_10_series"]
        )
        zero_tol = max(1.0, capital_usd * 0.001)
        discrete_tol = max(1.0, capital_usd * 0.005)
        vol_tol = max(1.0, capital_usd * 0.025)

        if gold_overlay is None:
            try:
                gold_overlay = _fetch_gold_overlay(offline=True)
            except Exception:
                gold_overlay = {
                    "vm15_now": 0.0,
                    "vm15_prev": 0.0,
                    "sma20_now": 0.0,
                    "sma20_prev": 0.0,
                    "cvol_now": 0.20,
                    "cvol_prev": 0.20,
                    "causal_vol_pct": 20.0,
                }

        vol_sp_now = float(msp.get("cvol_now", msp["causal_vol_pct"] / 100.0))
        vol_sp_prev = float(msp.get("cvol_prev", vol_sp_now))
        vol_nk_now = float(mnk.get("cvol_now", mnk["causal_vol_pct"] / 100.0))
        vol_nk_prev = float(mnk.get("cvol_prev", vol_nk_now))
        vol_g_now = float(gold_overlay.get("cvol_now", float(gold_overlay.get("causal_vol_pct", 20.0)) / 100.0))
        vol_g_prev = float(gold_overlay.get("cvol_prev", vol_g_now))

        # 1. Best Overall — 50/50 + GLD Sweep (VolMgr 15%)
        t1 = _compute_gold_cash_sweep_allocations(
            capital_usd, sp_now, sp_prev, nk_now, nk_prev, gold_overlay["vm15_now"], gold_overlay["vm15_prev"]
        )
        t1_act = (
            _dollar_trade_note(t1["us_now"], t1["us_prev"], "SSO", tol=discrete_tol, zero_tol=zero_tol)
            + " | "
            + _dollar_trade_note(t1["jp_now"], t1["jp_prev"], "EZJ", tol=discrete_tol, zero_tol=zero_tol)
            + " | "
            + _dollar_trade_note(t1["gld_now"], t1["gld_prev"], "GLD", tol=vol_tol, zero_tol=zero_tol)
        )

        # 2. Best Aggressive — Pooled Queue + GLD Sweep (SMA-200)
        t2 = _compute_pooled_gold_sweep_allocations(
            capital_usd, q_sp_now, q_sp_prev, q_nk_now, q_nk_prev, gold_overlay["sma20_now"], gold_overlay["sma20_prev"]
        )
        t2_act = (
            _dollar_trade_note(t2["us_now"], t2["us_prev"], "SSO", tol=discrete_tol, zero_tol=zero_tol)
            + " | "
            + _dollar_trade_note(t2["jp_now"], t2["jp_prev"], "EZJ", tol=discrete_tol, zero_tol=zero_tol)
            + " | "
            + _dollar_trade_note(t2["gld_now"], t2["gld_prev"], "GLD", tol=discrete_tol, zero_tol=zero_tol)
        )

        # 3. Best Defensive — InvVol Parity + GLD (VolMgr 15%)
        t3 = _compute_invvol_gold_allocations(
            capital_usd,
            sp_now, sp_prev,
            nk_now, nk_prev,
            gold_overlay["vm15_now"], gold_overlay["vm15_prev"],
            vol_sp_now, vol_sp_prev,
            vol_nk_now, vol_nk_prev,
            vol_g_now, vol_g_prev,
        )
        t3_act = (
            _dollar_trade_note(t3["us_now"], t3["us_prev"], "SSO", tol=vol_tol, zero_tol=zero_tol)
            + " | "
            + _dollar_trade_note(t3["jp_now"], t3["jp_prev"], "EZJ", tol=vol_tol, zero_tol=zero_tol)
            + " | "
            + _dollar_trade_note(t3["gld_now"], t3["gld_prev"], "GLD", tol=vol_tol, zero_tol=zero_tol)
        )

        menu_rows: list[tuple[str, str, str, str, str, str, str]] = [
            (
                "1. Best Overall — 50/50 + GLD Sweep (VolMgr 15%)",
                f"${t1['us_now']:,.0f} SSO",
                f"${t1['jp_now']:,.0f} EZJ",
                f"${t1['gld_now']:,.0f} GLD",
                f"${t1['cash_now']:,.0f} SGOV",
                f"{t1['eff_exp']:.2f}x",
                t1_act,
            ),
            (
                "2. Best Aggressive — Pooled Queue + GLD Sweep (SMA-200)",
                f"${t2['us_now']:,.0f} SSO",
                f"${t2['jp_now']:,.0f} EZJ",
                f"${t2['gld_now']:,.0f} GLD",
                f"${t2['cash_now']:,.0f} SGOV",
                f"{t2['eff_exp']:.2f}x",
                t2_act,
            ),
            (
                "3. Best Defensive — InvVol Parity + GLD (VolMgr 15%)",
                f"${t3['us_now']:,.0f} SSO",
                f"${t3['jp_now']:,.0f} EZJ",
                f"${t3['gld_now']:,.0f} GLD",
                f"${t3['cash_now']:,.0f} SGOV",
                f"{t3['eff_exp']:.2f}x",
                t3_act,
            ),
        ]

        print(f"  {'Portfolio Option':<58} | {'US ETF':>10} | {'Japan ETF':>10} | {'Gold ETF':>10} | {'T-Bills':>11} | {'Exposure':>8} | {'What to Trade Today (vs. Yesterday)'}")
        print("-" * 120)
        for nm, us_s, jp_s, gl_s, tb_s, ex_s, act_s in menu_rows:
            print(f"  {nm:<58} | {us_s:>10} | {jp_s:>10} | {gl_s:>10} | {tb_s:>11} | {ex_s:>8} | {act_s}")

        md_lines.extend([
            "| Portfolio Option | US ETF (`SSO`) | Japan ETF (`EZJ`) | Gold ETF (`GLD`) | Cash (`SGOV` T-Bills) | Effective Exposure | What to Trade Today (vs. Yesterday) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
        ])
        for nm, us_s, jp_s, gl_s, tb_s, ex_s, act_s in menu_rows:
            us_md = f"**`{us_s}`**" if us_s != "—" else "—"
            jp_md = f"**`{jp_s}`**" if jp_s != "—" else "—"
            gl_md = f"**`{gl_s}`**" if gl_s != "—" else "—"
            act_md = " \\| ".join(f"`{part}`" for part in act_s.split(" | "))
            md_lines.append(f"| **{nm}** | {us_md} | {jp_md} | {gl_md} | **`{tb_s}`** | `{ex_s}` | {act_md} |")
            portfolio_records.append({
                "name": nm,
                "us_etf": us_s,
                "jp_etf": jp_s,
                "gold_etf": gl_s,
                "cash_etf": tb_s,
                "exposure": ex_s,
                "action": act_s,
            })
        md_lines.append("")
        has_trade_today = any(("BUY" in opt["action"] or "SELL" in opt["action"]) for opt in portfolio_records)
    else:
        print(f"  {'Portfolio Option':<44} | {'Market ETF':>15} | {'Cash ETF':>15} | {'Exposure':>8} | {'What to Trade Today (vs. Yesterday)'}")
        print("-" * 100)
        md_lines.extend([
            "| Portfolio Option | Market ETF | Cash ETF | Effective Exposure | What to Trade Today (vs. Yesterday) |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ])
        for meta, _ in summaries:
            spec = meta["spec"]
            sym = spec.ccy_symbol
            cap = meta["local_capital"]
            etf_2x, etf_1x, etf_cash = _market_etf_tickers(spec.slug)
            w10_n, w10_p = meta["unlev_h10_now_pct"] / 100.0, meta["unlev_h10_prev_pct"] / 100.0
            vt_frac_n = min(1.0, (meta["vt20_now_pct"] / 100.0) / 2.0)
            vt_frac_p = min(1.0, (meta["vt20_prev_pct"] / 100.0) / 2.0)
            single_rows = [
                (f"{spec.name} — Vol-Adjusted 2x", cap * vt_frac_n, cap * vt_frac_p, etf_2x, 2.0 * vt_frac_n, max(1.0, cap * 0.025)),
                (f"{spec.name} — Fixed 2x", cap * w10_n, cap * w10_p, etf_2x, 2.0 * w10_n, max(1.0, cap * 0.005)),
                (f"{spec.name} — Unlevered 1x", cap * w10_n, cap * w10_p, etf_1x, 1.0 * w10_n, max(1.0, cap * 0.005)),
            ]
            zero_tol_loc = max(1.0, cap * 0.001)
            for nm, now_a, prev_a, tk_etf, ex_x, row_tol in single_rows:
                cash_a = max(0.0, cap - now_a)
                act_s = _dollar_trade_note(now_a, prev_a, tk_etf, sym=sym, tol=row_tol, zero_tol=zero_tol_loc)
                m_str = f"{sym}{now_a:,.0f} {tk_etf}"
                c_str = f"{sym}{cash_a:,.0f} {etf_cash}"
                print(f"  {nm:<44} | {m_str:>15} | {c_str:>15} | {ex_x:>7.2f}x | {act_s}")
                md_lines.append(f"| **{nm}** | **`{m_str}`** | **`{c_str}`** | `{ex_x:.2f}x` | `{act_s}` |")
                portfolio_records.append({
                    "name": nm,
                    "us_etf": m_str if spec.slug == "sp500" else "—",
                    "jp_etf": m_str if spec.slug == "nikkei225" else "—",
                    "gold_etf": "—",
                    "cash_etf": c_str,
                    "exposure": f"{ex_x:.2f}x",
                    "action": act_s,
                })
        md_lines.append("")
        has_trade_today = any(("BUY" in opt["action"] or "SELL" in opt["action"]) for opt in portfolio_records)

    # -------------------------------------------------------------------------
    # SECTION 3: WHY IS THE MODEL BULLISH OR BEARISH TODAY? (WAVE BREAKDOWN)
    # -------------------------------------------------------------------------
    md_lines.extend([
        "---",
        "## 3. Why Is the Model Bullish or Bearish Today? *(Wave Math Breakdown)*",
        "| Market | 10-Day Trend Slope | Hilbert Cycle Force | Total Wave Score (`Slope + Cycle`) | Exit Threshold | Annualized Volatility | Slower 20-Day Mode `[H=20]` |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    print("\n[3. WAVE MATH BREAKDOWN (WHY IT SAYS BUY / HOLD / EXIT)]")
    print("-" * 100)
    for meta, _ in summaries:
        spec = meta["spec"]
        slope = meta["idx_vel_10d"]
        quad = meta["idx_quad"]
        score = meta["idx_score_h10"]
        h20_str = f"{meta['unlev_h20_now_pct']:.0f}% ({meta['unlev_h20_action']})"
        print(
            f"  {spec.name:<18} | Slope={slope:+.2f} + Cycle={quad:+.2f} = Score {score:+.3f} "
            f"| Exit if <= 0.00 | Vol={meta['causal_vol_pct']:.1f}% | [H=20]: {h20_str}"
        )
        print(f"    -> State: {meta['regime_label']} | Tier: {spec.edge_tier}")
        md_lines.append(
            f"| **{spec.name}** | `{slope:+.2f}` | `{quad:+.2f}` | **`{score:+.3f}`** | `<= 0.00` | `{meta['causal_vol_pct']:.1f}%` | `{h20_str}` |"
        )
    md_lines.extend([
        "",
        "> **How exits trigger**: If a drop pushes **`Total Wave Score <= 0.00`**, the model stops entering new daily slices and automatically rotates **`10%` per day** out of equities into `SGOV` T-bills until either the wave recovers or exposure reaches `0%`.",
        "",
    ])

    # -------------------------------------------------------------------------
    # SECTION 4: OPTIONAL — INDIVIDUAL TOP-20 STOCK SIGNALS & FUTURES REFERENCE
    # -------------------------------------------------------------------------
    non_empty_dfs = [df for _, df in summaries if not df.empty]
    if non_empty_dfs:
        md_lines.extend([
            "---",
            "## 4. Optional: Individual Top-20 Liquid Stocks & Institutional Futures",
        ])
        for meta, st_df in summaries:
            if st_df.empty:
                continue
            spec = meta["spec"]
            sym = spec.ccy_symbol
            capital = meta["local_capital"]

            # Sort active/exiting stocks cleanly: Today's trades first, then HOLDs by target weight desc
            active_df = st_df[(st_df["target_weight_pct"] > 0.01) | (st_df["prev_weight_pct"] > 0.01)].copy()
            active_df["_is_trade"] = (active_df["action"] != "HOLD").astype(int)
            active_df = active_df.sort_values(["_is_trade", "target_weight_pct", "liq_rank"], ascending=[False, False, True])
            cash_df = st_df[(st_df["target_weight_pct"] <= 0.01) & (st_df["prev_weight_pct"] <= 0.01)].copy()

            print(f"\n[4. {spec.name.upper()} — TOP-20 STOCK BASKET ({meta['top20_total_now_pct']:.1f}% Invested, {meta['top20_cash_now_pct']:.1f}% Cash) & FUTURES]")
            print(
                f"  Futures Reference ({spec.futures_proxy}): Vol-Target 20% = {meta['vt20_now_pct']:.1f}% ({sym}{capital*meta['vt20_now_pct']/100:,.0f}) | "
                f"Fixed 2.0x = {meta['f2x_now_pct']:.1f}% ({sym}{capital*meta['f2x_now_pct']/100:,.0f})"
            )
            if len(active_df) > 0:
                print(f"  -> Active / Changing Stocks ({len(active_df)} of 20):")
                print(f"     {'Ticker':<8} {'Close':>9} {'Score':>7} {'Slices':>7} {'Prev%':>6} {'Target%':>7} {'Amount':>10} {'Shares':>8}  {'Action'}")
                for _, r in active_df.iterrows():
                    print(
                        f"     {r['ticker']:<8} {r['last_close']:9.2f} {r['hht_score_h10']:+7.2f} "
                        f"{int(r['active_tranches_10']):>4d}/10 {r['prev_weight_pct']:5.1f}% {r['target_weight_pct']:6.1f}% "
                        f"{sym}{r['target_amount']:8,.0f} {r['est_shares']:8.2f}  {r['action']}"
                    )
            if len(cash_df) > 0:
                cash_list = ", ".join(f"{r['ticker']} ({r['hht_score_h10']:+.2f})" for _, r in cash_df.iterrows())
                print(f"  -> Staying in Cash (0/10 slices, Score <= 0): {cash_list}")

            md_lines.extend([
                f"### {spec.name} (`{spec.index_ticker}`) — Top-20 Basket (`{meta['top20_total_now_pct']:.1f}%` Stocks / `{meta['top20_cash_now_pct']:.1f}%` Cash)",
                f"- **Institutional Futures Reference (`{spec.futures_proxy}`)**: Vol-Target `20%` = **`{meta['vt20_now_pct']:.1f}%`** (`{sym}{capital*meta['vt20_now_pct']/100:,.0f}` notional, {meta['vt20_action']}) | Fixed `2.0x` = **`{meta['f2x_now_pct']:.1f}%`** (`{sym}{capital*meta['f2x_now_pct']/100:,.0f}` notional, {meta['f2x_action']}).",
                "",
            ])
            if len(active_df) == 0:
                md_lines.append(f"- **Active Stock Positions**: None today (`100%` in `{spec.cash_proxy}`).")
            else:
                md_lines.extend([
                    "| Ticker | Close | Wave Score | Slices | Yesterday | Today Target | Target Amt | Est. Shares | Action |",
                    "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
                ])
                for _, r in active_df.iterrows():
                    act_fmt = "**NO TRADE — KEEP**" if r["action"] == "HOLD" else f"**{r['action']}**"
                    md_lines.append(
                        f"| `{r['ticker']}` | `{r['last_close']:,.2f}` | `{r['hht_score_h10']:+.2f}` | `{int(r['active_tranches_10'])}/10` | "
                        f"`{r['prev_weight_pct']:.1f}%` | **`{r['target_weight_pct']:.1f}%`** | `{sym}{r['target_amount']:,.0f}` | `{r['est_shares']:.2f}` | {act_fmt} |"
                    )
            if len(cash_df) > 0:
                cash_md = ", ".join(f"`{r['ticker']}` (`{r['hht_score_h10']:+.2f}`)" for _, r in cash_df.iterrows())
                md_lines.append(f"\n**Staying in Cash (`0/10` slices, `Score <= 0`)**: {cash_md}")
            md_lines.append("")
    else:
        md_lines.extend([
            "---",
            "## 4. Institutional Futures Reference *(Index-Only Mode)*",
        ])
        print("\n[4. INSTITUTIONAL FUTURES REFERENCE (INDEX-ONLY MODE)]")
        for meta, _ in summaries:
            spec = meta["spec"]
            sym = spec.ccy_symbol
            capital = meta["local_capital"]
            print(
                f"  {spec.name:<18} ({spec.futures_proxy}): Vol-Target 20% = {meta['vt20_now_pct']:.1f}% ({sym}{capital*meta['vt20_now_pct']/100:,.0f}, {meta['vt20_action']}) | "
                f"Fixed 2.0x = {meta['f2x_now_pct']:.1f}% ({sym}{capital*meta['f2x_now_pct']/100:,.0f}, {meta['f2x_action']})"
            )
            md_lines.append(
                f"- **{spec.name} (`{spec.futures_proxy}`)**: Vol-Target `20%` = **`{meta['vt20_now_pct']:.1f}%`** (`{sym}{capital*meta['vt20_now_pct']/100:,.0f}` notional, {meta['vt20_action']}) | Fixed `2.0x` = **`{meta['f2x_now_pct']:.1f}%`** (`{sym}{capital*meta['f2x_now_pct']/100:,.0f}` notional, {meta['f2x_action']})."
            )
        md_lines.append("")

    summary_payload = {
        "generated_at": ts_now,
        "capital_usd": float(capital_usd),
        "index_only": bool(all(m.get("index_only", False) for m, _ in summaries)),
        "has_trade_today": bool(has_trade_today),
        "gold_overlay": gold_overlay,
        "markets": market_records,
        "portfolio_options": portfolio_records,
    }

    md_path = out_dir / "latest_recommendations.md"
    json_path = out_dir / "latest_summary.json"
    csv_path = out_dir / "latest_stock_signals.csv"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    json_path.write_text(json.dumps(summary_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    if non_empty_dfs:
        pd.concat(non_empty_dfs, ignore_index=True).to_csv(csv_path, index=False)
    print("\n" + "=" * 100)
    print(f"  Saved Trading Sheet  : {md_path}")
    print(f"  Saved JSON Summary   : {json_path}")
    if non_empty_dfs:
        print(f"  Saved Full CSV Table : {csv_path}")
    print("=" * 100)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate live daily HHT multi-day trading recommendations.")
    parser.add_argument(
        "--markets",
        nargs="+",
        default=["sp500", "nikkei225"],
        choices=["sp500", "nikkei225", "dax40", "all"],
        help="Markets to evaluate (default: sp500 nikkei225, the two statistically validated markets).",
    )
    parser.add_argument(
        "--capital",
        type=float,
        default=1000.0,
        help="Portfolio capital in USD used to compute currency allocations & share counts (default: 1,000).",
    )
    parser.add_argument(
        "--index-only",
        action="store_true",
        help="Compute only headline index ETF signals (20x faster, skips Top-20 individual stock tables; ideal for daily ETF trading & cloud alerts).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Use saved local CSV datasets without attempting a live Yahoo Finance download.",
    )
    args = parser.parse_args()

    selected = ["sp500", "nikkei225", "dax40"] if "all" in args.markets else args.markets
    summaries = []
    with ProcessPoolExecutor(max_workers=6) as pool:
        for m_key in selected:
            summaries.append(
                evaluate_live_market(
                    MARKETS[m_key],
                    pool=pool,
                    capital_usd=args.capital,
                    offline=args.offline,
                    index_only=args.index_only,
                )
            )

    gold_overlay = _fetch_gold_overlay(offline=args.offline) if ("sp500" in selected and "nikkei225" in selected) else None
    format_report_and_print(summaries, capital_usd=args.capital, out_dir=ROOT / "results" / "live", gold_overlay=gold_overlay)


if __name__ == "__main__":
    main()
