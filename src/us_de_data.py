"""
Download and align historical market datasets (2018-01-01 onward) for:
  1. United States: S&P 500 (^GSPC) + 32 continuous NYSE/NASDAQ blue-chip constituents + 13w US T-Bill (^IRX)
  2. Germany: DAX Performance Index (^GDAXI) + 32 continuous XETRA (*.DE) constituents + USDEUR (EUR=X)
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import yfinance as yf

SP500_INDEX = "^GSPC"
SP500_CANDIDATES = [
    "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "BRK-B", "JPM",
    "LLY", "V", "XOM", "UNH", "MA", "COST", "HD", "PG",
    "JNJ", "AVGO", "WMT", "NFLX", "BAC", "CRM", "CVX", "MRK",
    "AMD", "KO", "PEP", "ADBE", "TMO", "CSCO", "MCD", "LIN",
    "ABT", "ORCL",
]

DAX_INDEX = "^GDAXI"
DAX_CANDIDATES = [
    "SAP.DE", "SIE.DE", "ALV.DE", "DTE.DE", "MUV2.DE", "AIR.DE", "MBG.DE", "BMW.DE",
    "VOW3.DE", "BAS.DE", "BAYN.DE", "IFX.DE", "ADS.DE", "DHL.DE", "DBK.DE", "DB1.DE",
    "EOAN.DE", "RWE.DE", "MRK.DE", "HEN3.DE", "BEI.DE", "FRE.DE", "FME.DE", "HEI.DE",
    "MTX.DE", "VNA.DE", "SY1.DE", "CON.DE", "CBK.DE", "ZAL.DE", "RHM.DE", "SRT3.DE",
    "HNR1.DE", "LEG.DE", "G1A.DE", "QIA.DE",
]


def _download_market_panel(
    index_tk: str,
    candidates: list[str],
    target_stocks: int = 32,
    start_date: str = "2018-01-01",
) -> tuple[pd.DataFrame, pd.DataFrame]:
    all_tks = [index_tk] + candidates
    print(f"Downloading {index_tk} + {len(candidates)} candidates from Yahoo Finance...")
    raw = yf.download(
        all_tks,
        start=start_date,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    idx_df = raw[index_tk].copy()
    idx_col = "Adj Close" if "Adj Close" in idx_df.columns else "Close"
    idx_s = idx_df[idx_col].dropna()
    idx_s.index = pd.to_datetime(idx_s.index).tz_localize(None)
    cal = idx_s[idx_s > 0].index

    adj_d: dict[str, pd.Series] = {index_tk: idx_s.loc[cal]}
    close_s = idx_df["Close"].copy()
    close_s.index = pd.to_datetime(close_s.index).tz_localize(None)
    vol_s = idx_df["Volume"].copy()
    vol_s.index = pd.to_datetime(vol_s.index).tz_localize(None)
    close_d: dict[str, pd.Series] = {index_tk: close_s.reindex(cal).ffill()}
    vol_d: dict[str, pd.Series] = {index_tk: vol_s.reindex(cal).fillna(0.0)}

    kept = 0
    for tk in candidates:
        if kept >= target_stocks:
            break
        if tk not in raw.columns.get_level_values(0):
            continue
        df = raw[tk].copy()
        if df.empty:
            continue
        df.index = pd.to_datetime(df.index).tz_localize(None)
        pcol = "Adj Close" if "Adj Close" in df.columns else "Close"
        sa = df[pcol].reindex(cal)
        if sa.notna().mean() >= 0.97 and sa.iloc[:60].notna().any() and (sa.dropna() > 0).all():
            adj_d[tk] = sa.ffill().bfill()
            close_d[tk] = df["Close"].reindex(cal).ffill().bfill()
            vol_d[tk] = df["Volume"].reindex(cal).ffill().fillna(0.0)
            kept += 1
        else:
            print(f"  [Skip] {tk}: valid coverage = {sa.notna().mean():.1%}")

    adj_df = pd.DataFrame(adj_d, index=cal)
    turn_df = pd.DataFrame(close_d, index=cal) * pd.DataFrame(vol_d, index=cal)
    return adj_df, turn_df


def fetch_us_and_de_datasets(root_dir: str | Path = ".") -> None:
    root = Path(root_dir)
    sp_dir = root / "data" / "sp500"
    de_dir = root / "data" / "dax40"
    rates_dir = root / "data" / "rates"
    sp_dir.mkdir(parents=True, exist_ok=True)
    de_dir.mkdir(parents=True, exist_ok=True)
    rates_dir.mkdir(parents=True, exist_ok=True)

    # 1. United States (S&P 500)
    sp_adj, sp_turn = _download_market_panel(SP500_INDEX, SP500_CANDIDATES, target_stocks=32, start_date="2018-01-01")
    sp_adj.to_csv(sp_dir / "sp500_adj_close_usd.csv")
    sp_turn.to_csv(sp_dir / "sp500_turnover_usd.csv")
    print(
        f"Saved S&P 500 ({SP500_INDEX}) + {sp_adj.shape[1] - 1} US stocks over {len(sp_adj)} days "
        f"({sp_adj.index[0].date()} -> {sp_adj.index[-1].date()}): "
        f"{sp_adj[SP500_INDEX].iloc[0]:,.1f} -> {sp_adj[SP500_INDEX].iloc[-1]:,.1f}"
    )

    # Refresh 13-week US T-Bill (^IRX)
    irx = yf.download("^IRX", start="2018-01-01", auto_adjust=False, progress=False)["Close"]
    if isinstance(irx, pd.DataFrame):
        irx = irx.iloc[:, 0]
    irx = irx.dropna()
    irx.index = pd.to_datetime(irx.index).tz_localize(None)
    irx.name = "tbill_13w_pct"
    irx.to_csv(rates_dir / "us_tbill_13w.csv")

    # 2. Germany (DAX 40 / XETRA)
    de_adj, de_turn = _download_market_panel(DAX_INDEX, DAX_CANDIDATES, target_stocks=32, start_date="2018-01-01")
    de_adj.to_csv(de_dir / "dax_adj_close_eur.csv")
    de_turn.to_csv(de_dir / "dax_turnover_eur.csv")

    # USDEUR (EUR per 1 USD, so adj_usd = adj_eur / usdeur)
    fx = yf.download("EUR=X", start="2018-01-01", auto_adjust=False, progress=False)["Close"]
    if isinstance(fx, pd.DataFrame):
        fx = fx.iloc[:, 0]
    fx.index = pd.to_datetime(fx.index).tz_localize(None)
    fx_al = fx.reindex(de_adj.index).ffill().bfill()
    assert float(fx_al.median()) > 0.70 and float(fx_al.median()) < 1.20, f"Unexpected EUR=X scale: {fx_al.median()}"
    fx_al.name = "USDEUR"
    fx_al.to_csv(de_dir / "usdeur.csv")

    print(
        f"Saved DAX ({DAX_INDEX}) + {de_adj.shape[1] - 1} XETRA stocks over {len(de_adj)} days "
        f"({de_adj.index[0].date()} -> {de_adj.index[-1].date()}): "
        f"{de_adj[DAX_INDEX].iloc[0]:,.1f} -> {de_adj[DAX_INDEX].iloc[-1]:,.1f} | "
        f"USDEUR: {fx_al.iloc[0]:.4f} -> {fx_al.iloc[-1]:.4f}"
    )


if __name__ == "__main__":
    fetch_us_and_de_datasets()
