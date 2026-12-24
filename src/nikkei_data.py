"""
Download and align Nikkei 225 (^N225), 32 flagship liquid Tokyo Stock Exchange
constituents (*.T), and USDJPY (JPY=X) from 2018-01-01 onward.
"""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import yfinance as yf

NIKKEI_INDEX = "^N225"

NIKKEI_CANDIDATES = [
    "7203.T",  # Toyota Motor
    "8306.T",  # Mitsubishi UFJ Financial
    "6758.T",  # Sony Group
    "8035.T",  # Tokyo Electron
    "9984.T",  # SoftBank Group
    "6857.T",  # Advantest
    "9983.T",  # Fast Retailing
    "6501.T",  # Hitachi
    "8316.T",  # Sumitomo Mitsui Financial
    "6861.T",  # Keyence
    "8058.T",  # Mitsubishi Corp
    "8001.T",  # ITOCHU
    "8031.T",  # Mitsui & Co
    "7974.T",  # Nintendo
    "4063.T",  # Shin-Etsu Chemical
    "8411.T",  # Mizuho Financial
    "6098.T",  # Recruit Holdings
    "9432.T",  # NTT
    "9433.T",  # KDDI
    "4502.T",  # Takeda Pharmaceutical
    "4568.T",  # Daiichi Sankyo
    "7267.T",  # Honda Motor
    "6902.T",  # Denso
    "6367.T",  # Daikin Industries
    "7011.T",  # Mitsubishi Heavy Industries
    "6954.T",  # Fanuc
    "6702.T",  # Fujitsu
    "7741.T",  # HOYA
    "8766.T",  # Tokio Marine
    "3382.T",  # Seven & i Holdings
    "6981.T",  # Murata Manufacturing
    "6146.T",  # Disco Corp
]


def fetch_nikkei_dataset(out_dir: str | Path = "data/nikkei225", start_date: str = "2018-01-01") -> None:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_tickers = [NIKKEI_INDEX] + NIKKEI_CANDIDATES
    print(f"Downloading {len(all_tickers)} Nikkei series from Yahoo Finance...")
    raw = yf.download(
        all_tickers,
        start=start_date,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    idx_df = raw[NIKKEI_INDEX].copy()
    idx_col = "Adj Close" if "Adj Close" in idx_df.columns else "Close"
    idx_s = idx_df[idx_col].dropna()
    idx_s.index = pd.to_datetime(idx_s.index).tz_localize(None)
    cal = idx_s[idx_s > 0].index

    adj_d = {NIKKEI_INDEX: idx_s.loc[cal]}
    close_s = idx_df["Close"].copy()
    close_s.index = pd.to_datetime(close_s.index).tz_localize(None)
    vol_s = idx_df["Volume"].copy()
    vol_s.index = pd.to_datetime(vol_s.index).tz_localize(None)
    close_d = {NIKKEI_INDEX: close_s.reindex(cal).ffill()}
    vol_d = {NIKKEI_INDEX: vol_s.reindex(cal).fillna(0.0)}

    for tk in NIKKEI_CANDIDATES:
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

    adj_df = pd.DataFrame(adj_d, index=cal)
    turn_df = pd.DataFrame(close_d, index=cal) * pd.DataFrame(vol_d, index=cal)

    fx = yf.download("JPY=X", start=start_date, auto_adjust=False, progress=False)["Close"]
    if isinstance(fx, pd.DataFrame):
        fx = fx.iloc[:, 0]
    fx.index = pd.to_datetime(fx.index).tz_localize(None)
    fx_al = fx.reindex(cal).ffill().bfill()
    fx_al.name = "USDJPY"

    adj_df.to_csv(out_path / "nikkei_adj_close_jpy.csv")
    turn_df.to_csv(out_path / "nikkei_turnover_jpy.csv")
    fx_al.to_csv(out_path / "usdjpy.csv")

    n_stocks = adj_df.shape[1] - 1
    print(f"Saved {NIKKEI_INDEX} + {n_stocks} TSE stocks over {len(adj_df)} trading days ({cal[0].date()} -> {cal[-1].date()})")
    print(f"  {NIKKEI_INDEX}: {adj_df[NIKKEI_INDEX].iloc[0]:,.1f} -> {adj_df[NIKKEI_INDEX].iloc[-1]:,.1f}")
    print(f"  USDJPY: {fx_al.iloc[0]:.2f} -> {fx_al.iloc[-1]:.2f}")


if __name__ == "__main__":
    fetch_nikkei_dataset()
