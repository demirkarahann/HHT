"""
Data loader for BIST 100 (XU100.IS) and top-5 most liquid BIST 100 stocks.

Selects the 5 most liquid BIST 100 stocks strictly using pre-test (training window)
average daily TRY traded value (Close * Volume) to avoid lookahead and survivorship bias.
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
import yfinance as yf

INDEX_TICKER = "XU100.IS"

# Major BIST 100 constituents spanning banking, aviation, industrials, holdings,
# energy, defense, retail, telecom, metals, and petrochemicals.
CANDIDATE_BIST100_TICKERS = [
    "THYAO.IS",  # Turk Hava Yollari
    "YKBNK.IS",  # Yapi ve Kredi Bankasi
    "ISCTR.IS",  # Turkiye Is Bankasi (C)
    "AKBNK.IS",  # Akbank
    "GARAN.IS",  # Garanti BBVA
    "EREGL.IS",  # Eregli Demir ve Celik
    "KCHOL.IS",  # Koc Holding
    "TUPRS.IS",  # Tupras
    "ASELS.IS",  # Aselsan
    "SAHOL.IS",  # Sabanci Holding
    "SISE.IS",   # Sisecam
    "BIMAS.IS",  # BIM Birlesik Magazalar
    "PGSUS.IS",  # Pegasus
    "PETKM.IS",  # Petkim
    "SASA.IS",   # Sasa Polyester
    "EKGYO.IS",  # Emlak Konut GYO
    "KOZAL.IS",  # Koza Altin
    "TCELL.IS",  # Turkcell
    "TTKOM.IS",  # Turk Telekom
    "FROTO.IS",  # Ford Otosan
    "TOASO.IS",  # Tofas Oto
    "HALKB.IS",  # Halkbank
    "VAKBN.IS",  # VakifBank
    "KRDMD.IS",  # Kardemir (D)
    "ARCLK.IS",  # Arcelik
    "ENKAI.IS",  # Enka Insaat
    "MGROS.IS",  # Migros
    "GUBRF.IS",  # Gubretas
]


def fetch_and_prepare_bist_data(
    data_dir: str | Path = "data/bist100",
    start_date: str = "2018-01-01",
    end_date: str | None = None,
    test_days: int = 252,
    top_k_liquid: int = 5,
) -> dict:
    """
    Download daily data from Yahoo Finance, rank candidate stocks by pre-test
    daily TRY turnover (Close * Volume), and save aligned price & return tables.
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    all_tickers = [INDEX_TICKER] + CANDIDATE_BIST100_TICKERS
    print(f"Downloading daily OHLCV for {len(all_tickers)} BIST tickers from {start_date}...")

    raw = yf.download(
        tickers=all_tickers,
        start=start_date,
        end=end_date,
        auto_adjust=False,
        progress=False,
        group_by="ticker",
        threads=True,
    )

    adj_close_dict = {}
    close_dict = {}
    volume_dict = {}

    for ticker in all_tickers:
        if ticker not in raw.columns.get_level_values(0):
            continue
        df_t = raw[ticker].copy()
        if df_t.empty:
            continue
        price_col = "Adj Close" if "Adj Close" in df_t.columns else "Close"
        adj_close_dict[ticker] = df_t[price_col]
        close_dict[ticker] = df_t["Close"]
        volume_dict[ticker] = df_t["Volume"]

    adj_close_df = pd.DataFrame(adj_close_dict).sort_index()
    close_df = pd.DataFrame(close_dict).sort_index()
    volume_df = pd.DataFrame(volume_dict).sort_index()

    # Align to trading days where XU100.IS has valid positive prices
    valid_idx = adj_close_df[INDEX_TICKER].dropna()
    valid_idx = valid_idx[valid_idx > 0].index
    adj_close_df = adj_close_df.loc[valid_idx]
    close_df = close_df.loc[valid_idx]
    volume_df = volume_df.loc[valid_idx]

    # Fix occasional Yahoo Finance XU100 rebase artifacts (2020 July 100x division on BIST index)
    xu_ret = adj_close_df[INDEX_TICKER].pct_change()
    # If there is an unadjusted 100x rebase jump (e.g. -99%), rescale prior history smoothly
    rebase_jumps = xu_ret[xu_ret < -0.90].index
    for jump_date in rebase_jumps:
        print(f"Adjusting historical XU100 100x index division prior to {jump_date.date()}...")
        pos = adj_close_df.index.get_loc(jump_date)
        adj_close_df.iloc[:pos, adj_close_df.columns.get_loc(INDEX_TICKER)] /= 100.0
        close_df.iloc[:pos, close_df.columns.get_loc(INDEX_TICKER)] /= 100.0

    # Determine train/test split index so liquidity selection uses ONLY pre-test data
    if len(adj_close_df) <= test_days + 500:
        raise ValueError(f"Insufficient trading days downloaded: {len(adj_close_df)}")

    split_pos = len(adj_close_df) - test_days
    train_dates = adj_close_df.index[:split_pos]
    test_dates = adj_close_df.index[split_pos:]

    # Require candidate stocks to have >=98% non-null coverage in both train and test
    liquidity_records = []
    # Use recent 2-year pre-test window (504 trading days ending at split_pos) for realistic liquidity ranking
    liq_window = train_dates[-504:] if len(train_dates) >= 504 else train_dates

    for ticker in CANDIDATE_BIST100_TICKERS:
        if ticker not in adj_close_df.columns:
            continue
        s_adj = adj_close_df[ticker]
        train_cov = s_adj.loc[train_dates].notna().mean()
        test_cov = s_adj.loc[test_dates].notna().mean()
        if train_cov < 0.98 or test_cov < 0.98:
            continue

        # Daily TRY turnover = unadjusted Close * Volume on pre-test liquidity window
        turnover_try = (close_df.loc[liq_window, ticker] * volume_df.loc[liq_window, ticker]).dropna()
        if len(turnover_try) == 0:
            continue
        liquidity_records.append(
            {
                "ticker": ticker,
                "avg_daily_turnover_try": float(turnover_try.mean()),
                "median_daily_turnover_try": float(turnover_try.median()),
                "avg_daily_volume": float(volume_df.loc[liq_window, ticker].mean()),
                "train_coverage": float(train_cov),
                "test_coverage": float(test_cov),
            }
        )

    liq_df = pd.DataFrame(liquidity_records).sort_values(
        "avg_daily_turnover_try", ascending=False
    ).reset_index(drop=True)
    liq_df["rank"] = np.arange(1, len(liq_df) + 1)

    selected_stocks = liq_df["ticker"].iloc[:top_k_liquid].tolist()
    selected_all = [INDEX_TICKER] + selected_stocks

    # Forward-fill any isolated 1-day missing values and drop any remaining NaNs
    prices = adj_close_df[selected_all].ffill().dropna()
    volumes = volume_df[selected_all].reindex(prices.index).ffill().fillna(0.0)

    log_prices = np.log(prices)
    log_returns = log_prices.diff()

    # Recompute exact split date on cleaned prices
    split_pos = len(prices) - test_days
    meta = {
        "index_ticker": INDEX_TICKER,
        "selected_stocks": selected_stocks,
        "all_tickers": selected_all,
        "start_date": str(prices.index[0].date()),
        "end_date": str(prices.index[-1].date()),
        "train_end_date": str(prices.index[split_pos - 1].date()),
        "test_start_date": str(prices.index[split_pos].date()),
        "total_days": int(len(prices)),
        "train_days": int(split_pos),
        "test_days": int(test_days),
        "liquidity_selection_window": f"{liq_window[0].date()} to {liq_window[-1].date()}",
    }

    prices.to_csv(data_path / "prices_adj_close.csv")
    volumes.to_csv(data_path / "volumes.csv")
    log_prices.to_csv(data_path / "log_prices.csv")
    log_returns.to_csv(data_path / "log_returns.csv")
    liq_df.to_csv(data_path / "liquidity_ranking.csv", index=False)
    with open(data_path / "metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print("Selected Top-5 Most Liquid BIST 100 Stocks (Pre-Test Turnover):")
    for _, row in liq_df.iloc[:top_k_liquid].iterrows():
        print(
            f"  #{int(row['rank'])} {row['ticker']}: "
            f"Avg Daily Turnover = {row['avg_daily_turnover_try'] / 1e9:.2f} Billion TRY"
        )
    print(f"Aligned dataset: {meta['total_days']} trading days ({meta['start_date']} -> {meta['end_date']})")
    print(f"Out-of-sample test window: {meta['test_start_date']} -> {meta['end_date']} ({test_days} days)")
    return meta


def load_saved_bist_data(data_dir: str | Path = "data/bist100") -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Load saved prices, log_prices, log_returns, and metadata from disk."""
    data_path = Path(data_dir)
    prices = pd.read_csv(data_path / "prices_adj_close.csv", index_col=0, parse_dates=True)
    log_prices = pd.read_csv(data_path / "log_prices.csv", index_col=0, parse_dates=True)
    log_returns = pd.read_csv(data_path / "log_returns.csv", index_col=0, parse_dates=True)
    with open(data_path / "metadata.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    return prices, log_prices, log_returns, meta


if __name__ == "__main__":
    fetch_and_prepare_bist_data()
