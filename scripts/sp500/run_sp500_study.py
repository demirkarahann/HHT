"""
Run complete leak-free HHT study + CME E-mini S&P 500 Volatility-Targeted Futures Overlay
on the American Stock Exchange (S&P 500 ^GSPC + 32 Liquid NYSE/NASDAQ Blue Chips).
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.market_study import MarketConfig, run_complete_market_study


def main() -> None:
    cfg = MarketConfig(
        slug="sp500",
        display_name="S&P 500 (^GSPC)",
        futures_name="CME E-mini S&P 500",
        index_ticker="^GSPC",
        local_ccy="USD",
        adj_close_csv=ROOT / "data" / "sp500" / "sp500_adj_close_usd.csv",
        turnover_csv=ROOT / "data" / "sp500" / "sp500_turnover_usd.csv",
        local_rate_csv=ROOT / "data" / "rates" / "us_tbill_13w.csv",
        local_rate_is_step=False,
        usd_rate_csv=ROOT / "data" / "rates" / "us_tbill_13w.csv",
        fx_local_per_usd_csv=None,
        base_cost_bps=5.0,
    )
    run_complete_market_study(cfg, ROOT)


if __name__ == "__main__":
    main()
