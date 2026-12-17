"""
Run complete leak-free HHT study + Eurex FDAX Volatility-Targeted Futures Overlay
on the German Stock Exchange (DAX ^GDAXI + 32 Liquid Frankfurt XETRA Blue Chips).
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
        slug="dax40",
        display_name="DAX 40 (^GDAXI)",
        futures_name="Eurex FDAX",
        index_ticker="^GDAXI",
        local_ccy="EUR",
        adj_close_csv=ROOT / "data" / "dax40" / "dax_adj_close_eur.csv",
        turnover_csv=ROOT / "data" / "dax40" / "dax_turnover_eur.csv",
        local_rate_csv=ROOT / "data" / "rates" / "ecb_deposit_rate.csv",
        local_rate_is_step=True,
        usd_rate_csv=ROOT / "data" / "rates" / "us_tbill_13w.csv",
        fx_local_per_usd_csv=ROOT / "data" / "dax40" / "usdeur.csv",
        base_cost_bps=5.0,
    )
    run_complete_market_study(cfg, ROOT)


if __name__ == "__main__":
    main()
