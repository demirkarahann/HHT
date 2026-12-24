"""
All-6-IMF (IMF 1 - IMF 6) 20-Year Period Drift, Mode-Mixing & Right-Edge Noise Audit.

Strictly causal (window W=300, n_imfs=6, n_trials=6, noise_ratio=0.15, savgol), matching
frozen live production parameters and date-anchored CRC32 seeds without touching production files.

Measures across 20 years (~2006-2026) of S&P 500 (^GSPC) and Nikkei 225 (^N225):
  1. Period distributions (P10, Median, P90, octave span log2(P90/P10)) for every IMF 1..6.
  2. Mode-mixing / adjacent-IMF period inversion rates (P[j] >= P[j+1]) & dead-IMF rates.
  3. Right-edge frequency noise (res.frequency[:, -1]) vs. stable interior period (median[-120:-20]).
  4. Market regime period shifts (2008-09 GFC, 2013-17 Low-Vol, 2020 COVID, 2022 Bear, 2023-26 Recent).
  5. Ensemble ablation (n_trials=6 vs n_trials=24) over the trailing 250 days.

Usage:
  python scripts/diagnostics/run_imf_drift_audit.py
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time
import zlib

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import src  # noqa: F401
from src.hht import compute_hht

WINDOW_SIZE = 300
N_IMFS = 6
NOISE_RATIO = 0.15
REGIMES: list[tuple[str, str, str]] = [
    ("2008-09 GFC", "2008-01-01", "2009-12-31"),
    ("2013-17 Low-Vol", "2013-01-01", "2017-12-31"),
    ("2020 COVID", "2020-01-01", "2020-12-31"),
    ("2022 Bear", "2022-01-01", "2022-12-31"),
    ("2023-26 Recent", "2023-01-01", "2026-12-31"),
]


def _det_seed(ticker: str, date_str: str) -> int:
    """Match live_daily_signals.py deterministic date-anchored CRC32 seed."""
    return int(zlib.crc32(f"{ticker}|{date_str}".encode("utf-8")) & 0x7FFFFFFF)


def _worker_imf_metrics(args: tuple[np.ndarray, int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract per-IMF periods (interior, right-edge, zero-crossing), dead flag, and energy share
    from one strictly causal 300-day CEEMD + HHT window.
    """
    x_win, n_trials, seed = args
    res = compute_hht(
        x_win,
        n_imfs=N_IMFS,
        n_trials=n_trials,
        noise_ratio=NOISE_RATIO,
        freq_smooth_method="savgol",
        seed=seed,
    )
    W = len(x_win)
    dead = np.zeros(N_IMFS, dtype=np.float64)
    p_int = np.full(N_IMFS, np.nan, dtype=np.float64)
    p_edge = np.full(N_IMFS, np.nan, dtype=np.float64)
    p_zc = np.full(N_IMFS, np.nan, dtype=np.float64)

    imf_energy = np.sum(res.imfs ** 2, axis=1)
    tot_energy = float(np.sum(imf_energy)) + 1e-18
    e_share = (imf_energy / tot_energy) * 100.0

    for j in range(N_IMFS):
        c_j = res.imfs[j]
        if float(np.max(np.abs(c_j))) < 1e-12:
            dead[j] = 1.0
            continue
        f_int = float(np.median(res.frequency[j, -120:-20]))
        f_edge = float(res.frequency[j, -1])
        p_int[j] = 1.0 / max(f_int, 1e-6)
        p_edge[j] = 1.0 / max(f_edge, 1e-6)

        c_nz = c_j[c_j != 0.0]
        n_zc = int(np.sum(c_nz[:-1] * c_nz[1:] < 0.0)) if len(c_nz) > 1 else 0
        if n_zc > 0:
            p_zc[j] = (2.0 * W) / n_zc

    return dead, p_int, p_edge, p_zc, e_share


def _run_rolling_imf_eval(
    series: pd.Series,
    ticker: str,
    pool: ProcessPoolExecutor,
    n_trials: int,
    start_pos: int = WINDOW_SIZE,
) -> dict[str, object]:
    """Evaluate causal rolling windows from `start_pos - 1` through `N - 1` using a shared pool."""
    t0 = time.perf_counter()
    log_vals = np.log(series.values.astype(np.float64))
    dates = series.index
    eval_positions = list(range(start_pos - 1, len(series)))
    eval_dates = dates[eval_positions]

    tasks = [
        (
            log_vals[pos - WINDOW_SIZE + 1 : pos + 1],
            n_trials,
            _det_seed(ticker, str(pd.Timestamp(dates[pos]).date())),
        )
        for pos in eval_positions
    ]
    out_rows = list(pool.map(_worker_imf_metrics, tasks, chunksize=32))
    elapsed = time.perf_counter() - t0
    print(f"  Evaluated {ticker} (n_trials={n_trials}): {len(tasks)} causal windows in {elapsed:.1f}s")

    dead = np.stack([r[0] for r in out_rows], axis=0)
    p_int = np.stack([r[1] for r in out_rows], axis=0)
    p_edge = np.stack([r[2] for r in out_rows], axis=0)
    p_zc = np.stack([r[3] for r in out_rows], axis=0)
    e_share = np.stack([r[4] for r in out_rows], axis=0)

    vol21 = series.pct_change().rolling(21, min_periods=21).std(ddof=1) * np.sqrt(252.0) * 100.0
    vol21_eval = vol21.iloc[eval_positions].values.astype(np.float64)

    return {
        "ticker": ticker,
        "dates": eval_dates,
        "vol21": vol21_eval,
        "dead": dead,
        "p_int": p_int,
        "p_edge": p_edge,
        "p_zc": p_zc,
        "e_share": e_share,
    }


def _safe_nanmedian(arr: np.ndarray) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.median(valid)) if len(valid) > 0 else float("nan")


def _safe_nanpct(arr: np.ndarray, q: float) -> float:
    valid = arr[np.isfinite(arr)]
    return float(np.percentile(valid, q)) if len(valid) > 0 else float("nan")


def _day_jump_stats(periods: np.ndarray) -> tuple[float, float]:
    """Return (median, P95) day-to-day absolute log2 period change in octaves."""
    valid = np.isfinite(periods[:-1]) & np.isfinite(periods[1:]) & (periods[:-1] > 0) & (periods[1:] > 0)
    if int(np.sum(valid)) < 5:
        return float("nan"), float("nan")
    jumps = np.abs(np.log2(periods[1:][valid] / periods[:-1][valid]))
    return float(np.median(jumps)), float(np.percentile(jumps, 95))


def _summarize_market(market_label: str, res: dict[str, object]) -> tuple[list[dict], list[dict]]:
    """Compute per-IMF summary metrics and 5-regime period shifts for one market."""
    dates = pd.DatetimeIndex(res["dates"])
    vol21: np.ndarray = res["vol21"]  # type: ignore[assignment]
    dead: np.ndarray = res["dead"]  # type: ignore[assignment]
    p_int: np.ndarray = res["p_int"]  # type: ignore[assignment]
    p_edge: np.ndarray = res["p_edge"]  # type: ignore[assignment]
    p_zc: np.ndarray = res["p_zc"]  # type: ignore[assignment]
    e_share: np.ndarray = res["e_share"]  # type: ignore[assignment]

    summary_rows: list[dict] = []
    regime_rows: list[dict] = []

    for j in range(N_IMFS):
        pi = p_int[:, j]
        pe = p_edge[:, j]
        pz = p_zc[:, j]
        es = e_share[:, j]
        dd = dead[:, j]

        med_int = _safe_nanmedian(pi)
        p10_int = _safe_nanpct(pi, 10)
        p90_int = _safe_nanpct(pi, 90)
        oct_span = float(np.log2(p90_int / p10_int)) if (p10_int > 0 and p90_int > 0) else float("nan")

        both_edge_int = np.isfinite(pi) & np.isfinite(pe) & (pi > 0) & (pe > 0)
        edge_vs_int = float(np.median(np.abs(np.log2(pe[both_edge_int] / pi[both_edge_int])))) if np.any(both_edge_int) else float("nan")

        j_int_med, j_int_p95 = _day_jump_stats(pi)
        j_edge_med, j_edge_p95 = _day_jump_stats(pe)

        if j < N_IMFS - 1:
            pi_next = p_int[:, j + 1]
            pair_ok = np.isfinite(pi) & np.isfinite(pi_next)
            inv_pct = float(np.mean(pi[pair_ok] >= pi_next[pair_ok]) * 100.0) if np.any(pair_ok) else float("nan")
        else:
            inv_pct = float("nan")

        vol_ok = np.isfinite(pi) & np.isfinite(vol21)
        corr_vol = float(np.corrcoef(pi[vol_ok], vol21[vol_ok])[0, 1]) if int(np.sum(vol_ok)) > 20 else float("nan")

        summary_rows.append({
            "market": market_label,
            "imf": f"IMF {j + 1}",
            "n_days": int(len(dates)),
            "median_p_int": round(med_int, 2),
            "p10_p_int": round(p10_int, 2),
            "p90_p_int": round(p90_int, 2),
            "octave_span_p90_p10": round(oct_span, 2),
            "median_p_zc": round(_safe_nanmedian(pz), 2),
            "median_p_edge": round(_safe_nanmedian(pe), 2),
            "edge_vs_int_median_abs_oct": round(edge_vs_int, 3),
            "day_jump_int_med_oct": round(j_int_med, 3),
            "day_jump_int_p95_oct": round(j_int_p95, 3),
            "day_jump_edge_med_oct": round(j_edge_med, 3),
            "day_jump_edge_p95_oct": round(j_edge_p95, 3),
            "energy_share_pct": round(float(np.mean(es)), 2),
            "dead_pct": round(float(np.mean(dd) * 100.0), 2),
            "invert_with_next_pct": round(inv_pct, 2) if np.isfinite(inv_pct) else np.nan,
            "corr_with_vol21": round(corr_vol, 3),
        })

        for reg_name, start_s, end_s in REGIMES:
            mask = (dates >= pd.Timestamp(start_s)) & (dates <= pd.Timestamp(end_s))
            if int(np.sum(mask)) < 20:
                continue
            regime_rows.append({
                "market": market_label,
                "imf": f"IMF {j + 1}",
                "regime": reg_name,
                "n_days": int(np.sum(mask)),
                "median_p_int": round(_safe_nanmedian(pi[mask]), 2),
                "p10_p_int": round(_safe_nanpct(pi[mask], 10), 2),
                "p90_p_int": round(_safe_nanpct(pi[mask], 90), 2),
                "energy_share_pct": round(float(np.mean(es[mask])), 2),
                "dead_pct": round(float(np.mean(dd[mask]) * 100.0), 2),
            })

    return summary_rows, regime_rows


def _ablation_rows(
    market_label: str,
    res_t6_slice: dict[str, np.ndarray],
    res_t24: dict[str, object],
) -> list[dict]:
    """Compare trailing 250-day jump stability between n_trials=6 and n_trials=24."""
    rows: list[dict] = []
    pi_6, pe_6 = res_t6_slice["p_int"], res_t6_slice["p_edge"]
    pi_24: np.ndarray = res_t24["p_int"]  # type: ignore[assignment]
    pe_24: np.ndarray = res_t24["p_edge"]  # type: ignore[assignment]

    for j in range(N_IMFS):
        j6_i_med, j6_i_p95 = _day_jump_stats(pi_6[:, j])
        j6_e_med, j6_e_p95 = _day_jump_stats(pe_6[:, j])
        j24_i_med, j24_i_p95 = _day_jump_stats(pi_24[:, j])
        j24_e_med, j24_e_p95 = _day_jump_stats(pe_24[:, j])
        rows.append({
            "market": market_label,
            "imf": f"IMF {j + 1}",
            "t6_int_med_oct": round(j6_i_med, 3),
            "t24_int_med_oct": round(j24_i_med, 3),
            "t6_int_p95_oct": round(j6_i_p95, 3),
            "t24_int_p95_oct": round(j24_i_p95, 3),
            "t6_edge_med_oct": round(j6_e_med, 3),
            "t24_edge_med_oct": round(j24_e_med, 3),
            "t6_edge_p95_oct": round(j6_e_p95, 3),
            "t24_edge_p95_oct": round(j24_e_p95, 3),
        })
    return rows


def _plot_market_imf_audit(
    market_label: str,
    res: dict[str, object],
    abl_df: pd.DataFrame,
    out_path: Path,
) -> None:
    """Create a 4-panel visual diagnostic of all 6 IMFs across 20 years."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.dates as mdates

    dates = pd.DatetimeIndex(res["dates"])
    p_int: np.ndarray = res["p_int"]  # type: ignore[assignment]
    p_edge: np.ndarray = res["p_edge"]  # type: ignore[assignment]
    e_share: np.ndarray = res["e_share"]  # type: ignore[assignment]

    colors = ["#1b9e77", "#d95f02", "#7570b3", "#e7298a", "#66a61e", "#e6ab02"]
    fig = plt.figure(figsize=(16, 10.5), dpi=160)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1.0], hspace=0.33, wspace=0.27)

    # Panel A: 20-year rolling 21d median interior period across all 6 IMFs
    ax1 = fig.add_subplot(gs[0, :])
    crisis_spans = [
        ("2008-01-01", "2009-06-30", "2008 GFC"),
        ("2020-02-01", "2020-06-30", "2020 COVID"),
        ("2022-01-01", "2022-10-31", "2022 Bear"),
    ]
    for s_dt, e_dt, lbl in crisis_spans:
        ax1.axvspan(pd.Timestamp(s_dt), pd.Timestamp(e_dt), color="#cbd5e0", alpha=0.35, lw=0)
        ax1.text(pd.Timestamp(s_dt), 245, lbl, fontsize=8, color="#4a5568", va="top")

    for j in range(N_IMFS):
        s_j = pd.Series(p_int[:, j], index=dates)
        med21 = s_j.rolling(21, min_periods=5).median()
        q10 = s_j.rolling(63, min_periods=15).quantile(0.10)
        q90 = s_j.rolling(63, min_periods=15).quantile(0.90)
        ax1.plot(dates, med21, color=colors[j], lw=1.6, label=f"IMF {j + 1} (med={_safe_nanmedian(p_int[:, j]):.1f}d)")
        ax1.fill_between(dates, q10, q90, color=colors[j], alpha=0.10, lw=0)

    for ref_d, ref_txt in [(10, "10d"), (20, "20d"), (60, "60d")]:
        ax1.axhline(ref_d, color="#4a5568", ls="--", lw=0.8, alpha=0.7)
        ax1.text(dates[15], ref_d * 1.05, ref_txt, fontsize=8, color="#2d3748")

    ax1.set_yscale("log")
    ax1.set_ylim(2, 300)
    ax1.set_yticks([2, 5, 10, 20, 40, 80, 160, 300])
    ax1.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax1.set_title(f"{market_label}: 20-Year Rolling Interior Period of All 6 IMFs (W=300, n_trials=6)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Characteristic Period (Trading Days, log scale)")
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(True, which="both", ls=":", alpha=0.4)
    ax1.legend(loc="lower left", ncol=6, fontsize=8.5, framealpha=0.92)

    # Panel B: Interior vs Right-Edge Period IQR/Whiskers
    ax2 = fig.add_subplot(gs[1, 0])
    pos_int = np.arange(1, N_IMFS + 1) - 0.17
    pos_edge = np.arange(1, N_IMFS + 1) + 0.17
    data_int = [p_int[:, j][np.isfinite(p_int[:, j])] for j in range(N_IMFS)]
    data_edge = [p_edge[:, j][np.isfinite(p_edge[:, j])] for j in range(N_IMFS)]

    bp1 = ax2.boxplot(data_int, positions=pos_int, widths=0.28, patch_artist=True, showfliers=False, whis=(10, 90))
    bp2 = ax2.boxplot(data_edge, positions=pos_edge, widths=0.28, patch_artist=True, showfliers=False, whis=(10, 90))
    for box in bp1["boxes"]:
        box.set(facecolor="#3182ce", alpha=0.75)
    for box in bp2["boxes"]:
        box.set(facecolor="#e53e3e", alpha=0.65)
    ax2.set_yscale("log")
    ax2.set_ylim(2, 500)
    ax2.set_yticks([2, 5, 10, 20, 40, 80, 160, 300])
    ax2.get_yaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax2.set_xticks(range(1, N_IMFS + 1))
    ax2.set_xticklabels([f"IMF {j + 1}" for j in range(N_IMFS)], fontsize=8.5)
    ax2.set_title("Interior vs. Right-Edge Period (P10–P90)", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Period (Trading Days)")
    ax2.grid(True, which="both", ls=":", alpha=0.4)
    ax2.legend([bp1["boxes"][0], bp2["boxes"][0]], ["Interior [-120:-20]", "Right Edge [-1]"], fontsize=8, loc="upper left")

    # Panel C: 20-Year Energy Share (%) stacked area (smoothed 63d)
    ax3 = fig.add_subplot(gs[1, 1])
    e_df = pd.DataFrame(e_share, index=dates, columns=[f"IMF {j + 1}" for j in range(N_IMFS)])
    e_sm = e_df.rolling(63, min_periods=1).mean()
    ax3.stackplot(dates, [e_sm[f"IMF {j + 1}"].values for j in range(N_IMFS)], labels=[f"IMF {j + 1}" for j in range(N_IMFS)], colors=colors, alpha=0.82)
    ax3.set_ylim(0, 100)
    ax3.set_title("Energy Share Across All 6 IMFs (63d Avg)", fontsize=10.5, fontweight="bold")
    ax3.set_ylabel("Share of Total IMF Energy (%)")
    ax3.xaxis.set_major_locator(mdates.YearLocator(4))
    ax3.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax3.grid(True, ls=":", alpha=0.35)
    ax3.legend(loc="upper right", ncol=2, fontsize=7.5, framealpha=0.9)

    # Panel D: P95 1-Day Period Jump Ablation (Trailing 250d)
    ax4 = fig.add_subplot(gs[1, 2])
    m_sub = abl_df[abl_df["market"] == market_label].reset_index(drop=True)
    x_idx = np.arange(N_IMFS)
    w = 0.27
    ax4.bar(x_idx - w, m_sub["t6_int_p95_oct"], width=w, color="#3182ce", label="Interior (n_trials=6)")
    ax4.bar(x_idx, m_sub["t24_int_p95_oct"], width=w, color="#2f855a", label="Interior (n_trials=24)")
    ax4.bar(x_idx + w, m_sub["t6_edge_p95_oct"], width=w, color="#e53e3e", label="Right-Edge (n_trials=6)")
    ax4.set_xticks(x_idx)
    ax4.set_xticklabels([f"IMF {j + 1}" for j in range(N_IMFS)], fontsize=8.5)
    ax4.set_title("1-Day Period Jump P95 (Last 250d)", fontsize=10.5, fontweight="bold")
    ax4.set_ylabel("Daily Jump (Octaves, log2)")
    ax4.grid(True, axis="y", ls=":", alpha=0.4)
    ax4.legend(fontsize=7.8, loc="upper left")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    div_df = pd.read_csv(ROOT / "data" / "diversification" / "diversifier_prices_usd.csv", index_col=0, parse_dates=True)
    nk_df = pd.read_csv(ROOT / "data" / "diversification" / "nikkei_full_jpy.csv", index_col=0, parse_dates=True)

    sp_s = div_df["^GSPC"].dropna()
    sp_s = sp_s[sp_s > 0].sort_index()
    nk_s = nk_df["^N225"].dropna()
    nk_s = nk_s[nk_s > 0].sort_index()

    print("=" * 95)
    print("  ALL-6-IMF (IMF 1 - IMF 6) 20-YEAR DRIFT, MODE-MIXING & RIGHT-EDGE NOISE AUDIT")
    print("=" * 95)

    with ProcessPoolExecutor(max_workers=6) as pool:
        res_sp = _run_rolling_imf_eval(sp_s, "^GSPC", pool=pool, n_trials=6, start_pos=WINDOW_SIZE)
        res_nk = _run_rolling_imf_eval(nk_s, "^N225", pool=pool, n_trials=6, start_pos=WINDOW_SIZE)

        sp_start_250 = max(WINDOW_SIZE, len(sp_s) - 250)
        nk_start_250 = max(WINDOW_SIZE, len(nk_s) - 250)
        res_sp_24 = _run_rolling_imf_eval(sp_s, "^GSPC", pool=pool, n_trials=24, start_pos=sp_start_250)
        res_nk_24 = _run_rolling_imf_eval(nk_s, "^N225", pool=pool, n_trials=24, start_pos=nk_start_250)

    sum_sp, reg_sp = _summarize_market("S&P 500 (^GSPC)", res_sp)
    sum_nk, reg_nk = _summarize_market("Nikkei 225 (^N225)", res_nk)

    sp_t6_slice = {
        "p_int": res_sp["p_int"][-len(res_sp_24["dates"]) :],  # type: ignore[index]
        "p_edge": res_sp["p_edge"][-len(res_sp_24["dates"]) :],  # type: ignore[index]
    }
    nk_t6_slice = {
        "p_int": res_nk["p_int"][-len(res_nk_24["dates"]) :],  # type: ignore[index]
        "p_edge": res_nk["p_edge"][-len(res_nk_24["dates"]) :],  # type: ignore[index]
    }

    abl_rows = _ablation_rows("S&P 500 (^GSPC)", sp_t6_slice, res_sp_24) + _ablation_rows("Nikkei 225 (^N225)", nk_t6_slice, res_nk_24)

    summary_df = pd.DataFrame(sum_sp + sum_nk)
    regime_df = pd.DataFrame(reg_sp + reg_nk)
    abl_df = pd.DataFrame(abl_rows)

    tbl_dir = ROOT / "results" / "diagnostics" / "tables"
    fig_dir = ROOT / "results" / "diagnostics" / "figures"
    tbl_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    summary_df.to_csv(tbl_dir / "imf_all6_summary.csv", index=False)
    regime_df.to_csv(tbl_dir / "imf_all6_regimes.csv", index=False)
    abl_df.to_csv(tbl_dir / "imf_trials_ablation_250d.csv", index=False)

    _plot_market_imf_audit("S&P 500 (^GSPC)", res_sp, abl_df, fig_dir / "imf_all6_drift_sp500.png")
    _plot_market_imf_audit("Nikkei 225 (^N225)", res_nk, abl_df, fig_dir / "imf_all6_drift_nikkei225.png")

    print("\n[SUMMARY: ALL 6 IMFs OVER 20 YEARS]")
    print(summary_df.to_string(index=False))
    print("\n[REGIME MEDIAN PERIODS (TRADING DAYS)]")
    piv = regime_df.pivot(index=["market", "imf"], columns="regime", values="median_p_int")
    print(piv.to_string())
    print("\n[250-DAY ENSEMBLE SIZE ABLATION (n_trials=6 vs 24, 1-DAY OCTAVE JUMPS)]")
    print(abl_df.to_string(index=False))


if __name__ == "__main__":
    main()
