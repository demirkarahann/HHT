"""
Publication-grade visualizations replicating Leung & Zhao (2021) on BIST 100
plus Trend-Alignment Strategy backtest charts.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.hht import HHTResult, compute_hht, low_pass_reconstruct


plt.rcParams.update(
    {
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 9.5,
    }
)


def plot_bist100_ceemd_imfs(
    dates: pd.DatetimeIndex,
    hht_res: HHTResult,
    out_path: str | Path,
    title_prefix: str = "BIST 100 (XU100.IS)",
) -> None:
    """Replicate Figure 1 & Figure 3 of Leung & Zhao (2021): IMFs, Complex Hilbert pairs, and Residual."""
    n_imfs = hht_res.imfs.shape[0]
    fig, axes = plt.subplots(n_imfs + 2, 2, figsize=(15, 2.0 * (n_imfs + 2)), sharex=True)

    # Left column: Original log-price + IMFs + Residual (Fig. 1)
    axes[0, 0].plot(dates, hht_res.x, color="#1f4e79", lw=1.3)
    axes[0, 0].set_ylabel("Log Price")
    axes[0, 0].set_title(f"{title_prefix} — CEEMD Decomposition (Fig. 1 Style)", fontweight="bold")

    for j in range(n_imfs):
        axes[j + 1, 0].plot(dates, hht_res.imfs[j], color="#2b6cb0", lw=0.85)
        axes[j + 1, 0].set_ylabel(f"IMF {j + 1}")

    axes[n_imfs + 1, 0].plot(dates, hht_res.residual, color="#c53030", lw=1.4)
    axes[n_imfs + 1, 0].set_ylabel("Residual")

    # Right column: Low-pass reconstruction (top) + Complex IMFs (c_j vs Hilbert c_hat_j, Fig. 3) + Amplitude
    rec_last5 = np.exp(low_pass_reconstruct(hht_res, n_last_components=5))
    rec_last3 = np.exp(low_pass_reconstruct(hht_res, n_last_components=3))
    axes[0, 1].plot(dates, np.exp(hht_res.x), label="Original Price", color="#4a5568", alpha=0.65, lw=1.0)
    axes[0, 1].plot(dates, rec_last5, label="Low-Pass (Last 5 Comp.)", color="#dd6b20", lw=1.2)
    axes[0, 1].plot(dates, rec_last3, label="Low-Pass (Last 3 Comp.)", color="#2f855a", lw=1.5)
    axes[0, 1].set_title(f"{title_prefix} — Multiscale Reconstruction & Complex IMFs (Fig. 2 & 3)", fontweight="bold")
    axes[0, 1].legend(loc="upper left", fontsize=8)

    # Zoom last ~350 days on right column or plot full with clear coupling
    for j in range(n_imfs):
        axes[j + 1, 1].plot(dates, hht_res.imfs[j], label=f"Re: c_{j+1}(t)", color="#2b6cb0", lw=0.85)
        axes[j + 1, 1].plot(dates, hht_res.c_hat[j], label=f"Im: ĉ_{j+1}(t)", color="#e53e3e", lw=0.75, alpha=0.8)
        axes[j + 1, 1].set_ylabel(f"Complex {j + 1}")
        if j == 0:
            axes[j + 1, 1].legend(loc="upper right", fontsize=7.5)

    axes[n_imfs + 1, 1].plot(dates, hht_res.amplitude[-2], label="Amp a_5(t)", color="#805ad5", lw=1.1)
    axes[n_imfs + 1, 1].plot(dates, hht_res.amplitude[-1], label="Amp a_6(t)", color="#319795", lw=1.1)
    axes[n_imfs + 1, 1].set_ylabel("Inst. Amp.")
    axes[n_imfs + 1, 1].legend(loc="upper right", fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_energy_frequency_spectrum(
    log_prices_train: pd.DataFrame,
    tickers: list[str],
    out_path: str | Path,
) -> dict[str, float]:
    """
    Replicate Figure 7 of Leung & Zhao (2021): Log-Log Instantaneous Energy-Frequency Spectrum
    across BIST 100 and the Top-5 Liquid Stocks, including power-law regression slopes.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.5))
    axes_flat = axes.flatten()
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#17becf"]
    slopes = {}

    for idx, ticker in enumerate(tickers[:6]):
        ax = axes_flat[idx]
        x = log_prices_train[ticker].values
        res = compute_hht(x, n_imfs=6, n_trials=15, noise_ratio=0.15, freq_smooth_method="lowess", seed=42)

        all_log_f = []
        all_log_e = []
        for j in range(res.imfs.shape[0]):
            # Trim 3% boundary points for clean interior spectral cluster visualization
            margin = max(5, int(0.03 * len(x)))
            fj = res.frequency[j, margin:-margin]
            ej = res.energy[j, margin:-margin]
            mask = (fj > 2e-4) & (ej > 1e-10)
            if np.sum(mask) < 10:
                continue
            ax.scatter(fj[mask], ej[mask], s=4, alpha=0.35, color=colors[j % len(colors)], label=f"IMF {j + 1}")
            mean_f = float(np.mean(fj[mask]))
            mean_e = float(np.mean(ej[mask]))
            ax.plot(mean_f, mean_e, marker="+", color="black", markersize=9, markeredgewidth=2.0)
            all_log_f.append(np.log10(fj[mask]))
            all_log_e.append(np.log10(ej[mask]))

        if all_log_f:
            lf = np.concatenate(all_log_f)
            le = np.concatenate(all_log_e)
            slope, intercept = np.polyfit(lf, le, 1)
            slopes[ticker] = float(slope)
            f_line = np.logspace(np.min(lf), np.max(lf), 100)
            e_line = 10.0 ** (intercept + slope * np.log10(f_line))
            ax.plot(f_line, e_line, color="black", lw=1.5, label=f"Slope: {slope:.3f}")

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Instantaneous Frequency f(t) [cycles/day]")
        ax.set_ylabel("Instantaneous Energy E(t)")
        ax.set_title(f"Energy-Frequency Spectrum — {ticker}", fontweight="bold")
        ax.legend(loc="upper right", fontsize=7.5, markerscale=2.2)

    fig.suptitle("BIST 100 & Top-5 Liquid Stocks: Hilbert Energy-Frequency Spectra (Fig. 7 Style)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return slopes
