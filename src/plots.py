"""Static figures for the experiment (matplotlib, Agg backend)."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Categorical slots in fixed order (validated reference palette, light mode).
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
TEXT = "#0b0b0b"
MUTED = "#52514e"
GRID = "#e4e3df"
VIOLATION = "#0b0b0b"   # violations drawn as black crosses, separate from series hues

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "font.size": 10,
    "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "axes.titlesize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "legend.frameon": False,
    "lines.linewidth": 1.8,
})


def _caption(fig, text: str) -> None:
    fig.text(0.01, 0.005, text, ha="left", va="bottom", fontsize=8, color=MUTED, wrap=True)


def pricing_comparison(K, mats, nn_grid, bs_grid, path, model_label="") -> None:
    picks = [0, len(mats) // 2, len(mats) - 1]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1]})
    for col, j in enumerate(picks):
        ax, ax_e = axes[0, col], axes[1, col]
        ax.plot(K, bs_grid[j], color=SERIES[0], label="Exact Black–Scholes")
        ax.plot(K, nn_grid[j], color=SERIES[1], linestyle="--",
                label=f"Neural network ({model_label})" if model_label else "Neural network")
        ax.set_title(f"T = {mats[j]:g} years")
        ax.set_ylabel("Call price (currency units)" if col == 0 else "")
        ax_e.plot(K, nn_grid[j] - bs_grid[j], color=SERIES[1], linewidth=1.2)
        ax_e.axhline(0, color=MUTED, linewidth=0.8)
        ax_e.set_xlabel("Strike K (currency units)")
        ax_e.set_ylabel("NN − exact" if col == 0 else "")
    axes[0, 0].legend(loc="upper right")
    fig.suptitle("Exact Black–Scholes vs unconstrained network (S=100, r=0.03, q=0, σ=0.20)")
    _caption(fig, "Top: call price across 801 strikes for the shortest, middle and longest "
                  "training maturity. Bottom: prediction error (network minus exact price).")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def training_loss(history, best_epoch, path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.semilogy(np.arange(1, len(history) + 1), history, color=SERIES[0], linewidth=1.2,
                label="Training MSE")
    best_loss = history[best_epoch - 1]
    ax.scatter([best_epoch], [best_loss], s=60, color=SERIES[1], zorder=5,
               edgecolors="white", linewidths=1.5,
               label=f"Selected checkpoint: epoch {best_epoch:,}, MSE {best_loss:.2e}")
    ax.set_xlabel("Epoch (full-batch Adam step)")
    ax.set_ylabel("MSE on standardised prices (log scale)")
    ax.set_title(f"Training loss over {len(history):,} epochs")
    ax.legend(loc="upper right")
    _caption(fig, "Mean-squared error of z-scored call prices over all 160 training "
                  "observations, recorded at the start of each epoch (before the update). "
                  "The selected checkpoint is the lowest-training-loss epoch.")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def strike_violations(K, mats, nn_grid, mono, conv, tol, path, model_label="") -> None:
    fig, axes = plt.subplots(3, 1, figsize=(10, 10.5), sharex=True)
    ax_p, ax_1, ax_2 = axes
    K_mid1 = K[:-1]          # first difference indexed at its left strike
    K_mid2 = K[1:-1]         # second difference indexed at its centre strike
    for j, T in enumerate(mats):
        c = SERIES[j]
        ax_p.plot(K, nn_grid[j], color=c, label=f"T = {T:g}")
        ax_1.plot(K_mid1, mono["diffs"][j], color=c, linewidth=1.2, label=f"T = {T:g}")
        ax_2.plot(K_mid2, conv["diffs"][j], color=c, linewidth=1.2, label=f"T = {T:g}")
        mm, cm = mono["mask"][j], conv["mask"][j]
        if mm.any():
            ax_p.scatter(K_mid1[mm], nn_grid[j][:-1][mm], marker="x", s=28, color=VIOLATION,
                         zorder=5, linewidths=1.2)
            ax_1.scatter(K_mid1[mm], mono["diffs"][j][mm], marker="x", s=28, color=VIOLATION,
                         zorder=5, linewidths=1.2)
        if cm.any():
            ax_p.scatter(K_mid2[cm], nn_grid[j][1:-1][cm], marker="+", s=34, color=VIOLATION,
                         zorder=5, linewidths=1.2)
            ax_2.scatter(K_mid2[cm], conv["diffs"][j][cm], marker="+", s=34, color=VIOLATION,
                         zorder=5, linewidths=1.2)
    for ax in (ax_1, ax_2):
        ax.axhline(0, color=MUTED, linewidth=0.8)
    # violation markers for the legend
    ax_p.scatter([], [], marker="x", color=VIOLATION, label="Monotonicity violation")
    ax_p.scatter([], [], marker="+", color=VIOLATION, label="Convexity violation")
    ax_p.legend(ncol=2, loc="upper right")
    ax_p.set_ylabel("Predicted call price")
    ax_p.set_title(f"(a) Network prices ({model_label})\nmonotonicity: "
                   f"{mono['violations']}/{mono['comparisons']}, convexity: "
                   f"{conv['violations']}/{conv['comparisons']} violations (tol {tol:g})")
    ax_1.set_ylabel("C(K[i+1]) − C(K[i])")
    ax_1.set_title("(b) First difference in strike (must be ≤ 0)")
    ax_2.set_ylabel("C(K[i+1]) − 2C(K[i]) + C(K[i−1])")
    ax_2.set_title("(c) Second difference in strike (must be ≥ 0)")
    ax_2.set_yscale("symlog", linthresh=1e-6)
    ax_2.set_xlabel("Strike K (currency units), ΔK = 0.1")
    _caption(fig, "Network predictions on 801 equally spaced strikes for each training "
                  "maturity. Crosses mark finite differences that breach the no-arbitrage "
                  "sign condition by more than the tolerance. Panel (c) uses a symmetric-log "
                  "y-axis (linear within ±1e-6) so small negative values remain visible.")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path)
    plt.close(fig)


def calendar_violations(K, mats, nn_grid, cal, tol, path, model_label="") -> None:
    fig, (ax_t, ax_d) = plt.subplots(2, 1, figsize=(10, 8.5))
    pick_strikes = [60.0, 80.0, 100.0, 120.0, 140.0]
    for n, k in enumerate(pick_strikes):
        i = int(np.argmin(np.abs(K - k)))
        ax_t.plot(mats, nn_grid[:, i], color=SERIES[n], marker="o", markersize=5,
                  label=f"K = {K[i]:g}")
        bad = cal["mask"][:, i]
        for j in np.nonzero(bad)[0]:
            ax_t.plot(mats[j:j + 2], nn_grid[j:j + 2, i], color=VIOLATION, linewidth=2.6)
    ax_t.set_xlabel("Maturity T (years)")
    ax_t.set_ylabel("Predicted call price")
    ax_t.set_xticks(mats)
    ax_t.set_title(f"(a) Network prices ({model_label}) at the five specified maturities, "
                   "selected strikes")
    ax_t.legend(ncol=5, loc="upper left")

    for j in range(len(mats) - 1):
        ax_d.plot(K, cal["diffs"][j], color=SERIES[j], linewidth=1.2,
                  label=f"C(T={mats[j + 1]:g}) − C(T={mats[j]:g})")
        m = cal["mask"][j]
        if m.any():
            ax_d.scatter(K[m], cal["diffs"][j][m], marker="x", s=28, color=VIOLATION, zorder=5)
    ax_d.scatter([], [], marker="x", color=VIOLATION, label="Calendar violation")
    ax_d.axhline(0, color=MUTED, linewidth=0.8)
    ax_d.set_xlabel("Strike K (currency units)")
    ax_d.set_ylabel("Adjacent-maturity difference")
    ax_d.set_title(f"(b) Calendar differences across 801 strikes (must be ≥ 0) — "
                   f"{cal['violations']}/{cal['comparisons']} violations (tol {tol:g})")
    lo, hi = ax_d.get_ylim()
    ax_d.set_ylim(min(lo, -0.1 * hi), hi * 1.45)   # headroom so the legend clears the curves
    ax_d.legend(ncol=2, loc="upper right")
    _caption(fig, "Calendar consistency for q = 0, r ≥ 0: a call price must not fall as "
                  "maturity grows at fixed strike. Checked only between adjacent pairs of the "
                  "five specified maturities, not between them. Violations would be drawn in "
                  "black.")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    fig.savefig(path)
    plt.close(fig)
