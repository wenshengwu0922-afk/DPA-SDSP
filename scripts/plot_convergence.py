"""scripts/plot_convergence.py — Figs. 10 and 11 (mean convergence curves)

Usage
    python scripts/plot_convergence.py results/case2_ceiling_fan --budget 2000      # Fig. 10
    python scripts/plot_convergence.py results/case3_desk_fan    --budget 40000     # Fig. 11

The convergence curve is the mean, over 30 runs, of the best-so-far objective value at each number of evaluations (NFE) (Section 5.3).
Reads convergence_curve/formal_B<E_max>_<method>_convergence.csv (one row per evaluation).
Output: <folder>/convergence_B<E_max>.png (1000 dpi), .pdf and _mean.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stats_common import METHOD_LABEL, METHOD_ORDER, paper_style, style_axes

STYLE = {  # figure style: color and line type of each method
    "GA_DDQN": ("#1F5AA6", "-", 2.0), "QL_PSO": ("#D55E00", "--", 1.4), "QL_GA": ("#009E73", "-.", 1.4),
    "DMACO": ("#E69F00", ":", 1.8), "MBO_QL": ("#CC79A7", (0, (5, 1, 1, 1, 1, 1)), 1.4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--budget", type=int, required=True)
    a = ap.parse_args()
    folder = Path(a.folder)
    plt = paper_style()
    mean = {"NFE": np.arange(1, a.budget + 1)}
    fig, ax = plt.subplots(figsize=(6.0, 6.0 / 1.618))
    lo = np.inf
    for m in METHOD_ORDER:
        f = folder / "convergence_curve" / f"formal_B{a.budget}_{m}_convergence.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        w = d.pivot(index="NFE", columns="Seed", values="BestF")
        c = w.mean(axis=1)
        mean[m] = c.to_numpy()
        col, ls, lw = STYLE[m]
        ax.plot(c.index, c.to_numpy(), color=col, linestyle=ls, linewidth=lw, label=METHOD_LABEL[m])
        lo = min(lo, float(c.iloc[min(len(c) - 1, a.budget // 20)]))
    style_axes(ax)
    ax.set_xlim(0, a.budget)
    hi = max(np.nanmax(v) for k, v in mean.items() if k != "NFE")
    ax.set_ylim(lo, hi + 0.25 * (hi - lo))                   # leave about 20% at the top for the legend
    ax.set_xlabel("Number of function evaluations (NFE)", fontsize=12)
    ax.set_ylabel("Mean best objective value", fontsize=12)
    ax.xaxis.set_major_formatter(plt.matplotlib.ticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
    leg = ax.legend(loc="upper center", ncol=3, fontsize=10, frameon=True, fancybox=False, edgecolor="black", framealpha=1.0)
    leg.get_frame().set_linewidth(0.8)
    pre = folder / f"convergence_B{a.budget}"
    fig.savefig(f"{pre}.png", dpi=1000, facecolor="white", bbox_inches="tight")
    fig.savefig(f"{pre}.pdf", facecolor="white", bbox_inches="tight")
    pd.DataFrame(mean).to_csv(f"{pre}_mean.csv", index=False, float_format="%.6f")
    print(f"saved {pre}.png / .pdf / _mean.csv")


if __name__ == "__main__":
    main()
