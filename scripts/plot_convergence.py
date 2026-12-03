"""scripts/plot_convergence.py — 論文圖 10、圖 11（平均收斂曲線）

用法
    python scripts/plot_convergence.py results/case2_ceiling_fan --budget 2000      # 圖 10
    python scripts/plot_convergence.py results/case3_desk_fan    --budget 40000     # 圖 11

收斂曲線為各評估次數（NFE）下，30 次執行之歷史最佳目標值的平均（論文 5.3 節）。
讀取 convergence_curve/formal_B<E_max>_<方法>_convergence.csv（每次評估一列）。
輸出：<資料夾>/convergence_B<E_max>.png（1000 dpi）、.pdf 與 _mean.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from stats_common import METHOD_LABEL, METHOD_ORDER, paper_style, style_axes

STYLE = {  # 論文圖表規範：方法配色與線型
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
    ax.set_ylim(lo, hi + 0.25 * (hi - lo))                   # 上方留約 20% 給圖例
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
