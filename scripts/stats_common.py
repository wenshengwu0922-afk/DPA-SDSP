"""scripts/stats_common.py — statistical methods and figure style shared by Section 5

Statistical methods (Sections 5.3 and 5.4)
  * Friedman test: seeds are blocks, methods (or variants) are treatments
  * Friedman mean rank: rank by objective value within each seed (highest = 1), ties get the average rank
  * Wilcoxon signed-rank test: two-sided, paired by seed, zero_method = "wilcox" (zero differences are dropped)
  * Holm adjustment of p values
  * p values with three decimals, values below 0.001 written as <0.001; significance is not marked with asterisks

Figure style (Figs. 10–13): STIX font, golden ratio, inward ticks on the left and bottom only, framed legend at the top inside the axes.
"""
import numpy as np
import pandas as pd
from scipy import stats

METHOD_ORDER = ["GA_DDQN", "QL_PSO", "QL_GA", "DMACO", "MBO_QL"]
METHOD_LABEL = {"GA_DDQN": "GA+DDQN", "QL_PSO": "QL-PSO", "QL_GA": "QL-GA", "DMACO": "DMACO", "MBO_QL": "MBO-QL"}


def friedman_mean_rank(P: pd.DataFrame) -> pd.Series:
    """P: rows = seeds, columns = methods; returns the Friedman mean rank of each method (highest value = rank 1)."""
    return P.rank(axis=1, method="average", ascending=False).mean()


def friedman_p(P: pd.DataFrame) -> float:
    if P.shape[1] < 3 or np.allclose(P.to_numpy(), P.to_numpy()[:, :1]):
        return float("nan")
    return float(stats.friedmanchisquare(*[P[c].to_numpy() for c in P.columns]).pvalue)


def wilcoxon_p(x, y) -> float:
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.allclose(d, 0.0):
        return 1.0
    return float(stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided").pvalue)


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = len(p)
    adj = np.empty(m)
    running = 0.0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i])
        adj[i] = min(1.0, running)
    return adj


def fmt_p(p) -> str:
    if p is None or (isinstance(p, float) and np.isnan(p)):
        return "—"
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def paper_style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "STIXGeneral", "mathtext.fontset": "stix", "pdf.fonttype": 42})
    return plt


def style_axes(ax):
    for s in ax.spines.values():
        s.set_visible(True); s.set_color("black"); s.set_linewidth(0.9)
    ax.tick_params(direction="in", top=False, right=False, labelsize=11, length=4)
    ax.grid(False)
    ax.set_facecolor("white")
