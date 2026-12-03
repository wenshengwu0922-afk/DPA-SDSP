"""scripts/stats_common.py — 第 5 章共用之統計方法與圖表格式

統計方法（論文 5.3 節、5.4 節）
  * Friedman 檢定：各 seed 為區組，方法（或變體）為處理
  * Friedman 平均排名：依各 seed 之目標值由高至低排名，同分取平均名次
  * Wilcoxon 符號等級檢定：雙尾、依 seed 配對、zero_method = "wilcox"（差值為 0 者剔除）
  * Holm 法校正 p 值
  * p 值三位小數，小於 0.001 寫 <0.001；不以星號標示顯著性

圖表格式（論文圖 10–13）：STIX 字型、黃金比例、刻度朝內且只在左下、圖例於圖內上方加框。
"""
import numpy as np
import pandas as pd
from scipy import stats

METHOD_ORDER = ["GA_DDQN", "QL_PSO", "QL_GA", "DMACO", "MBO_QL"]
METHOD_LABEL = {"GA_DDQN": "GA+DDQN", "QL_PSO": "QL-PSO", "QL_GA": "QL-GA", "DMACO": "DMACO", "MBO_QL": "MBO-QL"}


def friedman_mean_rank(P: pd.DataFrame) -> pd.Series:
    """P：列 = seed、欄 = 方法；回傳各方法之 Friedman 平均排名（高者排 1）。"""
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
