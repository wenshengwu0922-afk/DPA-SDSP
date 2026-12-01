import sys, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import glob
for p in glob.glob("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"):
    fm.fontManager.addfont(p)
plt.rcParams.update({"font.family": ["Microsoft JhengHei", "Noto Sans CJK JP", "DejaVu Sans"],
                     "axes.unicode_minus": False})
CSV = sys.argv[1]
OUT = sys.argv[2] if len(sys.argv) > 2 else "ablation_F_strip"
FAIL, BKS = 371.0, 373.789922
ORDER = [("V5_DDQN", "GA+DDQN"), ("NO_STATE_DDQN", "無狀態"), ("RANDOM_50", "隨機選擇"), ("A2_ONLY", "僅 A2"),
         ("A1_ONLY", "僅 A1"), ("GA_ONLY", "GA 骨架"), ("V5_NO_S05", "移除 s₃"), ("V5_NO_REL", "移除 s₁"),
         ("V5_NO_S28", "移除 s₂")]
d = pd.read_csv(CSV)
d = d[d.Config.isin([k for k, _ in ORDER])]
fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), sharey=True, gridspec_kw={"width_ratios": [1.3, 1]})
rng = np.random.default_rng(0)
for ax, (lo, hi), ttl in zip(axes, [(340, 375), (370.0, 374.0)], ["(a) 全部執行", "(b) 放大 370–374"]):
    for y, (k, lab) in enumerate(ORDER):
        f = d.loc[d.Config == k, "BestF"].to_numpy()
        yy = len(ORDER) - 1 - y + rng.uniform(-0.18, 0.18, len(f))
        fail = f < FAIL - 1e-9
        hit = f >= BKS - 1e-6
        mid = ~fail & ~hit
        ax.scatter(f[mid], yy[mid], s=14, c="#4A90D9", alpha=.7, lw=0)
        ax.scatter(f[fail], yy[fail], s=14, c="#D9534F", alpha=.8, lw=0)
        ax.scatter(f[hit], yy[hit], s=26, c="#2E8B57", marker="*", lw=0)
    ax.axvline(FAIL, color="#D9534F", ls="--", lw=1.2)
    ax.axvline(BKS, color="#2E8B57", ls="-", lw=1.2)
    ax.axhline(2.5, color="gray", lw=.6)
    ax.set_xlim(lo, hi); ax.set_title(ttl, fontsize=12); ax.set_xlabel("F（單次執行之最終利潤）", fontsize=11)
    ax.grid(axis="x", alpha=.3)
axes[0].set_yticks(range(len(ORDER))); axes[0].set_yticklabels([lab for _, lab in ORDER][::-1], fontsize=11)
lo_gap = d.BestF[d.BestF < FAIL].max(); hi_gap = d.BestF[d.BestF >= FAIL].min()
axes[0].axvspan(lo_gap, hi_gap, color="#F2C94C", alpha=.25, lw=0)
axes[0].text((lo_gap + hi_gap) / 2, -0.75, "空白\n區間", ha="center", va="bottom", fontsize=9, color="#8A6D00")
axes[0].text(FAIL - .3, len(ORDER) - 1.45, "失敗門檻\n371", color="#D9534F", ha="right", va="top", fontsize=10)
axes[1].text(BKS - .08, 3.35, f"BKS {BKS:.3f}", color="#2E8B57", ha="right", va="center", fontsize=10)
axes[1].text(FAIL + .05, len(ORDER) - 1.45, "失敗門檻 371", color="#D9534F", ha="left", va="top", fontsize=10)
axes[0].set_ylim(-0.8, len(ORDER) - 0.4)
from matplotlib.lines import Line2D
h = [Line2D([], [], marker="o", ls="", c="#D9534F", label="失敗（F < 371）"),
     Line2D([], [], marker="o", ls="", c="#4A90D9", label="371 ≤ F < BKS"),
     Line2D([], [], marker="*", ls="", c="#2E8B57", ms=9, label="達到 BKS")]
fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(.5, -.01))
fig.tight_layout(rect=(0, .05, 1, 1))
for ext in ("png", "pdf"): fig.savefig(f"{OUT}.{ext}", dpi=300)
print(d.groupby("Config").BestF.agg(["count", "mean", "min"]).round(3))
print(f"失敗群最高 F = {lo_gap:.3f}；非失敗群最低 F = {hi_gap:.3f}；門檻在此區間內任一值，失敗次數皆相同")
