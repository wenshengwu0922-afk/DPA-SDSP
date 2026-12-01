"""scripts/table_problem_analysis.py — 論文表 14、表 15、圖 13（4.5 節問題特性分析）

用法
    python scripts/table_problem_analysis.py results/case3_desk_fan/problem_analysis_B20000_runs.csv

每個情境取 10 次求解中規劃目標值（PlanF）最高者為該情境之最佳解（論文 4.5 節）。
  表 14  完整模型與「忽略損傷傳遞」之預測利潤、實際利潤 f（以完整模型評估）、k、V、C、V̄、B̄ 及差異
  表 15  r₃ 變動（w = 0.15）與 w 變動（r₃ = 0.60）兩個切面
  圖 13  36 個 (r₃, w) 組合之 k⋆ 與 F 熱力圖（粗框為基準設定）
輸出：<前綴>_tables.md、<前綴>_grid_kstar.csv、<前綴>_grid_F.csv、<前綴>_heatmap.png / .pdf
"""
import argparse

import numpy as np
import pandas as pd

from stats_common import paper_style


def best_rows(df):
    return df.loc[df.groupby("Scenario")["PlanF"].idxmax()].set_index("Scenario")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    a = ap.parse_args()
    df = pd.read_csv(a.runs)
    pre = a.runs[:-len("_runs.csv")] if a.runs.endswith("_runs.csv") else a.runs
    B = best_rows(df)
    md = []

    # 表 14
    full, none = B.loc["ACC_FULL"], B.loc["ACC_NONE"]
    cols = ["PlanF", "TrueF", "kStar", "V", "C", "Vbar", "Bbar"]
    t14 = pd.DataFrame([full[cols], none[cols], none[cols] - full[cols]], index=["完整模型", "忽略損傷傳遞", "差異"])
    md += ["## 表 14　損傷傳遞對最佳解之影響（案例 3）", "",
           "| 規劃模型 | 預測利潤 | 實際利潤 f | k | V | C | V̄ | B̄ |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in t14.iterrows():
        f = lambda v, n: (f"{v:+.{n}f}" if name == "差異" else f"{v:.{n}f}")
        k = int(round(r.kStar))
        md.append(f"| {name} | {f(r.PlanF, 3)} | {f(r.TrueF, 3)} | {f'{k:+d}' if name == '差異' else k} | {f(r.V, 2)} | {f(r.C, 2)} | "
                  f"{f(r.Vbar, 2)} | {f(r.Bbar, 2)} |")
    loss = (full.TrueF - none.TrueF) / abs(full.TrueF) * 100
    allWorse = (df[df.Scenario == "ACC_NONE"].TrueF < full.TrueF - 1e-9).sum()
    md += ["", f"實際利潤減少 {full.TrueF - none.TrueF:.3f}（{loss:.2f}%）；忽略損傷傳遞之 {len(df[df.Scenario == 'ACC_NONE'])} "
               f"次求解中，有 {allWorse} 次實際利潤低於完整模型。", ""]

    # 表 15
    G = best_rows(df[df.Group == "GRID"]).copy()
    G["r3"] = G["r3"].round(2); G["w"] = G["w"].round(5)
    r3b, wb = round(float(full.r3), 2), round(float(full.w), 5)
    for title, sub, var in [(f"r₃ 變動（w = {wb:g}）", G[np.isclose(G.w, wb)], "r3"),
                            (f"w 變動（r₃ = {r3b:.2f}）", G[np.isclose(G.r3, r3b)], "w")]:
        sub = sub.sort_values(var)
        base = sub[np.isclose(sub[var], r3b if var == "r3" else wb)].TrueF.iloc[0]
        md += [f"## 表 15　{title}", "", f"| {var} | F | 相對基準 | k⋆ | V | C | V̄ | B̄ |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in sub.iterrows():
            md.append(f"| {r[var]:g} | {r.TrueF:.3f} | {(r.TrueF - base) / abs(base) * 100:+.1f}% | {int(r.kStar)} | "
                      f"{r.V:.2f} | {r.C:.2f} | {r.Vbar:.2f} | {r.Bbar:.2f} |")
        md.append("")

    # 圖 13
    K = G.pivot(index="r3", columns="w", values="kStar").sort_index(ascending=False)
    F = G.pivot(index="r3", columns="w", values="TrueF").sort_index(ascending=False)
    K.to_csv(pre + "_grid_kstar.csv"); F.to_csv(pre + "_grid_F.csv", float_format="%.4f")
    stable = df[df.Group == "GRID"].groupby("Scenario").kStar.nunique()
    md += [f"## 圖 13　k⋆ 出現之值：{sorted(G.kStar.astype(int).unique())}；10 次求解得到相同 k⋆ 之組合：{int((stable == 1).sum())}/36", ""]
    open(pre + "_tables.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))

    plt = paper_style()
    fig, ax = plt.subplots(figsize=(6.0, 6.0 / 1.618))
    im = ax.imshow(F.to_numpy(), cmap="coolwarm", aspect="auto")
    for i in range(F.shape[0]):
        for j in range(F.shape[1]):
            ax.text(j, i, f"$k^\\star$ = {int(K.iat[i, j])}\n{F.iat[i, j]:.1f}", ha="center", va="center", fontsize=7.5)
    ax.set_xticks(np.arange(F.shape[1] + 1) - 0.5, minor=True); ax.set_yticks(np.arange(F.shape[0] + 1) - 0.5, minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2); ax.tick_params(which="minor", length=0)
    ax.set_xticks(range(F.shape[1])); ax.set_xticklabels([f"{w:g}" for w in F.columns])
    ax.set_yticks(range(F.shape[0])); ax.set_yticklabels([f"{r:.2f}" for r in F.index])
    ax.tick_params(direction="in", top=False, right=False)
    for s in ax.spines.values(): s.set_visible(False)
    bi, bj = list(F.index).index(r3b), list(F.columns).index(wb)
    ax.add_patch(plt.Rectangle((bj - 0.5, bi - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.8))
    ax.set_xlabel("Unit disassembly cost $w$", fontsize=12); ax.set_ylabel("Residue recovery ratio $r_3$", fontsize=12)
    cb = fig.colorbar(im, ax=ax); cb.outline.set_visible(False)
    fig.savefig(pre + "_heatmap.png", dpi=1000, facecolor="white", bbox_inches="tight")
    fig.savefig(pre + "_heatmap.pdf", facecolor="white", bbox_inches="tight")
    print(f"saved {pre}_tables.md, _grid_*.csv, _heatmap.png / .pdf")


if __name__ == "__main__":
    main()
