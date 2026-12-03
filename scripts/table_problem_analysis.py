"""scripts/table_problem_analysis.py — Tables 14, 15 and Fig. 13 (Section 5.5, problem characteristic analysis)

Usage
    python scripts/table_problem_analysis.py results/case3_desk_fan/problem_analysis_B20000_runs.csv

For each scenario, the run with the highest planned objective value (PlanF) among the 10 runs gives the best solution (Section 5.5).
  Table 14  planned profit, actual profit f (evaluated with the full model), k, V, C, V̄, B̄ and differences for the full model and the model ignoring damage propagation
  Table 15  two slices: r₃ varies (w = 0.15) and w varies (r₃ = 0.60)
  Fig. 13   heat map of k⋆ and F for the 36 (r₃, w) combinations (bold frame = base setting)
Output: <prefix>_tables.md, <prefix>_grid_kstar.csv, <prefix>_grid_F.csv, <prefix>_heatmap.png / .pdf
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

    # Table 14
    full, none = B.loc["ACC_FULL"], B.loc["ACC_NONE"]
    cols = ["PlanF", "TrueF", "kStar", "V", "C", "Vbar", "Bbar"]
    t14 = pd.DataFrame([full[cols], none[cols], none[cols] - full[cols]], index=["Full model", "Ignoring damage propagation", "Difference"])
    md += ["## Table 14  Effect of damage propagation on the best solution (Case 3)", "",
           "| Planning model | Planned profit | Actual profit f | k | V | C | V̄ | B̄ |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in t14.iterrows():
        f = lambda v, n: (f"{v:+.{n}f}" if name == "Difference" else f"{v:.{n}f}")
        k = int(round(r.kStar))
        md.append(f"| {name} | {f(r.PlanF, 3)} | {f(r.TrueF, 3)} | {f'{k:+d}' if name == 'Difference' else k} | {f(r.V, 2)} | {f(r.C, 2)} | "
                  f"{f(r.Vbar, 2)} | {f(r.Bbar, 2)} |")
    loss = (full.TrueF - none.TrueF) / abs(full.TrueF) * 100
    allWorse = (df[df.Scenario == "ACC_NONE"].TrueF < full.TrueF - 1e-9).sum()
    md += ["", f"Actual profit decreases by {full.TrueF - none.TrueF:.3f} ({loss:.2f}%); in {allWorse} of the {len(df[df.Scenario == 'ACC_NONE'])} "
               f"runs ignoring damage propagation, the actual profit is lower than that of the full model.", ""]

    # Table 15
    G = best_rows(df[df.Group == "GRID"]).copy()
    G["r3"] = G["r3"].round(2); G["w"] = G["w"].round(5)
    r3b, wb = round(float(full.r3), 2), round(float(full.w), 5)
    for title, sub, var in [(f"r₃ varies (w = {wb:g})", G[np.isclose(G.w, wb)], "r3"),
                            (f"w varies (r₃ = {r3b:.2f})", G[np.isclose(G.r3, r3b)], "w")]:
        sub = sub.sort_values(var)
        base = sub[np.isclose(sub[var], r3b if var == "r3" else wb)].TrueF.iloc[0]
        md += [f"## Table 15  {title}", "", f"| {var} | F | Change from base | k⋆ | V | C | V̄ | B̄ |", "|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for _, r in sub.iterrows():
            md.append(f"| {r[var]:g} | {r.TrueF:.3f} | {(r.TrueF - base) / abs(base) * 100:+.1f}% | {int(r.kStar)} | "
                      f"{r.V:.2f} | {r.C:.2f} | {r.Vbar:.2f} | {r.Bbar:.2f} |")
        md.append("")

    # Fig. 13
    K = G.pivot(index="r3", columns="w", values="kStar").sort_index(ascending=False)
    F = G.pivot(index="r3", columns="w", values="TrueF").sort_index(ascending=False)
    K.to_csv(pre + "_grid_kstar.csv"); F.to_csv(pre + "_grid_F.csv", float_format="%.4f")
    stable = df[df.Group == "GRID"].groupby("Scenario").kStar.nunique()
    md += [f"## Fig. 13  values of k⋆: {sorted(G.kStar.astype(int).unique())}; combinations whose 10 runs give the same k⋆: {int((stable == 1).sum())}/36", ""]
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
    ax.set_xlabel("Unit disassembly cost $w$", fontsize=12); ax.set_ylabel("Recycling value ratio $r_3$", fontsize=12)
    cb = fig.colorbar(im, ax=ax); cb.outline.set_visible(False)
    fig.savefig(pre + "_heatmap.png", dpi=1000, facecolor="white", bbox_inches="tight")
    fig.savefig(pre + "_heatmap.pdf", facecolor="white", bbox_inches="tight")
    print(f"saved {pre}_tables.md, _grid_*.csv, _heatmap.png / .pdf")


if __name__ == "__main__":
    main()
