#!/usr/bin/env python3
"""
analyze_sensitivity.py -- tables and figures for deskfan_sensitivity.exe

usage (in D:\\c++\\DDQN_Final_test)
    python ".\\analyze tool\\analyze_sensitivity.py" sensitivity\\sens_B20000_runs.csv

per scenario the reported plan = the best of the seeds (the planner's best: highest PlanF)
writes  <prefix>_report.md          Table 1 accumulated damage, Table 2 r3 sweep, Table 3 w sweep
        <prefix>_grid_kstar.csv / _grid_F.csv   r3 x w grids
        <prefix>_heatmap.png (+ .pdf)           k* and best F over r3 x w
        <prefix>_sweeps.png (+ .pdf)            one-way sweeps (F and k*)
"""
import argparse
import os

import numpy as np
import pandas as pd
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def best_rows(df):
    i = df.groupby("Scenario")["PlanF"].idxmax()
    return df.loc[i].set_index("Scenario")


def md(t, fmt):
    cols = list(t.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---:|" * len(cols)]
    for _, r in t.iterrows():
        out.append("| " + " | ".join(fmt.get(c, "{}").format(r[c]) for c in cols) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    a = ap.parse_args()
    df = pd.read_csv(a.runs)
    pre = a.runs[:-len("_runs.csv")] if a.runs.endswith("_runs.csv") else os.path.splitext(a.runs)[0]
    bad = int((df.SeqCheck != "OK").sum())
    B = best_rows(df)
    rep = [f"# Desk fan problem experiments ({os.path.basename(a.runs)})", "",
           f"- seeds per scenario: {df.groupby('Scenario').size().iloc[0]}; plan = best seed of each scenario",
           f"- decoded-sequence check: {'all OK' if bad == 0 else f'{bad} MISMATCH rows'}", ""]

    # ---------------- Table 1: accumulated damage ----------------
    full, none = B.loc["ACC_FULL"], B.loc["ACC_NONE"]
    fs = df[df.Scenario == "ACC_FULL"].set_index("Seed")["TrueF"]
    ns = df[df.Scenario == "ACC_NONE"].set_index("Seed")["TrueF"].loc[fs.index]
    d = fs - ns
    p = stats.wilcoxon(fs, ns).pvalue if not np.allclose(d, 0) else 1.0
    t1 = pd.DataFrame([
        {"Model used for planning": "With accumulated damage (full)", "Planned F": full.PlanF,
         "F under full model": full.TrueF, "k*": int(full.kStar), "Loss vs full (%)": 0.0},
        {"Model used for planning": "Without accumulated damage (pi = 0)", "Planned F": none.PlanF,
         "F under full model": none.TrueF, "k*": int(none.kStar),
         "Loss vs full (%)": (full.TrueF - none.TrueF) / abs(full.TrueF) * 100},
    ])
    rep += ["## Table 1  Value of modelling accumulated damage", "",
            md(t1, {"Planned F": "{:.3f}", "F under full model": "{:.3f}", "Loss vs full (%)": "{:.2f}"}), "",
            f"Planned F = objective the planner believes; F under full model = the same plan "
            f"(same sequence, same stop k) evaluated with accumulated damage. "
            f"Per seed: mean loss = {d.mean():.3f} (SD {d.std(ddof=1):.3f}), "
            f"Wilcoxon signed-rank p = {p:.3g}, plans worse on {(d > 1e-9).sum()}/{len(d)} seeds.", ""]

    # ---------------- grid ----------------
    g = df[df.Group == "GRID"]
    G = best_rows(g)
    G["r3"] = G["r3"].round(2)
    G["w"] = G["w"].round(5)
    kgrid = G.pivot(index="r3", columns="w", values="kStar").sort_index(ascending=False)
    fgrid = G.pivot(index="r3", columns="w", values="TrueF").sort_index(ascending=False)
    kgrid.to_csv(pre + "_grid_kstar.csv")
    fgrid.to_csv(pre + "_grid_F.csv", float_format="%.4f")
    r3b = float(full.r3)
    wb = float(full.w)
    cols = ["F", "k*", "Revenue", "DisCost", "Residual", "ExpDestructive"]
    fmt = {"F": "{:.3f}", "Revenue": "{:.2f}", "DisCost": "{:.2f}", "Residual": "{:.2f}",
           "ExpDestructive": "{:.2f}", "r3": "{:.2f}", "w": "{:.4f}", "k*": "{:.0f}"}

    def sweep(rows, var):
        t = rows.rename(columns={"TrueF": "F", "kStar": "k*"})[[var] + cols].sort_values(var)
        return t

    sr3 = sweep(G[np.isclose(G.w, wb)], "r3")
    sw = sweep(G[np.isclose(G.r3, r3b)], "w")
    rep += ["## Table 2  Residue recovery ratio r3 (w = %.4f)" % wb, "", md(sr3, fmt), "",
            "## Table 3  Unit disassembly cost w (r3 = %.2f)" % r3b, "", md(sw, fmt), "",
            "Revenue = expected recovery value of the removed parts; DisCost = expected disassembly cost; "
            "Residual = expected residue value; F = Revenue - DisCost + Residual; "
            "ExpDestructive = expected number of destructive removals before k*.", "",
            "## Grid  k* over r3 (rows) x w (columns)", "", md(kgrid.reset_index().rename(columns=lambda c: c if c == "r3" else f"w={c:.4g}"),
                                    {"r3": "{:.2f}", **{f"w={c:.4g}": "{:.0f}" for c in kgrid.columns}}), ""]
    with open(pre + "_report.md", "w", encoding="utf-8") as o:
        o.write("\n".join(rep) + "\n")
    print("\n".join(rep))

    # ---------------- figures ----------------
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, M, title, f in [(axes[0], kgrid, "Optimal stopping point k*", "{:.0f}"),
                            (axes[1], fgrid, "Best expected profit F", "{:.1f}")]:
        im = ax.imshow(M.to_numpy(), cmap="Blues", aspect="auto")
        ax.set_xticks(range(M.shape[1]))
        ax.set_xticklabels([f"{c:.3g}" for c in M.columns])
        ax.set_yticks(range(M.shape[0]))
        ax.set_yticklabels([f"{r:.2f}" for r in M.index])
        ax.set_xlabel("Unit disassembly cost w")
        ax.set_ylabel("Residue recovery ratio r3")
        ax.set_title(title, loc="left", fontsize=9)
        v = M.to_numpy()
        mid = (np.nanmax(v) + np.nanmin(v)) / 2
        for i in range(v.shape[0]):
            for j in range(v.shape[1]):
                ax.text(j, i, f.format(v[i, j]), ha="center", va="center", fontsize=7.5,
                        color="white" if v[i, j] > mid else "#1a1a19")
        for s in ax.spines.values():
            s.set_visible(False)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(pre + "_heatmap.png", dpi=300)
    fig.savefig(pre + "_heatmap.pdf")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(10, 5.6), sharex="col")
    for col, (t, var, lab) in enumerate([(sr3, "r3", "Residue recovery ratio r3"),
                                         (sw, "w", "Unit disassembly cost w")]):
        a1, a2 = axes[0][col], axes[1][col]
        a1.plot(t[var], t["F"], "-o", color="#2a78d6", linewidth=2, markersize=5)
        a1.set_ylabel("Best expected profit F")
        a2.step(t[var], t["k*"], where="mid", color="#2a78d6", linewidth=1.5)
        a2.plot(t[var], t["k*"], "o", color="#2a78d6", markersize=5)
        a2.set_ylabel("Optimal stopping point k*")
        a2.set_xlabel(lab)
        for ax in (a1, a2):
            ax.grid(True, color="#e6e6e3", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(pre + "_sweeps.png", dpi=300)
    fig.savefig(pre + "_sweeps.pdf")
    plt.close(fig)
    print(f"\nsaved: {pre}_report.md, _grid_kstar.csv, _grid_F.csv, _heatmap.png/.pdf, _sweeps.png/.pdf")


if __name__ == "__main__":
    main()
