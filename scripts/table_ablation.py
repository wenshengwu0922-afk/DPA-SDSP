"""scripts/table_ablation.py — Table 13 and Fig. 12 (Section 5.4, ablation analysis)

Usage
    python scripts/table_ablation.py results/case3_desk_fan/ablation_B10000_runs.csv

Mean, Std, failures (F < 371), and BKS hits (F >= 373.78992) of the 50 runs of each variant;
the component group and the state group are separate test families: if the within-family Friedman test gives p < 0.05, each variant is compared with GA+DDQN
by the Wilcoxon signed-rank test (two-sided, paired by seed) with Holm adjustment within the family; otherwise the p value column shows "—".
Fig. 12: distribution of the final objective values of the 50 runs of each variant; the empty interval 368–371 is shaded gray.
Output: <prefix>_table.md / .csv, <prefix>_distribution.png / .pdf
"""
import argparse

import numpy as np
import pandas as pd

from stats_common import fmt_p, friedman_p, holm, paper_style, style_axes, wilcoxon_p

FAIL_F = 371.0          # failure threshold (Section 5.4)
BKS_F = 373.78992       # BKS of Case 3 (Table 6: 373.7899)
REF = "GA_DDQN"
GROUPS = {
    "Component": [("GA_DDQN", "GA+DDQN", "DDQN selects from 𝒜={A1,A2}"), ("NO_STATE", "No state", "s̃ ≡ 0"),
             ("RANDOM_50", "Random selection", "A1, A2 with 50% probability each"), ("ONLY_A2", "A2 only", "𝒜={A2}"),
             ("ONLY_A1", "A1 only", "𝒜={A1}"), ("GA_ONLY", "GA backbone", "p_ls = 0")],
    "State": [("DROP_S3", "Drop s₃", "s = [s₁,s₂]"), ("DROP_S1", "Drop s₁", "s = [s₂,s₃]"),
             ("DROP_S2", "Drop s₂", "s = [s₁,s₃]")],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    a = ap.parse_args()
    d = pd.read_csv(a.runs)
    P = d.pivot(index="Seed", columns="Variant", values="BestF")
    pre = a.runs[:-len("_runs.csv")] if a.runs.endswith("_runs.csv") else a.runs
    rows = []
    md = ["| Group | Variant | Setting | Mean | Std | Failures | BKS hits | p value |", "|---|---|---|---:|---:|---:|---:|---:|"]
    for grp, members in GROUPS.items():
        names = [k for k, _, _ in members if k in P.columns]
        fam = [REF] + [k for k in names if k != REF]
        p_fr = friedman_p(P[fam])
        others = [k for k in fam if k != REF]
        padj = dict(zip(others, holm([wilcoxon_p(P[k], P[REF]) for k in others]))) if (not np.isnan(p_fr) and p_fr < 0.05) else {}
        for k, lab, setting in members:
            if k not in P.columns:
                continue
            f = P[k]
            r = {"Group": grp, "Variant": lab, "Setting": setting, "Mean": f.mean(), "Std": f.std(ddof=1),
                 "Fail": int((f < FAIL_F).sum()), "BKS_hits": int((f >= BKS_F).sum()),
                 "p_Holm": padj.get(k, float("nan")), "Family_Friedman_p": p_fr, "N": len(f)}
            rows.append(r)
            md.append(f"| {grp} | {lab} | {setting} | {r['Mean']:.3f} | {r['Std']:.3f} | {r['Fail']} | {r['BKS_hits']} | "
                      f"{'—' if k == REF else fmt_p(r['p_Holm'])} |")
        md.append(f"| {grp} group Friedman p = {fmt_p(p_fr)} |  |  |  |  |  |  |  |")
    pd.DataFrame(rows).to_csv(pre + "_table.csv", index=False, float_format="%.6f")
    open(pre + "_table.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    print("\n".join(md))

    # Fig. 12
    plt = paper_style()
    order = [k for g in GROUPS.values() for k, _, _ in g if k in P.columns]
    labels = {"GA_DDQN": "GA+DDQN", "NO_STATE": "No state", "RANDOM_50": "Random 50%", "ONLY_A2": "A2 only",
              "ONLY_A1": "A1 only", "GA_ONLY": "GA only", "DROP_S3": "Drop $s_3$", "DROP_S1": "Drop $s_1$", "DROP_S2": "Drop $s_2$"}
    fig, ax = plt.subplots(figsize=(6.0, 6.0 / 1.618))
    rng = np.random.default_rng(0)
    ax.axvspan(368.0, 371.0, color="#D9D9D9", lw=0, label="No runs (368–371)")
    for y, k in enumerate(order[::-1]):
        f = P[k].to_numpy()
        yy = y + rng.uniform(-0.18, 0.18, len(f))
        hit = f >= BKS_F
        ax.scatter(f[~hit], yy[~hit], s=12, c="#1F5AA6", alpha=0.7, lw=0)
        ax.scatter(f[hit], yy[hit], s=22, c="#D55E00", marker="*", lw=0, zorder=3)
    ax.scatter([], [], s=12, c="#1F5AA6", label="Run")
    ax.scatter([], [], s=22, c="#D55E00", marker="*", label="Reached BKS")
    style_axes(ax)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[k] for k in order[::-1]], fontsize=10)
    ax.set_ylim(-0.6, len(order) + 1.2)
    ax.set_xlabel("Final objective value $F$", fontsize=12)
    leg = ax.legend(loc="upper center", ncol=3, fontsize=10, frameon=True, fancybox=False, edgecolor="black", framealpha=1.0)
    leg.get_frame().set_linewidth(0.8)
    fig.savefig(pre + "_distribution.png", dpi=1000, facecolor="white", bbox_inches="tight")
    fig.savefig(pre + "_distribution.pdf", facecolor="white", bbox_inches="tight")
    print(f"saved {pre}_table.md / .csv, {pre}_distribution.png / .pdf")


if __name__ == "__main__":
    main()
