"""scripts/table_tuning.py — confirmation stage of the parameter tuning (Section 5.2) and Table 8

Usage
    python scripts/table_tuning.py results/case3_desk_fan/tuning [--budget 10000]

Procedure for the baselines (see apps/run_tuning.cpp)
  Stage 1 screening: grid search, seeds 1001–1010, ranked by mean
  Stage 2 confirmation: the top 5 screening configurations are rerun with seeds 2001–2030
    * Friedman test (seeds are blocks, the 5 configurations are treatments)
    * if Friedman p < 0.05, the highest-mean configuration is compared with the other 4 by the Wilcoxon signed-rank test (two-sided, paired by seed),
      with Holm adjustment; otherwise the p value column shows "—"
    * the configuration with the highest confirmation mean is selected (Table 8)
Output: <folder>/tuning_B<E>_tables.md, tuning_B<E>_selected.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from stats_common import METHOD_LABEL, METHOD_ORDER, fmt_p, friedman_p, holm, wilcoxon_p

STAGES = {"GA_DDQN": ["s1a", "s1b"], "QL_PSO": ["s1a", "s1b"], "QL_GA": ["grid"], "DMACO": ["grid"], "MBO_QL": ["grid"]}
STAGE_LABEL = {"grid": "full grid", "s1a": "1a search parameters", "s1b": "1b learning parameters"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--budget", type=int, default=10000)
    a = ap.parse_args()
    folder, B = Path(a.folder), a.budget
    md, sel = [f"# Parameter tuning results (Case 3, E_max = {B:,})", ""], []

    # number of configurations in the screening stage
    md += ["## Stage 1  Grid screening (seeds 1001–1010)", "", "| Method | Stage | Configurations | Rank-1 mean |", "|---|---|---:|---:|"]
    for m in METHOD_ORDER:
        for st in STAGES[m]:
            f = folder / f"{m}_{st}_B{B}_ranked.csv"
            if f.exists():
                r = pd.read_csv(f)
                md.append(f"| {METHOD_LABEL[m]} | {STAGE_LABEL[st]} | {len(r):,} | {r.Mean.iloc[0]:.3f} |")
    md.append("")

    # confirmation stage
    for m in METHOD_ORDER:
        f = folder / f"{m}_confirm_B{B}_runs.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        params = [c for c in d.columns if c not in ("ScreenRank", "Key", "Seed", "BestF", "kStar", "ConvCall")]
        P = d.pivot(index="Seed", columns="Key", values="BestF")
        info = d.drop_duplicates("Key").set_index("Key")
        P = P[info.sort_values("ScreenRank").index]                       # ties follow the screening rank
        mean = P.mean().round(10).sort_values(ascending=False, kind="stable")
        best = mean.index[0]
        p_fr = friedman_p(P)
        others = [k for k in mean.index if k != best]
        padj = dict(zip(others, holm([wilcoxon_p(P[k], P[best]) for k in others]))) if p_fr == p_fr and p_fr < 0.05 else {}
        md += [f"## Stage 2  Confirmation: {METHOD_LABEL[m]} (seeds 2001–2030)", "",
               "| Screening rank | " + " | ".join(params) + " | Mean | Std | Best | p value |",
               "|---:|" + "---:|" * len(params) + "---:|---:|---:|---:|"]
        for k in mean.index:
            row = info.loc[k]
            md.append(f"| {int(row.ScreenRank)} | " + " | ".join(f"{row[c]:g}" for c in params) +
                      f" | {P[k].mean():.3f} | {P[k].std(ddof=1):.3f} | {P[k].max():.3f} | {'—' if k == best else fmt_p(padj.get(k, float('nan')))} |")
        md += [f"| Friedman p = {fmt_p(p_fr)} |" + " |" * (len(params) + 4), ""]
        s = {"Method": m, **{c: info.loc[best, c] for c in params}, "ScreenRank": int(info.loc[best, "ScreenRank"]),
             "ConfirmMean": P[best].mean(), "ConfirmStd": P[best].std(ddof=1), "Friedman_p": p_fr}
        sel.append(s)

    md += ["## Selected parameters (Table 8)", ""]
    for s in sel:
        ps = ", ".join(f"{k} = {v:g}" for k, v in s.items() if k not in ("Method", "ScreenRank", "ConfirmMean", "ConfirmStd", "Friedman_p"))
        md.append(f"- **{METHOD_LABEL[s['Method']]}**: {ps} (screening rank {s['ScreenRank']}; confirmation mean {s['ConfirmMean']:.3f})")
    out = folder / f"tuning_B{B}_tables.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.DataFrame(sel).to_csv(folder / f"tuning_B{B}_selected.csv", index=False)
    print("\n".join(md))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
