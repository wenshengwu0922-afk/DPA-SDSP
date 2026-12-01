#!/usr/bin/env python3
"""
analyze_formal_compare.py -- formal comparison table (desk fan)

usage (in D:\\c++\\DDQN_Final_test)
    python ".\\analyze tool\\analyze_formal_compare.py" 40000
    python ".\\analyze tool\\analyze_formal_compare.py" 40000 --ref GA_DDQN --exclude GA_ONLY --dir .
    python ".\\analyze tool\\analyze_formal_compare.py" 5000 --dir case_fan --case "Ceiling fan"

reads   <dir>/formal_B<budget>_<ALG>.csv   (Config,Seed,BestF,...,TimeSec; one row per seed)
table   Best, Mean, SD, Worst, Friedman mean rank (1 = best), Wilcoxon signed-rank p vs the reference
        (two-sided, paired by seed, Holm-adjusted over all comparisons), mean wall-clock time per run
writes  <dir>/formal_B<budget>_compare_table.csv and _compare_table.md
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

ORDER = ["GA_DDQN", "QL_PSO", "QL_GA", "DMACO", "MBO_QL", "GA_ONLY", "RANDOM_50"]
LABEL = {"GA_DDQN": "GA+DDQN (proposed)", "QL_PSO": "QL-PSO", "QL_GA": "QL-GA",
         "DMACO": "DMACO", "MBO_QL": "MBO-QL", "GA_ONLY": "GA", "RANDOM_50": "GA+Random"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("budget", type=int, nargs="?", default=40000)
    ap.add_argument("--dir", default=".")
    ap.add_argument("--ref", default="GA_DDQN")
    ap.add_argument("--exclude", default="", help="comma-separated algorithms to leave out")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--case", default="Desk fan", help="case name for the table note")
    ap.add_argument("--conc", type=int, default=1, help="number of concurrent runs used for every algorithm")
    a = ap.parse_args()
    excl = {x.strip() for x in a.exclude.split(",") if x.strip()}

    frames = []
    for f in sorted(glob.glob(os.path.join(a.dir, f"formal_B{a.budget}_*.csv"))):
        try:
            d = pd.read_csv(f, comment="#")
        except Exception:
            continue
        if not {"Config", "Seed", "BestF", "TimeSec"} <= set(d.columns):
            continue                                   # not a per-seed result file
        d = d[["Config", "Seed", "BestF", "TimeSec"]].copy()
        alg = str(d["Config"].iloc[0])
        if alg in excl:
            continue
        print(f"{alg:10s} n={len(d):3d}  mean={d.BestF.mean():.4f}   <- {os.path.basename(f)}")
        frames.append(d)
    if not frames:
        sys.exit(f"no formal_B{a.budget}_<ALG>.csv files with Config/Seed/BestF/TimeSec in {a.dir}")
    df = pd.concat(frames).drop_duplicates(["Config", "Seed"], keep="last")

    F = df.pivot(index="Seed", columns="Config", values="BestF")
    T = df.pivot(index="Seed", columns="Config", values="TimeSec")
    algs = [x for x in ORDER if x in F.columns] + sorted(x for x in F.columns if x not in ORDER)
    if a.ref not in algs:
        sys.exit(f"reference '{a.ref}' not found; algorithms: {algs}")
    full = F[algs].dropna()
    if len(full) < len(F):
        print(f"WARNING: {len(F) - len(full)} seed(s) missing in some algorithm -> dropped; "
              f"tests use the {len(full)} common seeds")
    n, k = len(full), len(algs)

    # Friedman over all algorithms (blocks = seeds); rank 1 = best (largest F)
    ranks = full.rank(axis=1, ascending=False, method="average").mean()
    tied = bool(np.allclose(full.to_numpy(), full.to_numpy()[:, :1]))      # every algorithm equal on every seed
    if k >= 3 and not tied:
        chi2, p_fr = stats.friedmanchisquare(*[full[c].to_numpy() for c in algs])
    else:
        chi2, p_fr = np.nan, 1.0

    # Wilcoxon vs reference, Holm over the k-1 comparisons
    others = [c for c in algs if c != a.ref]
    raw = []
    for c in others:
        d = full[c] - full[a.ref]
        if np.allclose(d, 0):
            raw.append(1.0)
        else:
            raw.append(float(stats.wilcoxon(full[c], full[a.ref], zero_method="wilcox",
                                            alternative="two-sided").pvalue))
    holm = dict(zip(others, multipletests(raw, method="holm")[1])) if others else {}

    rows = []
    for c in algs:
        f = F[c].dropna()
        rows.append({
            "Algorithm": LABEL.get(c, c), "Key": c, "N": len(f),
            "Best": f.max(), "Mean": f.mean(), "SD": f.std(ddof=1), "Worst": f.min(),
            "FriedmanRank": ranks[c],
            "Wilcoxon_p_Holm": np.nan if c == a.ref else holm[c],
            "Better_vs_ref": "" if c == a.ref else
                ("tie" if abs(full[a.ref].mean() - full[c].mean()) <= 1e-9 else
                 "ref better" if full[a.ref].mean() > full[c].mean() else "ref worse"),
            "MeanTime_s": T[c].dropna().mean(),
        })
    tab = pd.DataFrame(rows)
    pre = os.path.join(a.dir, f"formal_B{a.budget}")
    tab.to_csv(pre + "_compare_table.csv", index=False, float_format="%.6f")

    def fp(p):
        if pd.isna(p):
            return "Ref."
        s = "<0.001" if p < 0.001 else f"{p:.3f}"
        return f"**{s}**" if p < a.alpha else s

    md = ["| Algorithm | Best | Mean | SD | Worst | Friedman rank | Wilcoxon p (Holm) | Time (s) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in tab.iterrows():
        name = f"**{r.Algorithm}**" if r.Key == a.ref else r.Algorithm
        md.append(f"| {name} | {r.Best:.3f} | {r.Mean:.3f} | {r.SD:.3f} | {r.Worst:.3f} | "
                  f"{r.FriedmanRank:.2f} | {fp(r.Wilcoxon_p_Holm)} | {r.MeanTime_s:.2f} |")
    fr = ("all algorithms returned the same F on every seed (Friedman test not applicable)" if tied
          else f"Friedman test: chi2 = {chi2:.2f}, df = {k - 1}, p = {p_fr:.3g}; mean rank 1 = best")
    note = (f"{a.case} case, NFE = {a.budget}, {n} runs per algorithm (common seeds). {fr}. "
            f"Wilcoxon signed-rank vs {LABEL.get(a.ref, a.ref)}, two-sided, paired by seed, "
            f"Holm-adjusted over {len(others)} comparisons; bold = p < {a.alpha}. "
            f"Time = mean wall-clock seconds per run; every run is single-threaded and all algorithms "
            + ("were run one at a time on the same machine." if a.conc == 1
               else f"were run as {a.conc} concurrent runs on the same machine."))
    with open(pre + "_compare_table.md", "w", encoding="utf-8") as o:
        o.write("\n".join(md) + "\n\n" + note + "\n")
    print("\n" + "\n".join(md) + "\n\n" + note)
    worse_ref = [r.Key for _, r in tab.iterrows() if r.Better_vs_ref == "ref worse"]
    if worse_ref:
        print(f"\nNOTE: the reference has a LOWER mean than: {', '.join(worse_ref)}")
    if tied:
        print("\nNOTE: all algorithms tie on every seed at this budget -> the table cannot separate them; "
              "use a smaller budget or report ConvCall (NFE to the final best).")
    print(f"\nsaved: {pre}_compare_table.csv / .md")


if __name__ == "__main__":
    main()
