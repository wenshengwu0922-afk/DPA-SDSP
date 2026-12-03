"""scripts/table_comparison.py — Tables 10–12 (Section 5.3, algorithm comparison)

Usage
    python scripts/table_comparison.py results/case3_desk_fan [--budgets 10000 20000 40000]

Reads formal_B<E_max>_<method>.csv written by run_comparison and computes for each E_max:
  Best, Mean, Std, Worst (maximum, mean, sample standard deviation, and minimum of the best objective values of 30 runs),
  the Friedman mean rank Rank; if the Friedman test gives p < 0.05, GA+DDQN is compared with each baseline by the Wilcoxon signed-rank test
  (two-sided, paired by seed), with Holm adjustment over the four comparisons. No test is applied when all five methods give identical results (note of Table 10).
Output: <folder>/table_comparison.md and .csv
"""
import argparse
import re
from pathlib import Path

import pandas as pd

from stats_common import METHOD_LABEL, METHOD_ORDER, fmt_p, friedman_mean_rank, friedman_p, holm, wilcoxon_p


def load(folder: Path, budget: int) -> pd.DataFrame:
    cols = {}
    for m in METHOD_ORDER:
        f = folder / f"formal_B{budget}_{m}.csv"
        if f.exists():
            d = pd.read_csv(f)
            cols[m] = d.set_index("Seed")["BestF"]
    return pd.DataFrame(cols)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--budgets", type=int, nargs="*")
    a = ap.parse_args()
    folder = Path(a.folder)
    budgets = a.budgets or sorted({int(re.search(r"formal_B(\d+)_", p.name).group(1)) for p in folder.glob("formal_B*_*.csv")})
    rows, md = [], ["| E_max | Method | Best | Mean | Std | Worst | Rank | p value |", "|---:|---|---:|---:|---:|---:|---:|---:|"]
    for b in budgets:
        P = load(folder, b).dropna()
        if P.empty:
            continue
        ranks = friedman_mean_rank(P)
        p_fr = friedman_p(P)
        ref = "GA_DDQN"
        others = [m for m in P.columns if m != ref]
        test = (ref in P.columns) and not pd.isna(p_fr) and p_fr < 0.05
        p_holm = dict(zip(others, holm([wilcoxon_p(P[m], P[ref]) for m in others]))) if test else {}
        for m in P.columns:
            f = P[m]
            r = {"E_max": b, "Method": METHOD_LABEL[m], "Best": f.max(), "Mean": f.mean(), "Std": f.std(ddof=1),
                 "Worst": f.min(), "Rank": ranks[m], "p_Holm": p_holm.get(m, float("nan")), "Friedman_p": p_fr, "N": len(f)}
            rows.append(r)
            md.append(f"| {b:,} | {r['Method']} | {r['Best']:.3f} | {r['Mean']:.3f} | {r['Std']:.3f} | {r['Worst']:.3f} | "
                      f"{r['Rank']:.2f} | {fmt_p(r['p_Holm'])} |")
        md.append(f"|  | Friedman test p = {fmt_p(p_fr)} (N = {len(P)}) |  |  |  |  |  |  |")
    out = pd.DataFrame(rows)
    out.to_csv(folder / "table_comparison.csv", index=False, float_format="%.6f")
    (folder / "table_comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
