#!/usr/bin/env python3
"""
analyze_ablation_7s2a.py  --  statistics for the 7s2a ablation runs

usage
    python analyze_ablation_7s2a.py <ablation_runs.csv> [--ref FULL7_DDQN] [--bks 373.789922]
                                    [--config-col C] [--seed-col S] [--f-col F] [--conv-col K]

tests (the usual set in metaheuristic papers, Derrac et al. 2011, Swarm Evol. Comput.)
    two families, each with its own Friedman test and its own Holm correction
      component : FULL7 vs GA_ONLY, NO_STATE_DDQN, RANDOM_50, A1_ONLY, A2_ONLY
      state     : FULL7 vs DROP_S1..DROP_S7
    other variants found in the file (e.g. ONLY_S*) are reported descriptively only
    (use --test-extra to test them as a third family)
    * Friedman test (blocks = seeds), with mean ranks; Iman-Davenport F alongside
    * Wilcoxon signed-rank, each variant vs the reference (paired by seed), two-sided, Holm
    * win / tie / loss counts vs the reference (by seed)
    * same Wilcoxon + Holm on ConvCall (decodes until the best was found) as a secondary
      measure, because many runs tie at the BKS and then only speed separates them
descriptive
    Mean, STD, Median, Best, Worst, Fail(<371), T2 hits(>=373.7), mean ConvCall, mean RPD,
    A2 share (if UsedA1/UsedA2 columns exist)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAIL_F, T2_F = 371.0, 373.7
COMPONENT = ["GA_ONLY", "NO_STATE_DDQN", "RANDOM_50", "RAND_A2_25", "RULE_REL", "A1_ONLY", "A2_ONLY"]
BKS_F = 373.78992   # runs reaching the best-known solution

CAND = {
    "config": ["Config", "ConfigName", "Ablation", "Variant", "Name", "cfg", "config", "ablation"],
    "seed": ["Seed", "seed"],
    "f": ["BestF", "best_fitness", "BestFitness", "Fitness", "F"],
    "conv": ["ConvCall", "best_found_call", "BestFoundCall", "ConvergenceCall"],
}


def pick(df, role, forced):
    if forced:
        if forced not in df.columns:
            sys.exit(f"column '{forced}' not found; columns are: {list(df.columns)}")
        return forced
    for c in CAND[role]:
        if c in df.columns:
            return c
    return None


def md_table(t, floatfmt="{:.4g}"):
    cols = list(t.columns)
    out = ["| " + " | ".join([""] + [str(c) for c in cols]) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, r in t.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if pd.isna(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        out.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(out)


def wilcoxon_p(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    if np.allclose(d, 0):
        return np.nan, 1.0
    try:
        r = stats.wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
        return float(r.statistic), float(r.pvalue)
    except ValueError:
        return np.nan, 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--ref", default="FULL7_DDQN")
    ap.add_argument("--bks", type=float, default=373.789922)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--config-col")
    ap.add_argument("--seed-col")
    ap.add_argument("--f-col")
    ap.add_argument("--conv-col")
    ap.add_argument("--exclude", default="", help="comma-separated configs to leave out")
    ap.add_argument("--test-extra", action="store_true",
                    help="also test variants outside the component/state families (own Holm family)")
    a = ap.parse_args()

    df = pd.read_csv(a.runs, comment="#")
    cc, sc = pick(df, "config", a.config_col), pick(df, "seed", a.seed_col)
    fc, kc = pick(df, "f", a.f_col), pick(df, "conv", a.conv_col)
    if not (cc and sc and fc):
        sys.exit(f"cannot find config/seed/fitness columns; use --config-col/--seed-col/--f-col. "
                 f"columns: {list(df.columns)}")
    df = df.drop_duplicates([cc, sc], keep="first")
    if a.exclude:
        df = df[~df[cc].isin([x.strip() for x in a.exclude.split(",") if x.strip()])]
    # action usage: runs.csv of final_ablation_7s2a.exe has none; read the sibling _actions.csv
    if "UsedA1" not in df.columns:
        act = a.runs[:-len("_runs.csv")] + "_actions.csv" if a.runs.endswith("_runs.csv") else ""
        if act and os.path.exists(act):
            ad = pd.read_csv(act).drop_duplicates(["Config", "Seed", "Decile"])
            ad = ad.groupby(["Config", "Seed"])[["Used_A1", "Used_A2"]].sum().reset_index()
            ad = ad.rename(columns={"Config": cc, "Seed": sc, "Used_A1": "UsedA1", "Used_A2": "UsedA2"})
            df = df.merge(ad, on=[cc, sc], how="left")
    df["RPD"] = (a.bks - df[fc]) / a.bks * 100.0
    if a.ref not in set(df[cc]):
        sys.exit(f"reference '{a.ref}' not in configs: {sorted(set(df[cc]))}")

    order = list(dict.fromkeys(df[cc]))           # keep the exe's order
    F = df.pivot(index=sc, columns=cc, values=fc)[order]
    complete = F.dropna()
    dropped = len(F) - len(complete)
    seeds = list(complete.index)

    prefix = a.runs[:-len("_runs.csv")] if a.runs.endswith("_runs.csv") else os.path.splitext(a.runs)[0]
    rep = [f"# Ablation analysis: {os.path.basename(a.runs)}\n",
           f"- columns used: config=`{cc}`, seed=`{sc}`, F=`{fc}`, conv=`{kc}`",
           f"- variants = {len(order)}, seeds used = {len(seeds)} ({seeds[0]}..{seeds[-1]})"
           + (f", **{dropped} seed(s) dropped because some variant is missing them**" if dropped else ""),
           f"- reference = {a.ref}; BKS = {a.bks}; alpha = {a.alpha}"]

    # ---- descriptive
    rows = []
    for c in order:
        d = df[df[cc] == c]
        f = d[fc].to_numpy(float)
        r = {"N": len(f), "Mean": f.mean(), "STD": f.std(ddof=1) if len(f) > 1 else 0.0,
             "Median": np.median(f), "Best": f.max(), "Worst": f.min(),
             "Fail<371": int((f < FAIL_F).sum()), "T2hits": int((f >= T2_F).sum()),
             "BKShits": int((f >= BKS_F).sum()),
             "MeanRPD": d["RPD"].mean()}
        if kc:
            r["MeanConv"] = d[kc].mean()
        if "UsedA1" in d and "UsedA2" in d:
            u1, u2 = d["UsedA1"].clip(lower=0).sum(), d["UsedA2"].clip(lower=0).sum()
            r["A2Share"] = u2 / (u1 + u2) if (u1 + u2) > 0 else np.nan
        rows.append(r)
    desc = pd.DataFrame(rows, index=order)

    # ---- families (each family: its own Friedman + its own Holm)
    fams = {"component": [c for c in COMPONENT if c in order],
            "state": [c for c in order if c != a.ref and (c.startswith("DROP_S") or c.startswith("V5_NO_")
                      or (c == "FULL7_DDQN" and a.ref != "FULL7_DDQN"))],
            "reward": [c for c in order if c in ("FULL7_NOCLIP", "FULL7_CLIP", "V5_NOCLIP")]}
    if a.test_extra:
        fams["extra"] = [c for c in order if c != a.ref and not any(c in v for v in fams.values())]
    fams = {k: v for k, v in fams.items() if v}
    untested = [c for c in order if c != a.ref and not any(c in v for v in fams.values())]
    rep.append("- families (each with its own Friedman and Holm): "
               + "; ".join(f"{k} = {', '.join(v)}" for k, v in fams.items()))
    if untested:
        rep.append(f"- descriptive only (not tested): {', '.join(untested)}")

    K = df.pivot(index=sc, columns=cc, values=kc).loc[complete.index] if kc else None
    tests_all = []
    for fam, members in fams.items():
        cols = [a.ref] + members
        sub = complete[cols]
        ranks = sub.rank(axis=1, ascending=False, method="average").mean()
        k, n = len(cols), len(sub)
        rep.append(f"\n## Family `{fam}`: {a.ref} + {len(members)} variants, {n} seeds\n")
        if k >= 3:
            chi2, p_fr = stats.friedmanchisquare(*[sub[c].to_numpy() for c in cols])
            ff = (n - 1) * chi2 / (n * (k - 1) - chi2) if n * (k - 1) != chi2 else np.inf
            p_id = 1 - stats.f.cdf(ff, k - 1, (k - 1) * (n - 1)) if np.isfinite(ff) else 0.0
            rep.append(f"Friedman chi2 = {chi2:.3f}, df = {k - 1}, p = {p_fr:.3g};  "
                       f"Iman-Davenport F = {ff:.3f}, p = {p_id:.3g}")
            rep.append("mean Friedman rank (1 = best): "
                       + ", ".join(f"{c} {ranks[c]:.2f}" for c in ranks.sort_values().index) + "\n")
        rows = []
        for c in members:
            diff = sub[c] - sub[a.ref]
            W, p = wilcoxon_p(sub[c], sub[a.ref])
            row = {"family": fam, "variant": c, "meanDiffF": diff.mean(),
                   "win": int((diff > 1e-9).sum()), "tie": int((diff.abs() <= 1e-9).sum()),
                   "loss": int((diff < -1e-9).sum()), "W_F": W, "p_F": p, "FriedmanRank": ranks[c]}
            # failure count vs reference: Fisher exact test (2x2, two-sided)
            fv, fr = int((sub[c] < FAIL_F).sum()), int((sub[a.ref] < FAIL_F).sum())
            row.update({"fail": fv, "fail_ref": fr,
                        "p_fail": stats.fisher_exact([[fv, n - fv], [fr, n - fr]])[1]})
            bv, br = int((sub[c] >= BKS_F).sum()), int((sub[a.ref] >= BKS_F).sum())
            row.update({"bks": bv, "bks_ref": br,
                        "p_bks": stats.fisher_exact([[bv, n - bv], [br, n - br]])[1]})
            if kc:
                Wk, pk = wilcoxon_p(K[c], K[a.ref])
                row.update({"meanDiffConv": (K[c] - K[a.ref]).mean(), "W_conv": Wk, "p_conv": pk})
            rows.append(row)
        t = pd.DataFrame(rows).set_index("variant")
        t["pHolm_F"] = multipletests(t["p_F"], method="holm")[1]
        t["sig_F"] = np.where(t["pHolm_F"] < a.alpha, np.where(t["meanDiffF"] < 0, "worse", "better"), "n.s.")
        t["pHolm_fail"] = multipletests(t["p_fail"], method="holm")[1]
        t["pHolm_bks"] = multipletests(t["p_bks"], method="holm")[1]
        t["sig_fail"] = np.where(t["pHolm_fail"] < a.alpha,
                                 np.where(t["fail"] > t["fail_ref"], "more fails", "fewer fails"), "n.s.")
        if kc:
            t["pHolm_conv"] = multipletests(t["p_conv"], method="holm")[1]
            t["sig_conv"] = np.where(t["pHolm_conv"] < a.alpha,
                                     np.where(t["meanDiffConv"] > 0, "slower", "faster"), "n.s.")
        rep.append(f"Wilcoxon signed-rank vs {a.ref} (two-sided), Holm over {len(members)} comparisons. "
                   "win/tie/loss = seeds where the variant is better / equal / worse. "
                   "Ties are dropped by the test. Failure counts (F < 371) compared with Fisher's exact test, "
                   "Holm within the family.\n")
        rep.append(md_table(t.drop(columns=["family"])))
        tests_all.append(t)
    tests = pd.concat(tests_all)

    # mean Friedman rank of the reference in each family -> descriptive table uses the component family
    desc = desc.join(tests[["family", "pHolm_F", "sig_F", "pHolm_fail", "sig_fail", "pHolm_bks"]
                           + (["pHolm_conv", "sig_conv"] if kc else [])],
                     how="left")
    desc.to_csv(prefix + "_ablation_summary.csv", encoding="utf-8")
    tests.to_csv(prefix + "_ablation_tests.csv", encoding="utf-8")
    min_p = 2.0 / 2 ** len(seeds)
    rep.insert(6 if untested else 5, "\n## Descriptive (order as run)\n\n" + md_table(desc)
               + f"\n\nsmallest possible exact Wilcoxon p with n = {len(seeds)}: {min_p:.2g}")
    k = len(order)

    # ---- boxplot
    fig, ax = plt.subplots(figsize=(max(6, 0.45 * k), 3.6))
    ax.boxplot([df[df[cc] == c][fc] for c in order], showmeans=True)
    ax.set_xticks(np.arange(1, k + 1))
    ax.set_xticklabels(order, rotation=60, ha="right", fontsize=7)
    ax.axhline(a.bks, ls="--", lw=0.8, color="gray")
    ax.set_ylabel("best F")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(prefix + "_ablation_box.png", dpi=200)
    plt.close(fig)

    with open(prefix + "_ablation_report.md", "w", encoding="utf-8") as o:
        o.write("\n".join(rep) + "\n")
    print("\n".join(rep[:4]))
    print(tests[["family", "meanDiffF", "win", "tie", "loss", "pHolm_F", "fail", "pHolm_fail", "bks", "pHolm_bks"]].to_string())
    print(f"\nreport: {prefix}_ablation_report.md")


if __name__ == "__main__":
    main()
