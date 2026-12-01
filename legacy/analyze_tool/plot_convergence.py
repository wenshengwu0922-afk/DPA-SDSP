#!/usr/bin/env python3
"""
plot_convergence.py -- mean convergence curves of the formal comparison

usage (in D:\\c++\\DDQN_Final_test)
    python ".\\analyze tool\\plot_convergence.py" 40000
    python ".\\analyze tool\\plot_convergence.py" 40000 --logx --dir convergence_curve --bks 373.789922
    python ".\\analyze tool\\plot_convergence.py" 5000 --dir case_fan\\convergence_curve --bks auto

reads   <dir>/formal_B<budget>_<ALG>_convergence.csv   (Algorithm,Seed,NFE,BestF; one row per decode,
        cumulative best-so-far per seed -- written by the baselines and by deskfan_gaddqn_formal.exe)
curve   for every NFE = 1..budget: mean over seeds of the best-so-far F
        (a run that stopped early keeps its last value; decodes before the first valid solution are skipped)
writes  <dir>/formal_B<budget>_mean_convergence.csv     NFE + one mean column per algorithm
        <dir>/formal_B<budget>_convergence_checkpoints.csv   mean / SD at selected NFE
        <dir>/formal_B<budget>_convergence.png (+ .pdf)    full-range mean curves
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# fixed order -> fixed colour per algorithm (never re-assigned when an algorithm is missing)
ORDER = ["GA_DDQN", "QL_PSO", "QL_GA", "DMACO", "MBO_QL", "GA_ONLY", "RANDOM_50"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#4a3aa7"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1)), (0, (1, 1))]
LABEL = {"GA_DDQN": "GA+DDQN (proposed)", "QL_PSO": "QL-PSO", "QL_GA": "QL-GA",
         "DMACO": "DMACO", "MBO_QL": "MBO-QL", "GA_ONLY": "GA", "RANDOM_50": "GA+Random"}


def mean_curve(path, budget):
    d = pd.read_csv(path, dtype={"Seed": np.int64, "NFE": np.int64, "BestF": np.float64})
    alg = str(d["Algorithm"].iloc[0])
    w = d.pivot(index="NFE", columns="Seed", values="BestF")
    w = w.replace([-np.inf, np.inf], np.nan)
    w = w.reindex(np.arange(1, budget + 1)).ffill()
    return alg, w.mean(axis=1), w.std(axis=1), w.shape[1], w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("budget", type=int, nargs="?", default=40000)
    ap.add_argument("--dir", default="convergence_curve")
    ap.add_argument("--bks", default="373.789922",
                    help="BKS line: a number, 'auto' (= best single-run F in the files) or 'none'")
    ap.add_argument("--logx", action="store_true", help="log-scale NFE axis")
    a = ap.parse_args()

    files = sorted(f for f in glob.glob(os.path.join(a.dir, f"formal_B{a.budget}_*_convergence.csv"))
                   if not f.endswith("_mean_convergence.csv"))          # skip this script's own output
    if not files:
        sys.exit(f"no files like {a.dir}/formal_B{a.budget}_<ALG>_convergence.csv")

    curves, sds, nseed = {}, {}, {}
    run_best = -np.inf
    for f in files:
        if len(pd.read_csv(f, nrows=1)) == 0:
            print(f"WARNING: {os.path.basename(f)} has no data rows -> skipped")
            continue
        alg, m, s, n, w = mean_curve(f, a.budget)
        curves[alg], sds[alg], nseed[alg] = m, s, n
        run_best = max(run_best, float(np.nanmax(w.to_numpy())))
        print(f"{alg:10s} seeds={n:3d}  final mean={m.iloc[-1]:.4f}  SD={s.iloc[-1]:.4f}   <- {os.path.basename(f)}")
    if not curves:
        sys.exit("no convergence data")
    seeds_ok = len(set(nseed.values())) == 1
    if not seeds_ok:
        print("WARNING: algorithms have different numbers of seeds:", nseed)

    algs = [x for x in ORDER if x in curves] + sorted(x for x in curves if x not in ORDER)
    color = {x: COLORS[ORDER.index(x)] if x in ORDER else "#666666" for x in algs}
    style = {x: STYLES[ORDER.index(x)] if x in ORDER else "-" for x in algs}

    nfe = np.arange(1, a.budget + 1)
    out = pd.DataFrame({"NFE": nfe})
    for x in algs:
        out[x] = curves[x].values
    pre = os.path.join(a.dir, f"formal_B{a.budget}")
    out.to_csv(pre + "_mean_convergence.csv", index=False, float_format="%.6f")

    cps = sorted({c for c in [100, 500, 1000, 2000, 5000, 10000, 20000, 30000, 40000, a.budget] if c <= a.budget})
    rows = []
    for x in algs:
        r = {"Algorithm": x, "Seeds": nseed[x]}
        for c in cps:
            r[f"Mean@{c}"] = curves[x].loc[c]
            r[f"SD@{c}"] = sds[x].loc[c]
        rows.append(r)
    pd.DataFrame(rows).to_csv(pre + "_convergence_checkpoints.csv", index=False, float_format="%.4f")

    # ---- figure: full-range mean curves
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for x in algs:
        ax.plot(nfe, curves[x].values, color=color[x], linestyle=style[x],
                linewidth=2.2 if x == "GA_DDQN" else 1.5, label=LABEL.get(x, x),
                zorder=3 if x == "GA_DDQN" else 2)
    bks = None if a.bks.lower() == "none" else (run_best if a.bks.lower() == "auto" else float(a.bks))
    if bks is not None:
        ax.axhline(bks, color="#8a8a85", linewidth=0.9, linestyle=(0, (4, 3)), zorder=1)
        ax.text(1.0, bks, " BKS", transform=ax.get_yaxis_transform(), va="center", ha="left",
                fontsize=8, color="#55554f")
    if a.logx:
        ax.set_xscale("log")
    ax.set_xlim(1 if a.logx else 0, a.budget)
    ax.grid(True, color="#e6e6e3", linewidth=0.6)
    ax.set_xlabel("Number of function evaluations (NFE)")
    ax.set_ylabel("Mean best-so-far F")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(pre + "_convergence.png", dpi=300)
    fig.savefig(pre + "_convergence.pdf")
    plt.close(fig)
    print(f"\nsaved: {pre}_convergence.png / .pdf\n       {pre}_mean_convergence.csv\n       {pre}_convergence_checkpoints.csv")


if __name__ == "__main__":
    main()
