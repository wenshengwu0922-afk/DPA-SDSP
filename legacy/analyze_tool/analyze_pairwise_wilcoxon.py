#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
from pathlib import Path
import itertools
import re
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats


def canonical_name(x: str) -> str:
    s = str(x).strip()
    mapping = {
        "QL_PSO": "QL-PSO",
        "QL_GA": "QL-GA",
        "DMACO": "DMACO",
        "MBO_QL": "MBO-QL",
        "GA_DDQN": "GA+DDQN",
        "GA+DDQN": "GA+DDQN",
        "PROPOSED": "GA+DDQN",
        "FULL7": "GA+DDQN",
    }
    return mapping.get(s, s.replace("_", "-"))


def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    out = np.empty(m, dtype=float)

    running = 0.0
    for rank, idx in enumerate(order):
        adjusted = (m - rank) * p[idx]
        running = max(running, adjusted)
        out[idx] = min(1.0, running)

    return out


def infer_algorithm(path: Path) -> str:
    s = re.sub(r"^formal_B\d+_", "", path.stem)
    return canonical_name(s)


def load_formal(folder: Path, budget: int) -> pd.DataFrame:
    frames = []

    for path in sorted(folder.glob(f"formal_B{budget}*.csv")):
        low = path.name.lower()

        if any(k in low for k in [
            "convergence",
            "wilcoxon",
            "friedman",
            "summary",
            "aggregate",
            "paper_table"
        ]):
            continue

        try:
            d = pd.read_csv(path)
        except Exception:
            continue

        if "Seed" not in d.columns or "BestF" not in d.columns:
            continue

        if "Config" in d.columns:
            alg = d["Config"].astype(str).map(canonical_name)
        elif "Algorithm" in d.columns:
            alg = d["Algorithm"].astype(str).map(canonical_name)
        else:
            alg = pd.Series(
                [infer_algorithm(path)] * len(d),
                index=d.index
            )

        x = pd.DataFrame({
            "Algorithm": alg,
            "Seed": pd.to_numeric(d["Seed"], errors="coerce"),
            "BestF": pd.to_numeric(d["BestF"], errors="coerce"),
        }).dropna(subset=["Seed", "BestF"])

        x["Seed"] = x["Seed"].astype(int)
        frames.append(x)

    if not frames:
        raise FileNotFoundError(
            f"No usable formal_B{budget}*.csv found in {folder.resolve()}"
        )

    D = pd.concat(frames, ignore_index=True)
    return D.drop_duplicates(["Algorithm", "Seed"], keep="last")


def wilcoxon_p(x, y):
    diff = x - y

    if np.all(np.isclose(diff, 0.0, atol=1e-12, rtol=0.0)):
        return 1.0

    try:
        return float(
            stats.wilcoxon(
                x,
                y,
                alternative="two-sided",
                zero_method="wilcox",
                method="auto"
            ).pvalue
        )
    except ValueError:
        return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=40000)
    ap.add_argument("--input", type=Path, default=Path("."))
    ap.add_argument("--output", type=Path, default=Path("analysis_figures"))
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    D = load_formal(args.input, args.budget)
    algs = sorted(D["Algorithm"].unique())

    if len(algs) < 2:
        print("Need at least 2 algorithms.", file=sys.stderr)
        return 2

    rows = []

    for a, b in itertools.combinations(algs, 2):
        A = (
            D[D.Algorithm == a][["Seed", "BestF"]]
            .rename(columns={"BestF": "F_A"})
        )

        B = (
            D[D.Algorithm == b][["Seed", "BestF"]]
            .rename(columns={"BestF": "F_B"})
        )

        P = A.merge(B, on="Seed", how="inner").sort_values("Seed")

        if len(P) < 2:
            continue

        fa = P["F_A"].to_numpy(float)
        fb = P["F_B"].to_numpy(float)
        diff = fa - fb

        tol = 1e-12

        rows.append({
            "Algorithm_A": a,
            "Algorithm_B": b,
            "N_pairs": len(P),
            "Wins_A": int(np.sum(diff > tol)),
            "Ties": int(np.sum(np.abs(diff) <= tol)),
            "Wins_B": int(np.sum(diff < -tol)),
            "Mean_diff_A_minus_B": float(np.mean(diff)),
            "Median_diff_A_minus_B": float(np.median(diff)),
            "Wilcoxon_p_raw": wilcoxon_p(fa, fb),
        })

    R = pd.DataFrame(rows)

    if R.empty:
        print("No valid pairwise comparisons.", file=sys.stderr)
        return 3

    R["Wilcoxon_p_Holm"] = holm_adjust(R["Wilcoxon_p_raw"].tolist())
    R["Significant_Holm"] = R["Wilcoxon_p_Holm"] < args.alpha

    def direction(row):
        if not row["Significant_Holm"]:
            return "No significant difference"

        if row["Median_diff_A_minus_B"] > 0:
            return f"{row['Algorithm_A']} > {row['Algorithm_B']}"

        if row["Median_diff_A_minus_B"] < 0:
            return f"{row['Algorithm_B']} > {row['Algorithm_A']}"

        return "Significant, zero median difference"

    R["Direction"] = R.apply(direction, axis=1)

    csv_path = args.output / f"pairwise_wilcoxon_B{args.budget}.csv"
    R.to_csv(csv_path, index=False, encoding="utf-8-sig")

    Q = R.copy()
    Q["abs_median_diff"] = Q["Median_diff_A_minus_B"].abs()
    Q = Q.sort_values("abs_median_diff", ascending=True)

    labels = [
        f"{a} − {b}"
        for a, b in zip(Q["Algorithm_A"], Q["Algorithm_B"])
    ]

    values = Q["Median_diff_A_minus_B"].to_numpy()

    fig_h = max(4.8, 0.52 * len(Q) + 1.5)
    fig, ax = plt.subplots(figsize=(8.8, fig_h))

    y = np.arange(len(Q))
    ax.barh(y, values)
    ax.axvline(0.0, linewidth=1.0)

    ax.set_yticks(y)
    ax.set_yticklabels(labels)

    ax.set_xlabel("Median paired difference in BestF (A − B)")
    ax.set_title(f"Pairwise Wilcoxon comparisons (B = {args.budget})")
    ax.grid(axis="x", alpha=0.18)

    span = max(1e-9, np.max(np.abs(values)))
    pad = 0.025 * span

    for yi, (_, row) in enumerate(Q.iterrows()):
        v = row["Median_diff_A_minus_B"]
        mark = "*" if row["Significant_Holm"] else "ns"

        ax.text(
            v + pad if v >= 0 else v - pad,
            yi,
            mark,
            va="center",
            ha="left" if v >= 0 else "right",
            fontsize=9
        )

    ax.set_xlim(-1.25 * span, 1.25 * span)

    fig.tight_layout()

    png = args.output / f"wilcoxon_pairwise_B{args.budget}.png"
    pdf = args.output / f"wilcoxon_pairwise_B{args.budget}.pdf"

    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved:")
    print(f"  {csv_path}")
    print(f"  {png}")
    print(f"  {pdf}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
