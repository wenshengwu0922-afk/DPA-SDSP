#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations
import argparse
import re
import sys
from pathlib import Path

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


def infer_algorithm(path: Path) -> str:
    s = re.sub(r"^formal_B\d+_", "", path.stem)
    return canonical_name(s)


def load_formal(folder: Path, budget: int):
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
            "BestF": pd.to_numeric(d["BestF"], errors="coerce")
        }).dropna(subset=["Seed", "BestF"])

        x["Seed"] = x["Seed"].astype(int)
        frames.append(x)

    if not frames:
        raise FileNotFoundError(
            f"No usable formal_B{budget}*.csv found in {folder.resolve()}"
        )

    D = pd.concat(frames, ignore_index=True)
    return D.drop_duplicates(["Algorithm", "Seed"], keep="last")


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

    if len(algs) < 3:
        print("Need at least 3 algorithms.", file=sys.stderr)
        return 2

    seed_sets = {
        alg: set(D.loc[D.Algorithm == alg, "Seed"])
        for alg in algs
    }

    common = sorted(set.intersection(*seed_sets.values()))

    if len(common) < 2:
        print("Not enough common paired seeds.", file=sys.stderr)
        return 3

    P = (
        D[D.Seed.isin(common)]
        .pivot(index="Seed", columns="Algorithm", values="BestF")
        .loc[common, algs]
    )

    arrays = [P[c].to_numpy(float) for c in algs]
    fr = stats.friedmanchisquare(*arrays)

    # Higher BestF is better -> rank 1 = best.
    ranks = P.rank(axis=1, method="average", ascending=False)

    summary = pd.DataFrame({
        "Algorithm": algs,
        "MeanRank": [ranks[c].mean() for c in algs],
        "MedianRank": [ranks[c].median() for c in algs],
        "MeanBestF": [P[c].mean() for c in algs],
        "MedianBestF": [P[c].median() for c in algs],
        "NSeeds": len(common),
    }).sort_values(["MeanRank", "MeanBestF"], ascending=[True, False])

    csv_path = args.output / f"friedman_mean_rank_B{args.budget}.csv"
    summary.to_csv(csv_path, index=False, encoding="utf-8-sig")

    txt_path = args.output / f"friedman_summary_B{args.budget}.txt"
    txt_path.write_text(
        "\n".join([
            f"Friedman omnibus test, B={args.budget}",
            f"chi-square={fr.statistic:.10g}",
            f"df={len(algs)-1}",
            f"p-value={fr.pvalue:.10g}",
            f"alpha={args.alpha}",
            f"Significant={'YES' if fr.pvalue < args.alpha else 'NO'}",
            "",
            "Mean ranks (lower is better):",
            *[
                f"{r.Algorithm}: {r.MeanRank:.4f}"
                for _, r in summary.iterrows()
            ]
        ]),
        encoding="utf-8"
    )

    Q = summary.sort_values("MeanRank", ascending=True)

    fig, ax = plt.subplots(
        figsize=(max(6.8, 1.2 * len(Q) + 2.0), 5.0)
    )

    x = np.arange(len(Q))
    bars = ax.bar(x, Q["MeanRank"].to_numpy())

    ax.set_xticks(x)
    ax.set_xticklabels(Q["Algorithm"].tolist())

    ax.set_ylabel("Mean rank")
    ax.set_title(f"Friedman mean ranks (B = {args.budget})")
    ax.grid(axis="y", alpha=0.18)

    for bar, val in zip(bars, Q["MeanRank"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.04,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

    ax.text(
        0.5,
        1.01,
        rf"$\chi^2$={fr.statistic:.3f}, df={len(algs)-1}, p={fr.pvalue:.3g}",
        transform=ax.transAxes,
        ha="center",
        va="bottom",
        fontsize=9
    )

    fig.tight_layout()

    png = args.output / f"friedman_mean_rank_B{args.budget}.png"
    pdf = args.output / f"friedman_mean_rank_B{args.budget}.pdf"

    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)

    print("\nSaved:")
    print(f"  {csv_path}")
    print(f"  {txt_path}")
    print(f"  {png}")
    print(f"  {pdf}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
