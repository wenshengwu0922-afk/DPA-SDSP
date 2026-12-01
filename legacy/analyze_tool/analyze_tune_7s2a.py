#!/usr/bin/env python3
"""
analyze_tune_7s2a.py  --  analysis of deskfan_tune_7s2a.exe output (Phase 1 / Phase 2)

usage
    python analyze_tune_7s2a.py <tune7s2a_pX_BNNNN_runs.csv> [--bks 373.789922] [--alpha 0.05]

response   RPD = (BKS - F) / BKS * 100   (smaller is better, 0 = BKS reached)

Phase 1 (GA full factorial, 10 seeds per cell)
    * multi-way ANOVA on RPD: 5 main effects + all 2-way interactions (balanced -> Type I = II = III)
      effect size: partial eta^2 and percent contribution
    * Kruskal-Wallis per factor (non-parametric check, RPD is bounded at 0)
    * Tukey HSD for every significant main effect
    * main-effects plot (mean RPD +/- 95% CI) and the strongest 2-way interaction plot
Phase 2 (L27 orthogonal array, 10 seeds per row)
    * ANOVA on RPD: 11 main effects + gamma x lr (columns 3,4) ; percent contribution
    * Taguchi S/N (larger-the-better on F) main-effects table and plot
    * Tukey HSD for significant factors
Both phases
    * ranked.csv  (Rank 1 first; same columns as the old grid ranked files, so the
      Phase-2 loader and the ablation exe can read Rank 1 directly)
      order: Mean desc, FailLT371 asc, T2Hits desc, MeanConvCall asc
    * report.md   (all tables in one file)
"""
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multicomp import pairwise_tukeyhsd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FAIL_F, T1_F, T2_F = 371.0, 373.0, 373.7

P1_FACTORS = ["pc", "pm", "tour_k", "delta_s", "dedupe"]
P2_FACTORS = ["gamma", "lr", "eps0", "eps_min", "eps_horizon", "hidden",
              "replay", "target_sync", "batch", "kappa", "p_ls"]

RANK_COLS = ["Rank", "ConfigKey", "N", "Mean", "STD", "Median", "Best", "Worst",
             "FailLT371", "T1Hits", "T2Hits", "MeanConvCall", "MeanTime",
             "pc", "pm", "tour_k", "delta_s", "delta_M", "ell_max", "kappa", "r_invalid",
             "gamma", "lr", "batch", "replay", "target_sync", "hidden",
             "eps0", "eps_min", "eps_horizon", "p_ls", "dedupe", "reward_mode"]
EXTRA_COLS = ["MeanRPD", "SN_LTB", "A2Share", "Row"]


def fmt(x):
    if isinstance(x, (float, np.floating)):
        if math.isnan(x):
            return ""
        return repr(float(x)) if abs(x) < 1e-3 and x != 0 else f"{x:.10g}"
    return str(x)


def sn_ltb(y):
    y = np.asarray(y, float)
    return -10.0 * np.log10(np.mean(1.0 / y ** 2))


# ---------------------------------------------------------------- summary
def summarize(df):
    g = df.groupby("ConfigKey", sort=False)
    rows = []
    for key, d in g:
        f = d["BestF"].to_numpy(float)
        u1 = d["UsedA1"].clip(lower=0).sum()
        u2 = d["UsedA2"].clip(lower=0).sum()
        r = {
            "ConfigKey": key, "N": len(f), "Mean": f.mean(),
            "STD": f.std(ddof=1) if len(f) > 1 else 0.0,
            "Median": float(np.median(f)), "Best": f.max(), "Worst": f.min(),
            "FailLT371": int(d["Fail"].sum()), "T1Hits": int(d["T1Hit"].sum()),
            "T2Hits": int(d["T2Hit"].sum()),
            "MeanConvCall": d["ConvCall"].mean(), "MeanTime": d["TimeSec"].mean(),
            "MeanRPD": d["RPD"].mean(), "SN_LTB": sn_ltb(f),
            "A2Share": (u2 / (u1 + u2)) if (u1 + u2) > 0 else float("nan"),
            "Row": int(d["Row"].iloc[0]),
        }
        for c in RANK_COLS[13:]:
            r[c] = d[c].iloc[0]
        rows.append(r)
    s = pd.DataFrame(rows)
    s = s.sort_values(["Mean", "FailLT371", "T2Hits", "MeanConvCall"],
                      ascending=[False, True, False, True], kind="mergesort").reset_index(drop=True)
    s.insert(0, "Rank", np.arange(1, len(s) + 1))
    return s


def write_ranked(s, path, header_lines):
    cols = RANK_COLS + EXTRA_COLS
    with open(path, "w", encoding="utf-8", newline="") as o:
        for h in header_lines:
            o.write("# " + h + "\n")
        o.write(",".join(cols) + "\n")
        for _, r in s.iterrows():
            o.write(",".join(fmt(r[c]) for c in cols) + "\n")


# ---------------------------------------------------------------- anova helpers
def anova_table(model, df_resid_label="Residual"):
    t = sm.stats.anova_lm(model, typ=2)
    sst = t["sum_sq"].sum()
    mse = t.loc[df_resid_label, "sum_sq"] / t.loc[df_resid_label, "df"]
    t["MS"] = t["sum_sq"] / t["df"]
    t["partial_eta2"] = t["sum_sq"] / (t["sum_sq"] + t.loc[df_resid_label, "sum_sq"])
    # Taguchi-style percent contribution: (SS - df*MSE) / SST
    t["contrib_%"] = (t["sum_sq"] - t["df"] * mse) / sst * 100.0
    t.loc[df_resid_label, "partial_eta2"] = np.nan
    t.loc[df_resid_label, "contrib_%"] = 100.0 - t["contrib_%"].drop(df_resid_label).sum()
    t = t[["df", "sum_sq", "MS", "F", "PR(>F)", "partial_eta2", "contrib_%"]]
    return t


def pretty_term(t):
    return t.replace("C(", "").replace(")", "").replace(":", " x ")


def tukey(df, factor, alpha):
    res = pairwise_tukeyhsd(df["RPD"].to_numpy(), df[factor].map(fmt).to_numpy(), alpha=alpha)
    tab = pd.DataFrame(res._results_table.data[1:], columns=res._results_table.data[0])
    tab.insert(0, "factor", factor)
    return tab


def homogeneous_groups(df, factor, alpha):
    """Levels whose means are not different from the best (lowest RPD) level by Tukey HSD."""
    labels = df[factor].map(fmt)
    res = pairwise_tukeyhsd(df["RPD"].to_numpy(), labels.to_numpy(), alpha=alpha)
    means = df.groupby(labels)["RPD"].mean()
    best = means.idxmin()
    same = [best]
    for row in res._results_table.data[1:]:
        g1, g2, rej = str(row[0]), str(row[1]), bool(row[-1])
        if not rej and best in (g1, g2):
            same.append(g2 if g1 == best else g1)
    return best, sorted(set(same), key=lambda x: means[x])


def main_effects_plot(df, factors, path, title, response="RPD", ylabel="mean RPD (%)  (lower = better)"):
    n = len(factors)
    ncol = min(n, 4)
    nrow = math.ceil(n / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.7 * nrow), sharey=True, squeeze=False)
    for i, f in enumerate(factors):
        ax = axes[i // ncol][i % ncol]
        g = df.groupby(f)[response]
        m, se, k = g.mean(), g.std(ddof=1) / np.sqrt(g.count()), g.count()
        ci = se * stats.t.ppf(0.975, k - 1)
        x = np.arange(len(m))
        ax.errorbar(x, m.values, yerr=ci.values, marker="o", capsize=3, lw=1.2)
        ax.set_xticks(x)
        ax.set_xticklabels([fmt(v) for v in m.index], fontsize=8)
        ax.set_title(f, fontsize=9)
        ax.grid(alpha=0.3)
    for j in range(n, nrow * ncol):
        axes[j // ncol][j % ncol].axis("off")
    axes[0][0].set_ylabel(ylabel, fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def interaction_plot(df, a, b, path):
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for lv, d in df.groupby(b):
        m = d.groupby(a)["RPD"].mean()
        ax.plot([fmt(v) for v in m.index], m.values, marker="o", label=f"{b}={fmt(lv)}")
    ax.set_xlabel(a)
    ax.set_ylabel("mean RPD (%)")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def md_table(t, floatfmt="{:.4g}"):
    t = t.copy()
    cols = list(t.columns)
    out = ["| " + " | ".join([""] + [str(c) for c in cols]) + " |",
           "|" + "---|" * (len(cols) + 1)]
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


def sig_mark(p, alpha):
    if pd.isna(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < alpha else ""


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--bks", type=float, default=373.789922)
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args()

    df = pd.read_csv(a.runs, comment="#")
    df = df.drop_duplicates(["ConfigKey", "Seed"], keep="first")
    phase = str(df["Phase"].iloc[0])
    if phase not in ("p1", "p2"):
        sys.exit("unknown phase " + phase)
    df["RPD"] = (a.bks - df["BestF"]) / a.bks * 100.0

    prefix = a.runs[:-len("_runs.csv")] if a.runs.endswith("_runs.csv") else os.path.splitext(a.runs)[0]
    outdir = os.path.dirname(os.path.abspath(a.runs))
    base = os.path.basename(prefix)
    rep = []
    rep.append(f"# {base}  analysis\n")
    rep.append(f"- runs file: `{os.path.basename(a.runs)}`")
    rep.append(f"- response: RPD = (BKS - F)/BKS x 100, BKS = {a.bks}; alpha = {a.alpha}")

    # balance check
    n_per = df.groupby("ConfigKey").size()
    rep.append(f"- configs = {len(n_per)}, runs = {len(df)}, runs per config: "
               f"min {n_per.min()} / max {n_per.max()}")
    if n_per.min() != n_per.max():
        rep.append("- **WARNING: unbalanced design (some runs missing) - rerun the exe to fill them in "
                   "before using the ANOVA**")
    expected = 1680 if phase == "p1" else 27
    if len(n_per) != expected:
        rep.append(f"- **WARNING: expected {expected} configs, found {len(n_per)}**")

    # ---- ranking
    s = summarize(df)
    ranked_path = prefix + "_ranked.csv"
    write_ranked(s, ranked_path, [
        f"source={os.path.basename(a.runs)} phase={phase} BKS={a.bks}",
        "order: Mean desc, FailLT371 asc, T2Hits desc, MeanConvCall asc",
        "states=7 (FINAL_OLD_IDS) actions=A1,A2 reward_mode="
        + ",".join(str(int(v)) for v in sorted(df["reward_mode"].unique())),
    ])
    top = s.head(10)[["Rank", "Row", "Mean", "STD", "FailLT371", "T2Hits", "MeanConvCall", "A2Share"]
                     + (P1_FACTORS if phase == "p1" else P2_FACTORS)].set_index("Rank")
    rep.append("\n## Ranking (top 10)\n")
    rep.append(md_table(top))
    r1 = s.iloc[0]
    n_tie = int((np.isclose(s["Mean"], r1["Mean"], atol=1e-9)).sum())
    rep.append(f"\nRank 1 = `{r1['ConfigKey']}` (Row {int(r1['Row'])}); configs tied on Mean with Rank 1: {n_tie}")

    # gap between Rank 1 and the rest, in units of the pooled SE
    pooled_sd = math.sqrt((df.groupby("ConfigKey")["BestF"].var(ddof=1)).mean())
    se_diff = pooled_sd * math.sqrt(2.0 / n_per.min())
    rep.append(f"pooled run SD = {pooled_sd:.4f};  SE of a difference of two config means = {se_diff:.4f}")
    near = int((s["Mean"] >= r1["Mean"] - 2 * se_diff).sum())
    rep.append(f"configs within 2 SE of Rank 1: {near}  (these are statistically indistinguishable from Rank 1)")

    # ---- ANOVA
    factors = P1_FACTORS if phase == "p1" else P2_FACTORS
    const = [f for f in factors if df[f].nunique() < 2]
    factors = [f for f in factors if f not in const]
    if const:
        rep.append(f"- **WARNING: factors with a single level in the data (dropped from the model): "
                   f"{', '.join(const)} - the run is incomplete**")
    if not factors:
        sys.exit("no factor varies in the data")
    terms = [f"C({f})" for f in factors]
    if phase == "p1":
        inter = [f"{terms[i]}:{terms[j]}" for i in range(len(terms)) for j in range(i + 1, len(terms))]
    else:
        # columns 3,4 of the L27 carry gamma x lr; 4 df -> one interaction term
        inter = ["C(gamma):C(lr)"] if {"gamma", "lr"} <= set(factors) else []
    formula = "RPD ~ " + " + ".join(terms + inter)

    model = smf.ols(formula, data=df).fit()
    at = anova_table(model)
    at.index = [pretty_term(i) for i in at.index]
    at["sig"] = [sig_mark(p, a.alpha) for p in at["PR(>F)"]]
    at.to_csv(prefix + "_anova.csv", encoding="utf-8")
    rep.append("\n## ANOVA on RPD\n")
    rep.append(f"model: `{formula}`  (R^2 = {model.rsquared:.4f}, adj R^2 = {model.rsquared_adj:.4f})\n")
    rep.append(md_table(at))
    rep.append("\ncontrib_% = (SS - df*MSE)/SST x 100 (Taguchi percent contribution); "
               "a negative value means the term is below the noise level (treat as 0 / pooled).")

    # residual diagnostics (reported, not used to switch tests)
    resid = model.resid.to_numpy()
    sk, ku = stats.skew(resid), stats.kurtosis(resid)
    rep.append(f"\nresiduals: skew = {sk:.3f}, excess kurtosis = {ku:.3f}  "
               "(RPD is bounded at 0, so a right-skew is expected; with this many replicates the "
               "F-test is robust, Kruskal-Wallis below is the non-parametric check)")
    fig = sm.qqplot(resid, line="s")
    fig.savefig(prefix + "_qq.png", dpi=150)
    plt.close(fig)

    # ---- Kruskal-Wallis per factor
    kw = []
    for f in factors:
        groups = [d["RPD"].to_numpy() for _, d in df.groupby(f)]
        H, p = stats.kruskal(*groups)
        kw.append({"factor": f, "H": H, "p": p, "sig": sig_mark(p, a.alpha)})
    kw = pd.DataFrame(kw).set_index("factor")
    rep.append("\n## Kruskal-Wallis per factor (non-parametric check)\n")
    rep.append(md_table(kw))

    # ---- level means
    lvl = []
    for f in factors:
        g = df.groupby(f)
        for lv, d in g:
            lvl.append({"factor": f, "level": fmt(lv), "meanF": d["BestF"].mean(),
                        "meanRPD": d["RPD"].mean(), "fail": int(d["Fail"].sum()),
                        "T2": int(d["T2Hit"].sum()), "n": len(d)})
    lvl = pd.DataFrame(lvl)
    lvl.to_csv(prefix + "_levelmeans.csv", index=False, encoding="utf-8")

    # ---- Tukey HSD for significant main effects
    sig_main = [f for f in factors if at.loc[f, "PR(>F)"] < a.alpha]
    rep.append("\n## Tukey HSD (significant main effects only)\n")
    tk_all = []
    if not sig_main:
        rep.append("no main effect is significant at alpha = %.2f -> any level is acceptable; "
                   "Rank 1 is kept as the setting." % a.alpha)
    for f in sig_main:
        t = tukey(df, f, a.alpha)
        tk_all.append(t)
        best, same = homogeneous_groups(df, f, a.alpha)
        rep.append(f"- **{f}**: best level = {best}; not different from best: {', '.join(same)}")
    if tk_all:
        pd.concat(tk_all).to_csv(prefix + "_tukey.csv", index=False, encoding="utf-8")

    # does Rank 1 sit in the best group of every significant factor?
    if sig_main:
        rep.append("")
        for f in sig_main:
            best, same = homogeneous_groups(df, f, a.alpha)
            v = fmt(r1[f])
            ok = v in same
            rep.append(f"- Rank 1 {f} = {v}: {'in the best Tukey group' if ok else '**NOT in the best Tukey group**'}")

    # ---- plots
    main_effects_plot(df, factors, prefix + "_main_effects.png",
                      f"{base}: main effects on RPD (mean +/- 95% CI)")
    if phase == "p1":
        it = at.drop(index="Residual")
        it = it[[" x " in i for i in it.index]].sort_values("F", ascending=False)
        if len(it):
            a1, b1 = [x.strip() for x in it.index[0].split(" x ")]
            interaction_plot(df, a1, b1, prefix + f"_interaction_{a1}_{b1}.png")
            rep.append(f"\nstrongest interaction: {it.index[0]} (p = {it['PR(>F)'].iloc[0]:.3g}) -> "
                       f"`{base}_interaction_{a1}_{b1}.png`")

    # ---- Phase 2: Taguchi S/N
    if phase == "p2":
        rows = s.set_index("Row").sort_index()
        sn = []
        for f in factors:
            for lv, d in rows.groupby(f):
                sn.append({"factor": f, "level": fmt(lv), "SN": d["SN_LTB"].mean(), "meanF": d["Mean"].mean()})
        sn = pd.DataFrame(sn)
        delta = sn.groupby("factor")["SN"].agg(lambda x: x.max() - x.min())
        best_lv = sn.loc[sn.groupby("factor")["SN"].idxmax()].set_index("factor")["level"]
        snt = pd.DataFrame({"best level (S/N)": best_lv, "delta S/N": delta,
                            "Rank 1 level": [fmt(r1[f]) for f in best_lv.index]})
        snt = snt.loc[factors].sort_values("delta S/N", ascending=False)
        snt["S/N rank"] = np.arange(1, len(snt) + 1)
        sn.to_csv(prefix + "_sn.csv", index=False, encoding="utf-8")
        rep.append("\n## Taguchi S/N (larger-the-better on F)\n")
        rep.append(md_table(snt, "{:.5f}"))
        in_oa = all(snt.loc[f, "best level (S/N)"] == snt.loc[f, "Rank 1 level"] for f in factors)
        rep.append("\nS/N-optimal combination " + ("= Rank 1." if in_oa else
                   "differs from Rank 1 (it is a predicted point, usually not one of the 27 rows). "
                   "Rank 1 is kept as decided; the S/N table is reported for discussion only."))
        snd = s.copy()
        main_effects_plot(snd.rename(columns={"SN_LTB": "SNv"}), factors, prefix + "_sn_effects.png",
                          f"{base}: S/N main effects (larger is better)", response="SNv", ylabel="S/N (dB)")

    rep.append("\n## Files\n")
    for fn in sorted(os.listdir(outdir)):
        if fn.startswith(base + "_") and not fn.endswith("_runs.csv"):
            rep.append(f"- {fn}")
    with open(prefix + "_report.md", "w", encoding="utf-8") as o:
        o.write("\n".join(rep) + "\n")
    print("\n".join(rep[:4]))
    print(f"\nRank 1: {r1['ConfigKey']}  Mean={r1['Mean']:.6f}  Fail={int(r1['FailLT371'])}  T2={int(r1['T2Hits'])}")
    print(f"ranked: {ranked_path}\nreport: {prefix}_report.md")


if __name__ == "__main__":
    main()
