"""
DMACO grid search result analysis.
Run in the folder containing:
  dmaco_grid_A100_B40000_summary.csv
  dmaco_grid_A100_B40000_runs.csv
Output:
  dmaco_grid_A100_B40000_ranked.csv
Only configs with all tuning seeds 1001-1010 are eligible for ranking.
"""

import sys
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

SUM = sys.argv[1] if len(sys.argv) > 1 else "dmaco_grid_A100_B40000_summary.csv"
RUN = sys.argv[2] if len(sys.argv) > 2 else "dmaco_grid_A100_B40000_runs.csv"
EXPECTED = set(range(1001, 1011))
FACTORS = ["alpha", "beta", "gamma", "rho", "omega",
           "r1_0", "r1_G", "r2_0", "r2_G", "r3_0", "r3_G"]

S = pd.read_csv(SUM).drop_duplicates("key", keep="last")
R = pd.read_csv(RUN).drop_duplicates(["key", "seed"], keep="last")

if "n_seeds" not in S.columns:
    raise SystemExit("summary CSV lacks n_seeds")
if not {"key", "seed", "best_F"}.issubset(R.columns):
    raise SystemExit("runs CSV lacks key/seed/best_F")

good_keys = []
for key, g in R.groupby("key"):
    if set(g["seed"].astype(int)) == EXPECTED and len(g) == len(EXPECTED):
        good_keys.append(key)

full = S[S["key"].isin(good_keys)].copy()
if full.empty:
    raise SystemExit("No complete config with seeds 1001-1010.")

rank = full.sort_values(["mean", "std"], ascending=[False, True]).reset_index(drop=True)

print(f"configs={len(S)}, complete={len(rank)}, runs={len(R)}")
print(f"grid best F={R.loc[R.key.isin(good_keys), 'best_F'].max():.6f}")
print("\n=== Top 15 configs (mean desc, std asc) ===")
cols = [c for c in FACTORS + ["best", "mean", "std", "median", "worst",
                              "mean_kStar", "mean_conv_call", "mean_time_sec"] if c in rank.columns]
print(rank.head(15)[cols].to_string(index=False))

print("\n=== Main effects (complete runs only) ===")
Rg = R[R.key.isin(good_keys)].copy()
for f in FACTORS:
    if f in Rg.columns and Rg[f].nunique() > 1:
        print(f"\n[{f}]")
        print(Rg.groupby(f)["best_F"].agg(["mean", "std", "count"]).to_string())

try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    var = [f for f in FACTORS if f in Rg.columns and Rg[f].nunique() > 1]
    if var:
        model = smf.ols("best_F ~ " + " + ".join(f"C({f})" for f in var), data=Rg).fit()
        print("\n=== ANOVA (Type II, main effects) ===")
        print(anova_lm(model, typ=2).to_string())
except ImportError:
    print("\n(statsmodels not installed; ANOVA skipped)")
except Exception as e:
    print(f"\n(ANOVA skipped: {e})")

out = "dmaco_grid_A100_B40000_ranked.csv"
rank.to_csv(out, index=False)
print(f"\nSaved: {out}")
print("Winner = first row. Update deskfan_dmaco_tuned.cpp with that row.")
