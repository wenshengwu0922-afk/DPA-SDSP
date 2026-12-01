"""
QL-PSO grid search 結果分析
用法: python analyze_qlpso_grid.py qlpso_grid_summary.csv qlpso_grid_runs.csv
需要: pandas；ANOVA 需要 statsmodels（沒有就跳過）
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows cp950 終端機 / VS Code 輸出不亂碼、不報錯
except Exception:
    pass
import pandas as pd

sum_path = sys.argv[1] if len(sys.argv) > 1 else "qlpso_grid_N100_B40000_summary.csv"
runs_path = sys.argv[2] if len(sys.argv) > 2 else "qlpso_grid_N100_B40000_runs.csv"

FACTORS = ["K", "alpha", "gamma", "epsilon", "exchange_rate", "gbest_ox_rate", "dedupe"]

S = pd.read_csv(sum_path).drop_duplicates("key", keep="last")
R = pd.read_csv(runs_path).drop_duplicates(["key", "seed"], keep="last")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)

print(f"configs = {len(S)}, runs = {len(R)}")
print(f"global best F in grid = {R['best_F'].max():.6f}\n")

# ---- Top 15（mean 高 → std 低）----
top = S.sort_values(["mean", "std"], ascending=[False, True]).head(15)
print("=== Top 15 configs (by mean, then std) ===")
print(top[FACTORS + ["best", "mean", "std", "median", "worst", "mean_conv_call", "mean_time_sec"]]
      .to_string(index=False))

# ---- 忠於原文設定的最佳 ----
faithful = S[(S["gbest_ox_rate"] == 0) & (S["dedupe"] == 0)]
print("\n=== Best FAITHFUL config (gbest_ox=0, dedupe=0) ===")
print(faithful.sort_values(["mean", "std"], ascending=[False, True]).head(3)[FACTORS + ["best", "mean", "std"]]
      .to_string(index=False))

PAPER = {"N": 100, "K": 20, "alpha": 0.01, "gamma": 0.9, "epsilon": 0.3,
         "exchange_rate": 0.3, "gbest_ox_rate": 0.0, "dedupe": 0}
def is_paper(df, skip=None):
    m = pd.Series(True, index=df.index)
    for k, v in PAPER.items():
        if k != skip:
            m &= (df[k] - v).abs() < 1e-12
    return m

orig = S[is_paper(S)]
if len(orig):
    print("\n=== Paper setting with N fixed (N100 K20 a0.01 e0.3 x0.3) ===")
    print(orig[["best", "mean", "std", "median", "worst"]].to_string(index=False))

# ---- 單因子敏感度（其餘固定在原文參數）----
print("\n=== One-at-a-time sensitivity around paper setting ===")
for f in FACTORS:
    sub = S[is_paper(S, skip=f)].sort_values(f)
    if len(sub) > 1:
        print(f"\n[{f}]")
        print(sub[[f, "best", "mean", "std", "mean_conv_call"]].to_string(index=False))

# ---- 主效果（每個因子各水準的平均 mean F）----
print("\n=== Main effects (mean of run-level best_F per level) ===")
for f in FACTORS:
    g = R.groupby(f)["best_F"].agg(["mean", "std", "count"])
    print(f"\n[{f}]")
    print(g.to_string())

# ---- 命中率：達到 grid 內全域最佳的比例 ----
gbest = R["best_F"].max()
R["hit"] = (R["best_F"] >= gbest - 1e-9).astype(int)
hit = R.groupby("key")["hit"].mean().rename("hit_rate")
S2 = S.merge(hit, left_on="key", right_index=True)
print("\n=== Top 10 by hit rate of grid-best F ===")
print(S2.sort_values(["hit_rate", "mean"], ascending=False).head(10)[FACTORS + ["hit_rate", "mean", "std"]]
      .to_string(index=False))

# ---- ANOVA（主效果）----
try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    formula = "best_F ~ " + " + ".join(f"C({f})" for f in FACTORS)
    model = smf.ols(formula, data=R).fit()
    print("\n=== ANOVA (Type II, main effects, run-level) ===")
    print(anova_lm(model, typ=2).to_string())
except ImportError:
    print("\n(statsmodels 未安裝，跳過 ANOVA: pip install statsmodels)")

S2.sort_values(["mean", "std"], ascending=[False, True]).to_csv("qlpso_grid_N100_B40000_ranked.csv", index=False)
print("\nSaved: qlpso_grid_N100_B40000_ranked.csv")
