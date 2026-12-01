"""
MBO-QL grid search 結果分析（Yang et al., IEEE T-ASE 2026 改編）
用法: python analyze_mboql_grid.py [summary.csv] [runs.csv]
需要: pandas；ANOVA 需要 statsmodels（沒有就跳過）
輸出: mboql_grid_N100_B40000_ranked.csv（第 1 列 = deskfan_mboql_tuned.exe 預設讀取的參數）
排序: 平均最終 F 由大到小，平手看標準差由小到大（與 QL-PSO / QL-GA / DMACO 網格相同）
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import pandas as pd

sum_path = sys.argv[1] if len(sys.argv) > 1 else "mboql_grid_N100_B40000_summary.csv"
runs_path = sys.argv[2] if len(sys.argv) > 2 else "mboql_grid_N100_B40000_runs.csv"

S = pd.read_csv(sum_path).drop_duplicates("key", keep="last")
R = pd.read_csv(runs_path).drop_duplicates(["key", "seed"], keep="last")
for df in (S, R):
    df["kx"] = df["k"].astype(str) + "/" + df["x"].astype(str)
    df["per_tour"] = df["k"] + (df["N"] - 1) * (df["k"] - df["x"])      # 每一輪的評估次數

paper_mask_S = (S.k == 60)
paper_mask_R = (R.k == 60)
Sg, Rg = S[~paper_mask_S], R[~paper_mask_R]                               # 全因子網格（不含原文參數）

FACTORS = ["variant", "kx", "m", "alpha", "gamma", "q0"]
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)

print(f"configs = {len(S)}（全因子 {len(Sg)} + 原文參數 {paper_mask_S.sum()}），runs = {len(R)}，"
      f"grid best F = {R['best_F'].max():.6f}\n")

cols = ["variant", "k", "x", "m", "alpha", "gamma", "q0", "per_tour", "mean_tours",
        "best", "mean", "std", "median", "worst", "n_reach_T2", "mean_kStar", "mean_conv_call"]
rank = S.sort_values(["mean", "std"], ascending=[False, True]).reset_index(drop=True)
print("=== Top 15 configs (by mean, then std) ===")
print(rank.head(15)[cols].to_string(index=False))

print("\n=== 各變體 × Q 初始值之最佳 ===")
for v in sorted(S.variant.unique()):
    for q in sorted(S.q0.unique()):
        top = rank[(rank.variant == v) & (rank.q0 == q)].head(1)
        if len(top):
            print(f"QL{v}, q0={q:g}: rank {top.index[0] + 1}/{len(rank)}")
            print(top[cols].to_string(index=False))

paper = rank[rank.k == 60]
if len(paper):
    print("\n=== 原文參數（Yang et al. 2026：QL1 k=60 x=40 α=0.9 γ=0.3；QL2 k=60 x=20 α=0.8 γ=0.3）===")
    print("  （原文 m 未報告，故配 m = 5/10/20；排名含全部組合）")
    out = paper[cols].copy()
    out.insert(0, "rank", paper.index + 1)
    print(out.to_string(index=False))

print("\n=== Main effects（全因子網格，run-level best_F）===")
for f in FACTORS:
    print(f"\n[{f}]")
    print(Rg.groupby(f)["best_F"].agg(["mean", "std", "count"]).to_string())

print("\n=== 算子使用比例與獎勵分布（全因子網格，各變體 × q0 平均）===")
ops = [f"op{i}" for i in range(1, 6)]
names = ["Inversion", "BindIns", "Insertion", "Reverse", "Swap"]
tot = Rg[ops].sum(axis=1)
use = Rg[ops].div(tot, axis=0)
use.columns = names
use["variant"] = Rg["variant"]
use["q0"] = Rg["q0"]
print(use.groupby(["variant", "q0"]).mean().round(3).to_string())
dom = pd.DataFrame({"variant": Rg["variant"], "q0": Rg["q0"],
                    "dominant_share": Rg[ops].max(axis=1) / tot,
                    "locked(>0.95)": (Rg[ops].max(axis=1) / tot) > 0.95})
print("\n單一 run 中最常用算子之比例（鎖定程度）")
print(dom.groupby(["variant", "q0"]).mean().round(3).to_string())
rw = Rg[["r0", "r1", "r2"]].div(Rg[["r0", "r1", "r2"]].sum(axis=1), axis=0)
rw["variant"] = Rg["variant"]
rw["q0"] = Rg["q0"]
print("\n獎勵比例（r0 = 較差、r1 = 相等、r2 = 改善）")
print(rw.groupby(["variant", "q0"]).mean().round(3).to_string())

try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    model = smf.ols("best_F ~ " + " + ".join(f"C({f})" for f in FACTORS), data=Rg).fit()
    print("\n=== ANOVA (Type II, main effects) ===")
    print(anova_lm(model, typ=2).to_string())
except ImportError:
    print("\n(statsmodels 未安裝，跳過 ANOVA: pip install statsmodels)")

rank.to_csv("mboql_grid_N100_B40000_ranked.csv", index=False)
print("\nSaved: mboql_grid_N100_B40000_ranked.csv（第 1 列 = 正式實驗參數）")
