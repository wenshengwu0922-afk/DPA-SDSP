"""
GA+DDQN 參數網格分析
用法: python analyze_ga_ddqn_grid.py [prefix]     預設 prefix = gaddqn_grid2_B40000_FULL
需要: pandas；ANOVA 需要 statsmodels（沒有就跳過）
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows cp950 終端機 / VS Code 輸出不亂碼、不報錯
except Exception:
    pass
import pandas as pd

P = sys.argv[1] if len(sys.argv) > 1 else "gaddqn_grid2_B40000_FULL"
S = pd.read_csv(f"{P}_summary.csv").drop_duplicates("key", keep="last")
R = pd.read_csv(f"{P}_runs.csv").drop_duplicates(["key", "seed"], keep="last")
PARAMS = ["pc", "pm", "tour_k", "delta_s", "delta_M", "ell_max", "kappa", "r_invalid", "gamma", "lr",
          "batch", "replay", "target_sync", "hidden", "eps0", "eps_min", "eps_horizon", "p_ls", "dedupe"]
pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)

full = S[S.n == S.n.max()]
print(f"configs = {len(S)}（完整 {len(full)}），runs = {len(R)}，全網格最佳 F = {R.BestF.max():.4f}")
print("參考（tuning seeds 1001–1010）：QL-PSO 391.3、DMACO 389.2、QL-GA 382.5\n")

cols = PARAMS + ["mean", "std", "best", "worst", "mean_kStar", "frac_kStar_le40", "mean_time"]
print("=== Top 15（依 mean，只看 10 seeds 跑完的）===")
print(full.sort_values(["mean", "std"], ascending=[False, True]).head(15)[cols]
      .round({c: 4 for c in ["mean", "std", "best", "worst", "mean_time"]}).to_string(index=False))

anchors = {
    "原設定": (full.pc == 0.8) & (full.pm == 0.3) & (full.tour_k == 2) & (full.delta_s == 3) & (full.delta_M == 5)
              & (full.ell_max == 6) & (full.kappa == 0.1) & (full.r_invalid == -0.1) & (full.gamma == 0.9)
              & (full.lr == 5e-4) & (full.batch == 64) & (full.replay == 20000) & (full.target_sync == 100)
              & (full.hidden == 64) & (full.eps0 == 1.0) & (full.eps_min == 0.05) & (full.eps_horizon == 100),
}
base = anchors["原設定"]
print("\n=== 錨點（原設定 ± p_ls / dedupe）===")
for _, r in full[base].sort_values("mean", ascending=False).iterrows():
    rank = int((full["mean"] > r["mean"]).sum()) + 1
    print(f"p_ls={r.p_ls:<5} dedupe={int(r.dedupe)}  mean={r['mean']:.4f}  std={r['std']:.3f}  "
          f"k*≤40 比例={r.frac_kStar_le40:.2f}  排名 {rank}/{len(full)}")

print("\n=== 主效應（run 層級 BestF；看 mean 差距與「進早停區」比例）===")
R["early"] = (R.kStar <= 40).astype(float)
VAR = [f for f in PARAMS if R[f].nunique() > 1]   # 只分析有變動的參數（第三輪 GA 參數固定）
for f in VAR:
    t = R.groupby(f).agg(mean=("BestF", "mean"), std=("BestF", "std"), early=("early", "mean"), n=("BestF", "size"))
    print(f"\n[{f}]  range={t['mean'].max() - t['mean'].min():.3f}")
    print(t.round(4).to_string())

print("\n=== mean 與「k*≤40 比例」的關係（驗證：結果好壞是否取決於有沒有進早停區）===")
print(f"Spearman ρ(mean, frac_kStar_le40) = {full['mean'].corr(full['frac_kStar_le40'], method='spearman'):.3f}")

try:
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    m = smf.ols("BestF ~ " + " + ".join(f"C({f})" for f in VAR), data=R).fit()
    a = anova_lm(m, typ=2)
    a["eta2"] = a["sum_sq"] / a["sum_sq"].sum()
    print("\n=== ANOVA（Type II 主效應；eta2 = 解釋變異比例）===")
    print(a.sort_values("eta2", ascending=False).round(4).to_string())
except ImportError:
    print("\n(statsmodels 未安裝，略過 ANOVA：pip install statsmodels)")
except Exception as e:
    print(f"\n(ANOVA 略過：{e})")

full.sort_values(["mean", "std"], ascending=[False, True]).to_csv(f"{P}_ranked.csv", index=False)
print(f"\nSaved: {P}_ranked.csv")
