"""
題目貢獻實驗分析：模型要素的價值（deskfan_model_value.exe 的輸出）
用法: python analyze_model_value.py [modelvalue_B40000_runs.csv]
需要: pandas, scipy；有 matplotlib 會另存敏感度圖

輸出
  modelvalue_report.txt          全部文字結果
  modelvalue_tableA.csv          A 組：以簡化模型規劃、以完整模型評估（遺憾與預測偏差）
  modelvalue_tableB.csv          B 組：選擇性終止 vs 完全拆卸 vs 只拆危害件
  modelvalue_tableC.csv          C 組：參數敏感度（最佳計畫之利潤、終止點、組成）
  modelvalue_sensitivity.png     C 組敏感度圖（最佳利潤與終止點 k* 對參數倍率）

名詞
  F*            完整模型下已知最佳值（A0_FULL 與所有計畫以完整模型重新評估之最大值）
  F_own         規劃模型自己預測之目標值
  F_true        同一計畫（同一排列、同一終止點）以完整模型評估之實際值
  遺憾 regret   F* − F_true（以簡化模型規劃所損失之利潤）
  預測偏差 bias F_own − F_true（簡化模型對自身計畫利潤之高估；> 0 表示過度樂觀）
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import numpy as np
import pandas as pd
from scipy import stats

path = sys.argv[1] if len(sys.argv) > 1 else "modelvalue_B40000_runs.csv"
D = pd.read_csv(path).drop_duplicates(["Scenario", "Seed"], keep="last")
D["StopSet"] = D["StopSet"].fillna("").astype(str)
D["set"] = D["StopSet"].apply(lambda s: frozenset(int(x) for x in s.split()) if s.strip() else frozenset())
pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 40)
out = []


def say(s=""):
    print(s)
    out.append(str(s))


def holm(p):
    p = np.asarray(p, float)
    idx = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def jacc(a, b):
    return len(a & b) / len(a | b) if (a | b) else 1.0


if "A0_FULL" not in set(D.Scenario):
    sys.exit("找不到 A0_FULL（完整模型）結果")

A0 = D[D.Scenario == "A0_FULL"].set_index("Seed")
AB = D[D.Group.isin(["A", "B"])]
Fstar = max(A0.F_own.max(), AB.F_true_reopt.max())
ref = A0.loc[A0.F_own.idxmax()]
ref_set = ref["set"]
say(f"資料：{path}，{len(D)} runs，{D.Scenario.nunique()} 個情境，seeds {sorted(D.Seed.unique())[0]}–{sorted(D.Seed.unique())[-1]}")
say(f"F*（完整模型已知最佳）= {Fstar:.4f}；參考計畫 = A0_FULL seed {ref.name}：k* = {int(ref.kStar_own)}，"
    f"終止前拆除 {len(ref_set)} 件")
if (D.SeqSame != 1).any():
    say("⚠ 有計畫在完整模型下解碼序列不同（SeqSame = 0），請檢查")

# ============================ A 組 ============================
NAME_A = {"A0_FULL": "完整模型", "A1_NO_PROP": "不考慮損傷傳遞 (π=0)", "A2_STATIC_FAIL": "不考慮損傷回饋（靜態 φ）",
          "A3_DET_NDR": "確定性非破壞解除 (φ≡0)", "A4_NO_DPP_AVG": "無 DPP 狀態（δ⁰ 取平均）",
          "A5_NO_DPP_NEW": "無 DPP 狀態（δ⁰=0 視為全新）"}
rows, pvals = [], []
for sc in [s for s in NAME_A if s in set(D.Scenario)]:
    G = D[D.Scenario == sc].set_index("Seed")
    regret = Fstar - G.F_true_fixed
    bias = G.F_own - G.F_true_fixed
    common = G.index.intersection(A0.index)
    d = (A0.loc[common, "F_own"] - G.loc[common, "F_true_fixed"])
    p = stats.wilcoxon(d).pvalue if sc != "A0_FULL" and len(d) >= 5 and not np.allclose(d, 0) else np.nan
    rows.append(dict(
        scenario=sc, name=NAME_A[sc], n=len(G),
        F_pred=G.F_own.mean(), F_true=G.F_true_fixed.mean(), F_true_sd=G.F_true_fixed.std(),
        F_true_best=G.F_true_fixed.max(), F_true_worst=G.F_true_fixed.min(),
        regret=regret.mean(), regret_pct=100 * regret.mean() / abs(Fstar),
        bias=bias.mean(), bias_pct=100 * bias.mean() / abs(G.F_true_fixed.mean()),
        F_true_reopt=G.F_true_reopt.mean(),
        k_median=G.kStar_own.median(), k_min=G.kStar_own.min(), k_max=G.kStar_own.max(),
        jaccard_vs_ref=np.mean([jacc(s, ref_set) for s in G["set"]]),
        expDestr_true=G.ExpDestr_true.mean(), p_vs_full=p))
TA = pd.DataFrame(rows)
ok = TA.p_vs_full.notna()
if ok.any():
    TA.loc[ok, "p_holm"] = holm(TA.loc[ok, "p_vs_full"].values)
say("\n" + "=" * 110)
say("A 組｜模型要素的價值：以簡化模型規劃，再以完整模型評估同一計畫")
say("  F_pred = 規劃模型自己預測；F_true = 完整模型評估（同一排列、同一終止點）；regret = F* − F_true；"
    "bias = F_pred − F_true（> 0 表示高估）")
say("  F_true_reopt = 同一拆卸序列、但以完整模型重新選終止點；jaccard_vs_ref = 終止前拆除集合與參考計畫之相似度")
say("  p = 配對 Wilcoxon（同 seed：A0_FULL 之 F vs 該簡化模型計畫之 F_true），Holm 校正")
say("=" * 110)
say(TA.drop(columns=["name"]).round(4).to_string(index=False))
TA.to_csv("modelvalue_tableA.csv", index=False, encoding="utf-8-sig")

# ============================ B 組 ============================
NAME_B = {"A0_FULL": "選擇性終止（最佳 k）", "B1_COMPLETE": "完全拆卸 (k=n)",
          "B2_HAZARD_ONLY": "終止於最後危害件（位置不限；僅供參考）", "B3_MIN_DEPTH": "最淺拆解（只拆到能取出危害件）"}
rows = []
for sc in [s for s in NAME_B if s in set(D.Scenario)]:
    G = D[D.Scenario == sc].set_index("Seed")
    common = G.index.intersection(A0.index)
    d = A0.loc[common, "F_own"] - G.loc[common, "F_true_fixed"]
    p = stats.wilcoxon(d).pvalue if sc != "A0_FULL" and len(d) >= 5 and not np.allclose(d, 0) else np.nan
    b = G.loc[G.F_true_fixed.idxmax()]
    rows.append(dict(scenario=sc, name=NAME_B[sc], n=len(G), F_mean=G.F_true_fixed.mean(), F_sd=G.F_true_fixed.std(),
                     F_best=G.F_true_fixed.max(), gap_pct=100 * (Fstar - G.F_true_fixed.max()) / abs(Fstar),
                     k_best=int(b.kStar_own), removed_best=len(b["set"]),
                     val_best=b.Val_true, cost_best=b.Cost_true, resid_best=b.Resid_true,
                     expDestr_best=b.ExpDestr_true, p_vs_full=p))
TB = pd.DataFrame(rows)
say("\n" + "=" * 110)
say("B 組｜選擇性終止的價值（完整模型；最佳計畫之利潤組成：回收價值 − 拆卸成本 + 殘體價值）")
say("  B2 不限制危害件位置，搜尋會把危害件往後排而近似最佳終止點，不代表「只拆危害件」；論文請用 B3")
say("=" * 110)
say(TB.drop(columns=["name"]).round(4).to_string(index=False))
TB.to_csv("modelvalue_tableB.csv", index=False, encoding="utf-8-sig")

# ============================ C 組 ============================
PARAMS = [("w", "單位時間拆卸成本 w"), ("pi", "條件受損機率 π"), ("Fl0", "基礎非破壞解除失敗率 φ⁰"),
          ("Dm0", "初始受損機率 δ⁰（產品狀態）"), ("r3", "殘體材料回收比例 r3")]
ALIAS0 = {"pi": "A1_NO_PROP", "Dm0": "A5_NO_DPP_NEW"}    # 倍率 0 之結果沿用 A 組（同模型、同 seeds）
rows = []
for par, label in PARAMS:
    parts = [D[(D.Group == "C") & (D.Param == par)], A0.reset_index().assign(Level=1.0)]
    if par in ALIAS0 and ALIAS0[par] in set(D.Scenario):
        parts.append(D[D.Scenario == ALIAS0[par]].assign(Level=0.0))
    G = pd.concat(parts, ignore_index=True)
    for lv, H in sorted(G.groupby("Level"), key=lambda kv: kv[0]):
        b = H.loc[H.F_own.idxmax()]
        rows.append(dict(param=par, label=label, level=lv, n=len(H), F_best=b.F_own, F_mean=H.F_own.mean(),
                         F_sd=H.F_own.std(), k_best=int(b.kStar_own), k_median=H.kStar_own.median(),
                         removed_best=len(b["set"]), expDestr_best=b.ExpDestr_own,
                         val_best=b.Val_own, cost_best=b.Cost_own, resid_best=b.Resid_own,
                         added_vs_ref=" ".join(map(str, sorted(b["set"] - ref_set))),
                         dropped_vs_ref=" ".join(map(str, sorted(ref_set - b["set"])))))
TC = pd.DataFrame(rows)
say("\n" + "=" * 110)
say("C 組｜參數敏感度（完整模型、單一參數乘上倍率；1.0 倍 = A0_FULL）")
say("  F_best / k_best / removed_best = 各倍率下所有 seeds 中最佳計畫之利潤、終止點、終止前拆除件數")
say("  added / dropped_vs_ref = 最佳計畫相對於參考計畫（完整模型最佳）多拆 / 少拆之零件")
say("=" * 110)
for par, label in PARAMS:
    T = TC[TC.param == par]
    if len(T) <= 1:
        continue
    say(f"\n[{label}]")
    say(T.drop(columns=["param", "label"]).round(4).to_string(index=False))
TC.to_csv("modelvalue_tableC.csv", index=False, encoding="utf-8-sig")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ps = [p for p in PARAMS if (TC.param == p[0]).sum() > 1]
    fig, axes = plt.subplots(1, len(ps), figsize=(3.3 * len(ps), 3.0), squeeze=False)
    for ax, (par, label) in zip(axes[0], ps):
        T = TC[TC.param == par].sort_values("level")
        ax.plot(T.level, T.F_best, "o-", color="#2E75B6")
        ax.set_xlabel(f"{par} ×")
        ax.set_ylabel("best profit", color="#2E75B6")
        ax2 = ax.twinx()
        ax2.plot(T.level, T.k_best, "s--", color="#C55A11")
        ax2.set_ylabel("k*", color="#C55A11")
        ax.set_title(par)
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("modelvalue_sensitivity.png", dpi=200)
    say("\nSaved figure: modelvalue_sensitivity.png")
except ImportError:
    say("\n(matplotlib 未安裝，略過敏感度圖)")

with open("modelvalue_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("Saved: modelvalue_report.txt, modelvalue_tableA.csv, modelvalue_tableB.csv, modelvalue_tableC.csv")
