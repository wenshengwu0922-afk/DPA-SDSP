"""

GA+DDQN 狀態消融分析（配合 deskfan_state_ablation_v2.cpp）

用法: python analyze_state_ablation.py [prefix]      預設 prefix = actabl_B40000

需要: pandas, scipy；有 matplotlib 會另外輸出圖



輸出

  <prefix>_report.txt           : 全部文字結果

  <prefix>_config_table.csv     : 各 config 統計 + 與 FULL / NO_STATE 的配對 Wilcoxon（Holm 校正）

  <prefix>_state_corr.csv       : 狀態間 Spearman 相關（取自 log 的 FULL / FINAL）

  <prefix>_state_action.csv     : greedy 決策時各 action 的狀態平均（z-score）

  <prefix>_action_phase.csv     : 各 config 在預算十分位的 action 使用比例與成功率

  *.png                         : state→action 熱圖、action 使用隨進度變化

"""

import sys

try:

    sys.stdout.reconfigure(encoding="utf-8", errors="replace")   # Windows cp950 終端機 / VS Code 輸出不亂碼、不報錯

except Exception:

    pass

import itertools

import numpy as np

import pandas as pd

from scipy import stats



P = sys.argv[1] if len(sys.argv) > 1 else "actabl_B40000"

out_lines = []





def say(s=""):

    print(s)

    out_lines.append(str(s))





pd.set_option("display.width", 220)

pd.set_option("display.max_columns", 40)

pd.set_option("display.max_rows", 200)



GROUPS = {  # 和 C++ 的 GROUPS 一致

    "HZ": [10, 11, 14, 15, 29], "DM": [12, 13, 21, 22], "VR": [1, 17, 23, 24, 25],

    "SP": [3, 9, 16, 18, 26, 27, 28], "PH": [30, 31, 32],

    "SD": [2, 4, 5, 6, 7, 8, 19, 33, 34], "OF": [20, 35, 36],

}



# --------------------------------------------------------------------------

# 1) 各 config 表現 + 配對檢定

# --------------------------------------------------------------------------

R = pd.read_csv(f"{P}_runs.csv").drop_duplicates(["Config", "Seed"], keep="last")

W = R.pivot(index="Seed", columns="Config", values="BestF")





def holm(pvals):

    p = np.asarray(pvals, float)

    order = np.argsort(p)

    adj = np.empty_like(p)

    m = len(p)

    running = 0.0

    for rank, i in enumerate(order):

        running = max(running, (m - rank) * p[i])

        adj[i] = min(1.0, running)

    return adj





def paired(a, b):

    """回傳 (n, mean diff a-b, Wilcoxon p, a 勝場, b 勝場)"""

    d = (W[a] - W[b]).dropna()

    if len(d) < 5 or np.allclose(d, 0):

        return len(d), d.mean() if len(d) else np.nan, np.nan, (d > 0).sum(), (d < 0).sum()

    p = stats.wilcoxon(d, zero_method="wilcox").pvalue

    return len(d), d.mean(), p, (d > 0).sum(), (d < 0).sum()





tab = R.groupby("Config").agg(n=("BestF", "size"), mean=("BestF", "mean"), std=("BestF", "std"),

                              median=("BestF", "median"), best=("BestF", "max"), worst=("BestF", "min"),

                              conv=("ConvCall", "mean"), sec=("TimeSec", "mean"),

                              states=("ActiveStates", "first")).sort_values("mean", ascending=False)

tab["nStates"] = tab["states"].apply(lambda s: 0 if s == "NONE" else s.count("+") + 1)

tab["fail"] = R.groupby("Config").BestF.apply(lambda s: int((s < 371.0).sum()))   # 沒進 core 盆地的 run 數

tab["hit"] = R.groupby("Config").BestF.apply(lambda s: (s >= 373.0).mean())



for ref in ["FULL_T1", "FULL_A7", "GA_ONLY", "FULL", "NO_STATE"]:

    if ref not in W:

        continue

    others = [c for c in tab.index if c != ref and c in W]

    res = [paired(c, ref) for c in others]

    tab.loc[others, f"d_vs_{ref}"] = [r[1] for r in res]

    tab.loc[others, f"p_vs_{ref}"] = [r[2] for r in res]

    ok = [i for i, r in enumerate(res) if not np.isnan(r[2])]

    adj = holm([res[i][2] for i in ok]) if ok else []

    for j, i in enumerate(ok):

        tab.loc[others[i], f"pHolm_vs_{ref}"] = adj[j]

    tab.loc[others, f"win_vs_{ref}"] = [f"{r[3]}/{r[4]}" for r in res]



say(f"runs = {len(R)}, configs = {R.Config.nunique()}")

say("\n=== Config 排名（依 mean）===")

cols = [c for c in ["n", "nStates", "mean", "std", "median", "best", "worst", "fail", "hit", "d_vs_FULL", "pHolm_vs_FULL",

                    "win_vs_FULL", "d_vs_NO_STATE", "pHolm_vs_NO_STATE", "conv", "sec"] if c in tab]

say(tab[cols].round(4).to_string())

tab.to_csv(f"{P}_config_table.csv")



complete = [c for c in W.columns if W[c].notna().all()]

if len(complete) >= 3:

    fr = stats.friedmanchisquare(*[W[c] for c in complete])

    say(f"\nFriedman（{len(complete)} 個 seed 完整的 config）: chi2={fr.statistic:.3f}, p={fr.pvalue:.4g}")

    ranks = W[complete].rank(axis=1, ascending=False).mean().sort_values()

    say("平均排名（1 = 最好）:\n" + ranks.round(2).to_string())



# --------------------------------------------------------------------------

# 2) 關鍵對照（每一組都在回答一個審稿人會問的問題）

# --------------------------------------------------------------------------

CONTRASTS = [

    ("FULL", "NO_STATE", "狀態資訊有沒有用？（否 → DDQN 只學到固定的 action 偏好）"),

    ("NO_STATE", "RANDOM_OP", "學習 action 偏好本身有沒有用？"),

    ("RANDOM_OP", "GA_ONLY", "局部算子步值不值得花一半 NFE？"),

    ("FULL", "GA_ONLY", "GA+DDQN 整體 vs 純 GA（同 NFE）"),

    ("FULL", "FULL_GAMMA0", "γ>0 有沒有意義？（否 → 其實是 contextual bandit）"),

    ("PROBLEM_ONLY", "GENERIC_ONLY", "問題導向狀態 vs 通用搜尋狀態（論文主張的核心）"),

    ("PROBLEM_ONLY", "FULL", "只用問題導向狀態會不會比全用差？"),

    # ---- 確認實驗（mode = confirm）----

    ("FULL_T1", "RANDOM_T1pls", "學習 vs 隨機（同一組參數與 p_ls，只差誰選動作）"),

    ("FULL_T1", "RANDOM_pls1", "DDQN 最佳 vs 隨機最佳（p_ls=1）"),

    ("FULL_T1", "RANDOM_pls0.5", "DDQN 最佳 vs 隨機（p_ls=0.5）"),

    ("FULL_T1", "NO_STATE_T1", "狀態有沒有用？（T1 參數）"),

    ("FULL_T1", "A6A7_T1", "a1–a5 需不需要？（T1 參數）"),

    ("FULL_T1", "GA_ONLY", "GA+DDQN vs 純 GA"),

    ("FULL_T1", "FULL_OLD", "重調 DDQN 參數有沒有幫助？"),

    ("A6A7_T1", "RANDOM_T1pls", "只給 a6/a7 的 DDQN vs 7 動作隨機"),

    # ---- 確認實驗第 2 輪（mode = confirm2）----

    ("A6A7_T1", "RANDOM_A6A7", "a6/a7 之間：DDQN 選 vs 隨機 50/50（DDQN 貢獻最乾淨的檢定）"),

    ("A6A7_T1", "NO_STATE_A6A7", "a6/a7 之間：狀態有沒有用？"),

    ("NO_STATE_A6A7", "RANDOM_A6A7", "a6/a7 之間：只學固定偏好 vs 隨機"),

    ("FULL_T1_CLIP", "FULL_T1", "截斷負獎勵能不能消除災難 seed？"),

    ("FULL_T1_CLIP", "RANDOM_T1pls", "修正獎勵後的 DDQN vs 隨機（同參數同動作集）"),

    ("FULL_T1_CLIP", "A6A7_T1", "修正獎勵後 7 動作 vs 只用 a6/a7"),

    ("A6A7_T1_CLIP", "A6A7_T1", "截斷負獎勵對 A6A7 的影響"),

    ("A6A7_T1_CLIP", "RANDOM_A6A7", "候選最終版 vs a6/a7 隨機 50/50"),

    ("A6A7_T1_CLIP", "FULL_T1_CLIP", "只用 a6/a7 vs 7 動作（都截斷獎勵）"),

    # ---- 確認實驗第 3 輪（mode = confirm3）----

    ("A6A7_T1_CLIP", "RANDOM_A6A7_p20", "DDQN vs 同頻率隨機（a7 固定 20%）→「什麼時候用」有沒有價值"),

    ("A6A7_T1_CLIP", "NO_STATE_A6A7_CLIP", "狀態有沒有用？（截斷獎勵下）"),

    ("A6A7_T1_CLIP", "A6A7_T1_CLIP_G0", "γ>0 有沒有意義？（否 → contextual bandit 就夠）"),

    ("NO_STATE_A6A7_CLIP", "RANDOM_A6A7_p20", "無狀態學習 vs 同頻率隨機"),

    ("RANDOM_A6A7_p20", "RANDOM_A6A7", "隨機下 a7 比例 20% vs 50%"),

    # ---- 動作消融（mode = action）----

    ("FULL_A7", "GA_ONLY", "GA+DDQN(a1–a7) vs 純 GA（論文主張的門檻）"),

    ("FULL_A7", "RANDOM_A7", "DDQN 選動作比隨機好嗎？（同一動作集）"),

    ("FULL_A7", "NO_STATE_A7", "狀態資訊有沒有用？（a1–a7）"),

    ("FULL_A7", "FULL_A5", "a6/a7 有沒有用？（DDQN 下）"),

    ("RANDOM_A7", "RANDOM_A5", "a6/a7 有沒有用？（隨機選）"),

    ("FULL_A7", "FULL_a6a7", "局部微調 a1–a5 需不需要？"),

    ("FULL_A7", "FULL_A7_wo_a1", "拿掉 a1 會不會變差？（>0 → a1 有貢獻）"),

    ("FULL_A7", "FULL_A7_wo_a2", "拿掉 a2 會不會變差？（>0 → a2 有貢獻）"),

    ("FULL_A7", "FULL_A7_wo_a3", "拿掉 a3 會不會變差？（>0 → a3 有貢獻）"),

    ("FULL_A7", "FULL_A7_wo_a4", "拿掉 a4 會不會變差？（>0 → a4 有貢獻）"),

    ("FULL_A7", "FULL_A7_wo_a5", "拿掉 a5 會不會變差？（>0 → a5 有貢獻）"),

    ("FULL_A7", "FULL_A7_wo_a6", "拿掉 a6 會不會變差？（>0 → a6 有貢獻）"),

    ("FULL_A7", "FULL_A7_wo_a7", "拿掉 a7 會不會變差？（>0 → a7 有貢獻）"),

]

# ---- 收斂速度：找到最終最佳解所用的 NFE（ConvCall，越小越快）----

CV = R.pivot(index="Seed", columns="Config", values="ConvCall")

say("\n=== 收斂速度（ConvCall = 找到最佳解時已用的 NFE；配對 Wilcoxon，Δ<0 表示前者較快）===")

for a_, b_ in [("FULL_A7", "RANDOM_A7"), ("FULL_A7", "NO_STATE_A7"), ("NO_STATE_A7", "RANDOM_A7"),

               ("FULL_A7", "FULL_a6a7"), ("FULL_A7", "GA_ONLY"),

               ("FULL_T1", "RANDOM_T1pls"), ("FULL_T1", "RANDOM_pls1"), ("FULL_T1", "NO_STATE_T1"),

               ("FULL_T1", "A6A7_T1"), ("FULL_T1", "GA_ONLY"), ("FULL_T1", "FULL_OLD"),

               ("A6A7_T1", "RANDOM_A6A7"), ("A6A7_T1", "NO_STATE_A6A7"), ("A6A7_T1", "RANDOM_T1pls"),

               ("FULL_T1_CLIP", "FULL_T1"), ("FULL_T1_CLIP", "RANDOM_T1pls"), ("A6A7_T1_CLIP", "A6A7_T1"),

               ("A6A7_T1_CLIP", "RANDOM_A6A7"), ("A6A7_T1_CLIP", "RANDOM_A6A7_p20"),

               ("A6A7_T1_CLIP", "NO_STATE_A6A7_CLIP"), ("A6A7_T1_CLIP", "A6A7_T1_CLIP_G0"),

               ("A6A7_T1_CLIP", "FULL_T1_CLIP")]:

    if a_ in CV and b_ in CV:

        d = (CV[a_] - CV[b_]).dropna()

        if len(d) >= 5 and not np.allclose(d, 0):

            p_ = stats.wilcoxon(d).pvalue

            say(f"{a_:>12} vs {b_:<12} n={len(d):2d}  ΔConvCall={d.mean():+9.1f}  median Δ={d.median():+9.1f}  "

                f"p={p_:.4f}  前者較快={int((d < 0).sum())}/{len(d)}")



say("（注意：ConvCall 只在兩者最終 F 差不多時才代表「比較快」；最終 F 較低的一方可能只是比較早停滯。看速度請以下面的到達時間為準）")



# ---- 到達時間（confirm3 起才有 _ttt.csv）：gbest 第一次 ≥ 門檻時的 NFE；沒達到 → 以預算上限計（保守）----

try:

    T = pd.read_csv(f"{P}_ttt.csv").drop_duplicates(["Config", "Seed"], keep="last")

except FileNotFoundError:

    T = None

if T is not None and len(T):

    say("\n=== 到達時間（NFE_T1 = 第一次 F≥373.0；NFE_T2 = 第一次 F≥373.7；沒達到以預算上限計）===")

    for c in ["NFE_T1", "NFE_T2"]:

        T[c + "_c"] = np.where(T[c] > 0, T[c], T["Decodes"])

    tt = T.groupby("Config").agg(n=("Seed", "size"),

                                 reach_T1=("NFE_T1", lambda s: (s > 0).mean()), med_T1=("NFE_T1_c", "median"),

                                 reach_T2=("NFE_T2", lambda s: (s > 0).mean()), med_T2=("NFE_T2_c", "median"),

                                 mean_T2=("NFE_T2_c", "mean")).sort_values(["reach_T2", "med_T2"], ascending=[False, True])

    say(tt.round(3).to_string())

    TW = T.pivot(index="Seed", columns="Config", values="NFE_T2_c")

    if "FULL" in TW:   # 狀態消融（stage1f）：每個 config 對 FULL 的到達時間

        for c_ in [c for c in TW.columns if c != "FULL"]:

            d = (TW[c_] - TW["FULL"]).dropna()

            if len(d) >= 5 and not np.allclose(d, 0):

                say(f"{c_:>14} vs FULL  n={len(d):2d}  ΔNFE_T2 mean={d.mean():+8.0f}  median={d.median():+8.0f}  "

                    f"p={stats.wilcoxon(d).pvalue:.4f}  （>0 → 比 FULL 慢）")

    for a_, b_ in [("A6A7_T1_CLIP", "RANDOM_A6A7"), ("A6A7_T1_CLIP", "RANDOM_A6A7_p20"),

                   ("A6A7_T1_CLIP", "NO_STATE_A6A7_CLIP"), ("A6A7_T1_CLIP", "A6A7_T1_CLIP_G0"),

                   ("A6A7_T1_CLIP", "A6A7_T1"), ("A6A7_T1_CLIP", "FULL_T1_CLIP"), ("A6A7_T1_CLIP", "RANDOM_T1pls")]:

        if a_ in TW and b_ in TW:

            d = (TW[a_] - TW[b_]).dropna()

            if len(d) >= 5 and not np.allclose(d, 0):

                say(f"{a_:>14} vs {b_:<18} n={len(d):2d}  ΔNFE_T2 mean={d.mean():+8.0f}  median={d.median():+8.0f}  "

                    f"p={stats.wilcoxon(d).pvalue:.4f}  前者較快={int((d < 0).sum())}/{len(d)}")



say("\n=== 關鍵對照（配對 Wilcoxon，未校正）===")

if "BestF" in R:

    say("命中率（F ≥ 373.0）: " + ", ".join(f"{c}={(W[c].dropna() >= 373.0).mean():.2f}" for c in W.columns))

    say("失敗數（F < 371，沒進 core 盆地）: " + ", ".join(f"{c}={int((W[c].dropna() < 371.0).sum())}/{W[c].notna().sum()}" for c in W.columns))

for a, b, q in CONTRASTS:

    if a in W and b in W:

        n, d, p, wa, wb = paired(a, b)

        say(f"{a:>14} vs {b:<13} n={n:2d}  Δmean={d:+9.4f}  p={p:.4f}  勝/負={wa}/{wb}   ← {q}")

for c in [c for c in W.columns if c.startswith("FINAL_")]:

    for b in ["FULL", "NO_STATE", "GENERIC_ONLY", "RANDOM_OP"]:

        if b in W:

            n, d, p, wa, wb = paired(c, b)

            say(f"{c:>14} vs {b:<13} n={n:2d}  Δmean={d:+9.4f}  p={p:.4f}  勝/負={wa}/{wb}")



# --------------------------------------------------------------------------

# 3) 群組重要度：拿掉掉多少（DROP）、單獨用比沒狀態好多少（ONLY）

# --------------------------------------------------------------------------

if "FULL" in W:

    rows = []

    for g in GROUPS:

        row = {"group": g, "states": ",".join(f"S{i:02d}" for i in GROUPS[g])}

        if f"DROP_{g}" in W:

            n, d, p, *_ = paired("FULL", f"DROP_{g}")

            row.update(drop_loss=d, drop_p=p)

        if f"ONLY_{g}" in W and "NO_STATE" in W:

            n, d, p, *_ = paired(f"ONLY_{g}", "NO_STATE")

            row.update(only_gain=d, only_p=p)

        rows.append(row)

    G = pd.DataFrame(rows)

    if len(G.columns) > 2:

        say("\n=== 群組重要度 ===")

        say("drop_loss = FULL − DROP_g（>0：拿掉會變差 → 有用）；only_gain = ONLY_g − NO_STATE")

        say(G.round(4).to_string(index=False))



# --------------------------------------------------------------------------

# 4) 狀態特徵品質：死特徵、冗餘

# --------------------------------------------------------------------------

try:

    L = pd.read_csv(f"{P}_statelog.csv")

except FileNotFoundError:

    L = None

if L is not None and len(L):

    L = L.drop_duplicates()

    scols = [c for c in L.columns if c.startswith("S") and c[1:3].isdigit()]

    src = L[L.Config == "FULL"] if (L.Config == "FULL").any() else L

    say(f"\n=== 狀態特徵品質（log 來源: {sorted(src.Config.unique())}, 樣本 {len(src)}）===")

    desc = src[scols].agg(["mean", "std", "min", "max"]).T

    desc["uniq"] = src[scols].nunique()

    say(desc.round(4).to_string())

    dead = desc.index[(desc["uniq"] <= 1) | (desc["std"] < 1e-9)].tolist()

    low = desc.index[(desc["std"] < 0.01) & ~desc.index.isin(dead)].tolist()

    say(f"\n常數特徵（完全沒資訊，建議刪）: {dead or '無'}")

    say(f"值域很窄（std<0.01，網路有做輸入標準化所以仍可用，但要留意）: {low or '無'}")



    live = [c for c in scols if c not in dead]

    C = src[live].corr(method="spearman")

    C.to_csv(f"{P}_state_corr.csv")

    pairs = [(a, b, C.loc[a, b]) for a, b in itertools.combinations(live, 2) if abs(C.loc[a, b]) >= 0.85]

    say("\n|Spearman ρ| ≥ 0.85 的冗餘配對（同一對只需留一個）:")

    for a, b, r in sorted(pairs, key=lambda x: -abs(x[2])):

        say(f"  {a} ~ {b}: ρ={r:+.3f}")

    if not pairs:

        say("  無")



    # state → action：greedy 決策（進度 ≥ 0.3，網路已經有學到東西）時各 action 的狀態 z-score 平均

    gsrc = L[(L.Greedy == 1) & (L.Progress >= 0.3)]

    for cfg, df in gsrc.groupby("Config"):

        if df.Action.nunique() < 2:

            say(f"\n[{cfg}] greedy 只選過 action {df.Action.unique()} → 政策沒有依狀態切換")

            continue

        z = (df[live] - df[live].mean()) / df[live].std().replace(0, np.nan)

        M = z.groupby(df.Action).mean().T

        M.columns = [f"a{a + 1}" for a in M.columns]

        M.to_csv(f"{P}_state_action_{cfg}.csv")

        cnt = df.Action.value_counts().sort_index()

        say(f"\n=== [{cfg}] greedy 選擇時的狀態輪廓（z-score，|z|>0.3 才有看頭）===")

        say("各 action 被 greedy 選的次數: " + ", ".join(f"a{a + 1}={n}" for a, n in cnt.items()))

        say(M.round(2).to_string())

        # 每個狀態與 action 的關聯強度（Kruskal-Wallis）→ 網路真的有在「看」哪些狀態

        kw = {}

        for c in live:

            grp = [g[c].values for _, g in df.groupby("Action") if len(g) >= 5]

            if len(grp) >= 2 and np.ptp(df[c]) > 0:

                kw[c] = stats.kruskal(*grp).statistic

        if kw:

            eps2 = pd.Series(kw) / (len(df) - 1)   # ε² 效果量

            say("狀態對 action 選擇的區辨力 ε²（大 → 政策依這個狀態切換 action）:")

            say(eps2.sort_values(ascending=False).head(10).round(4).to_string())



# --------------------------------------------------------------------------

# 5) action 使用隨搜尋進度的變化

# --------------------------------------------------------------------------

try:

    A = pd.read_csv(f"{P}_actions.csv").drop_duplicates(["Config", "Seed", "Decile"], keep="last")

except FileNotFoundError:

    A = None

if A is not None and len(A):

    NA = sum(1 for c in A.columns if c.startswith("used_a"))

    u = [f"used_a{a}" for a in range(1, NA + 1)]

    m = [f"imp_a{a}" for a in range(1, NA + 1)]

    agg = A.groupby(["Config", "Decile"])[u + m].sum()

    share = agg[u].div(agg[u].sum(axis=1).replace(0, np.nan), axis=0)

    succ = pd.DataFrame(agg[m].values / agg[u].replace(0, np.nan).values, index=agg.index,

                        columns=[f"succ_a{a}" for a in range(1, NA + 1)])

    AP = pd.concat([share.add_prefix("share_"), succ], axis=1)

    AP.to_csv(f"{P}_action_phase.csv")

    say("\n=== Action 使用比例 / 成功率（前 30% vs 後 30% 預算）===")

    for cfg in AP.index.get_level_values(0).unique():

        if cfg == "GA_ONLY":

            continue

        d = AP.loc[cfg]

        early, late = d.loc[d.index <= 2].mean(), d.loc[d.index >= 7].mean()

        say(f"[{cfg}] share early " + " ".join(f"{early[f'share_used_a{a}']:.2f}" for a in range(1, NA + 1))

            + " | late " + " ".join(f"{late[f'share_used_a{a}']:.2f}" for a in range(1, NA + 1))

            + " | succ late " + " ".join(f"{late[f'succ_a{a}']:.3f}" for a in range(1, NA + 1)))



# --------------------------------------------------------------------------

# 6) 圖

# --------------------------------------------------------------------------

try:

    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.pyplot as plt



    if A is not None and len(A):

        for cfg in [c for c in AP.index.get_level_values(0).unique() if c != "GA_ONLY" and not c.startswith("RANDOM_OP")]:

            d = AP.loc[cfg][[f"share_used_a{a}" for a in range(1, NA + 1)]]

            fig, ax = plt.subplots(figsize=(6, 3.5))

            ax.stackplot((d.index + 0.5) * 10, d.T.values,

                         labels=["a1 swap", "a2 insert", "a3 damage", "a4 value", "a5 boundary",

                                 "a6 path relink", "a7 subassembly defer"][:NA])

            ax.set_xlabel("NFE budget used (%)"); ax.set_ylabel("action share"); ax.set_ylim(0, 1)

            ax.set_title(cfg); ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1, 1))

            fig.tight_layout(); fig.savefig(f"{P}_actionshare_{cfg}.png", dpi=200); plt.close(fig)



    if L is not None and len(L):

        for cfg, df in L[(L.Greedy == 1) & (L.Progress >= 0.3)].groupby("Config"):

            if df.Action.nunique() < 2:

                continue

            live = [c for c in df.columns if c.startswith("S") and df[c].std() >= 0.01]

            z = (df[live] - df[live].mean()) / df[live].std()

            M = z.groupby(df.Action).mean().T

            fig, ax = plt.subplots(figsize=(4 + 0.5 * M.shape[1], 0.3 * len(live) + 1.5))

            im = ax.imshow(M.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")

            ax.set_xticks(range(M.shape[1])); ax.set_xticklabels([f"a{a + 1}" for a in M.columns])

            ax.set_yticks(range(len(live))); ax.set_yticklabels(live, fontsize=7)

            fig.colorbar(im, ax=ax, label="mean z-score"); ax.set_title(f"{cfg}: state profile per chosen action")

            fig.tight_layout(); fig.savefig(f"{P}_stateaction_{cfg}.png", dpi=200); plt.close(fig)

    say("\n(圖已輸出為 png)")

except ImportError:

    say("\n(沒有 matplotlib，略過畫圖)")



with open(f"{P}_report.txt", "w", encoding="utf-8") as f:

    f.write("\n".join(out_lines))

print(f"\nSaved: {P}_report.txt, {P}_config_table.csv")