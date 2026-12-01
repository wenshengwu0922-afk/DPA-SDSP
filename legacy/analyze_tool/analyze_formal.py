"""
正式實驗分析（30 個正式 seeds；GA+DDQN 家族 + QL-PSO / QL-GA / DMACO / MBO-QL）
用法: python analyze_formal.py                 → 讀目前資料夾所有 formal_B<預算>_* 檔
需要: pandas, scipy

讀入
  formal_B<預算>_runs.csv / _ttt.csv   ← deskfan_state_ablation_v2.exe formal formal 8 <預算>
  formal_B<預算>_QL_PSO.csv            ← deskfan_qlpso_tuned.exe <預算>
  formal_B<預算>_QL_GA.csv             ← deskfan_qlga_tuned.exe <預算>
  formal_B<預算>_DMACO.csv             ← deskfan_dmaco_tuned.exe <預算>
  formal_B<預算>_MBO_QL.csv            ← deskfan_mboql_tuned.exe <預算>（事後補入之 baseline，見下）

預先指定（跑之前就定好，跑完不改）
  家族 A：PROPOSED vs 各 baseline（QL_PSO、QL_GA、DMACO、GA_ONLY）→ 主要預算 40000（baseline 的調參預算）
          MBO_QL 為正式實驗後才補入之 baseline；有檔案時一併列入家族 A 做 Holm 校正（比較數 4 → 5，較保守）
  家族 B：PROPOSED vs 各消融（ABL_*）                              → 主要預算 10000（有區分力的預算）
  每個家族、每個預算內做 Holm 校正；其他預算列為次要結果
  指標：最終 F（配對 Wilcoxon，雙尾）、失敗（F<371，配對 exact McNemar）、到達 373.0 的 NFE（未達以預算計）

輸出
  formal_report.txt       全部文字結果
  formal_summary.csv      每個 config × 預算的統計（長表）
  formal_paper_table.csv  論文主表（config × 預算：mean ± std、失敗數）
"""
import sys
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import glob
import os
import re
import numpy as np
import pandas as pd
from scipy import stats

FAIL_F, HIT_F = 371.0, 373.0
PROP = "PROPOSED"
BASELINES = ["QL_PSO", "QL_GA", "DMACO", "MBO_QL", "GA_ONLY"]
PRIMARY = {"A": 40000, "B": 10000}
NAMES = {"PROPOSED": "GA+DDQN (proposed)", "ABL_FULL36": "w/ all 36 states", "ABL_NO_STATE": "w/o state",
         "ABL_NO_CLIP": "w/o reward clipping", "ABL_GAMMA0": "γ = 0", "ABL_7ACT": "7 actions (a1–a7)",
         "ABL_RAND_P20": "random, a7 20%", "ABL_RAND_50": "random 50/50", "GA_ONLY": "GA only",
         "QL_PSO": "QL-PSO", "QL_GA": "QL-GA", "DMACO": "DMACO", "MBO_QL": "MBO-QL"}
out = []


def say(s=""):
    print(s)
    out.append(str(s))


pd.set_option("display.width", 230)
pd.set_option("display.max_columns", 30)


def load(budget):
    frames = []
    rp = f"formal_B{budget}_runs.csv"
    if os.path.exists(rp):
        R = pd.read_csv(rp).drop_duplicates(["Config", "Seed"], keep="last")
        R = R[["Config", "Seed", "BestF", "kStar", "ConvCall", "Decodes", "TimeSec"]]
        tp = f"formal_B{budget}_ttt.csv"
        if os.path.exists(tp):
            T = pd.read_csv(tp).drop_duplicates(["Config", "Seed"], keep="last")[["Config", "Seed", "NFE_T1", "NFE_T2"]]
            R = R.merge(T, on=["Config", "Seed"], how="left")
        frames.append(R)
    for alg in ["QL_PSO", "QL_GA", "DMACO", "MBO_QL"]:
        bp = f"formal_B{budget}_{alg}.csv"
        if os.path.exists(bp):
            frames.append(pd.read_csv(bp).drop_duplicates(["Config", "Seed"], keep="last"))
    if not frames:
        return None
    D = pd.concat(frames, ignore_index=True)
    D["Budget"] = budget
    for c in ["NFE_T1", "NFE_T2"]:
        if c not in D:
            D[c] = np.nan
        D[c + "_c"] = np.where(D[c] > 0, D[c], budget)   # 沒達到 → 以預算上限計（保守）
    D["fail"] = D.BestF < FAIL_F
    return D


def cp_ci(k, n, a=0.05):
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return lo, hi


def holm(p):
    p = np.asarray(p, float)
    idx = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for r, i in enumerate(idx):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def compare(D, a, others):
    rows = []
    W = D.pivot(index="Seed", columns="Config", values="BestF")
    Fm = D.pivot(index="Seed", columns="Config", values="fail")
    T2 = D.pivot(index="Seed", columns="Config", values="NFE_T2_c")
    for b in others:
        if a not in W or b not in W:
            continue
        d = (W[a] - W[b]).dropna()
        p = stats.wilcoxon(d).pvalue if len(d) >= 5 and not np.allclose(d, 0) else np.nan
        fa, fb = Fm.loc[d.index, a].astype(bool), Fm.loc[d.index, b].astype(bool)
        n01, n10 = int((~fa & fb).sum()), int((fa & ~fb).sum())      # 只有對方失敗 / 只有我方失敗
        pm = stats.binomtest(n10, n01 + n10, 0.5).pvalue if n01 + n10 > 0 else 1.0
        dt = (T2[a] - T2[b]).dropna()
        pt = stats.wilcoxon(dt).pvalue if len(dt) >= 5 and not np.allclose(dt, 0) else np.nan
        rows.append(dict(vs=b, n=len(d), d_mean=d.mean(), d_median=d.median(),
                         win=int((d > 1e-9).sum()), loss=int((d < -1e-9).sum()), tie=int((d.abs() <= 1e-9).sum()),
                         p=p, fail_only_them=n01, fail_only_us=n10, p_mcnemar=pm,
                         dNFE_T2_median=dt.median(), p_NFE_T2=pt))
    Tb = pd.DataFrame(rows)
    if len(Tb):
        ok = Tb.p.notna()
        Tb.loc[ok, "p_holm"] = holm(Tb.loc[ok, "p"].values)
        okt = Tb.p_NFE_T2.notna()
        if okt.any():
            Tb.loc[okt, "p_NFE_T2_holm"] = holm(Tb.loc[okt, "p_NFE_T2"].values)
    return Tb


budgets = sorted({int(m.group(1)) for f in glob.glob("formal_B*_*.csv")
                  if (m := re.match(r"formal_B(\d+)_", os.path.basename(f)))})
if not budgets:
    sys.exit("找不到 formal_B<預算>_*.csv（請在輸出檔所在資料夾執行）")

allD = []
for B in budgets:
    D = load(B)
    if D is None:
        continue
    allD.append(D)
    say("=" * 120)
    say(f"預算 NFE = {B}   （fail = F<{FAIL_F}；hit = F≥{HIT_F}；T2 = 第一次 F≥397.7）")
    say("=" * 120)
    g = D.groupby("Config")
    S = g.agg(n=("BestF", "size"), mean=("BestF", "mean"), std=("BestF", "std"), median=("BestF", "median"),
              best=("BestF", "max"), worst=("BestF", "min"), fail=("fail", "sum"),
              hit=("BestF", lambda s: (s >= HIT_F).mean()),
              reach_T2=("NFE_T2", lambda s: (s > 0).mean() if s.notna().any() else np.nan),
              med_NFE_T2=("NFE_T2_c", "median"), time=("TimeSec", "mean"))
    ci = [cp_ci(int(r.fail), int(r.n)) for r in S.itertuples()]
    S["fail_CI95"] = [f"[{lo:.3f}, {hi:.3f}]" for lo, hi in ci]
    S = S.sort_values(["mean", "median"], ascending=False)
    S.insert(0, "name", [NAMES.get(c, c) for c in S.index])
    say(S.round(4).to_string())

    complete = [c for c in D.Config.unique() if D[D.Config == c].Seed.nunique() == D.Seed.nunique()]
    W = D.pivot(index="Seed", columns="Config", values="BestF")[complete].dropna()
    if len(complete) >= 3 and len(W) >= 5:
        fr = stats.friedmanchisquare(*[W[c] for c in complete])
        say(f"\nFriedman（{len(complete)} 個方法、{len(W)} seeds）: chi2={fr.statistic:.3f}, p={fr.pvalue:.3g}")
        say("平均排名（1 = 最好）: " + ", ".join(f"{c}={v:.2f}" for c, v in
                                          W.rank(axis=1, ascending=False).mean().sort_values().items()))

    for fam, others in [("A", [b for b in BASELINES if b in D.Config.values]),
                        ("B", sorted(c for c in D.Config.unique() if c.startswith("ABL_")))]:
        if PROP not in D.Config.values or not others:
            continue
        tag = "主要" if B == PRIMARY[fam] else "次要"
        say(f"\n--- 家族 {fam}（{'vs baselines' if fam == 'A' else 'vs 消融'}，{tag}預算）：PROPOSED − 對方；Holm 在家族內校正 ---")
        say("  p = 最終 F 配對 Wilcoxon；fail_only_them / us = 只有對方 / 只有我方失敗的 seed 數（exact McNemar）；"
            "dNFE_T2 < 0 → 我方較快到 397.7")
        say(compare(D, PROP, others).round(4).to_string(index=False))

    S.assign(Budget=B).to_csv(f"formal_B{B}_table.csv")

if allD:
    A = pd.concat(allD, ignore_index=True)
    long = A.groupby(["Config", "Budget"]).agg(n=("BestF", "size"), mean=("BestF", "mean"), std=("BestF", "std"),
                                               median=("BestF", "median"), worst=("BestF", "min"),
                                               fail=("fail", "sum")).reset_index()
    long.to_csv("formal_summary.csv", index=False)
    long["cell"] = long.apply(lambda r: f"{r['mean']:.3f} ± {r['std']:.3f} ({int(r.fail)})", axis=1)
    paper = long.pivot(index="Config", columns="Budget", values="cell")
    paper = paper.reindex([c for c in NAMES if c in paper.index] + [c for c in paper.index if c not in NAMES])
    paper.index = [NAMES.get(c, c) for c in paper.index]
    paper.to_csv("formal_paper_table.csv", encoding="utf-8-sig")
    say("\n=== 論文主表：mean ± std（失敗數）===")
    say(paper.to_string())

with open("formal_report.txt", "w", encoding="utf-8") as f:
    f.write("\n".join(out))
print("\nSaved: formal_report.txt, formal_summary.csv, formal_paper_table.csv, formal_B<預算>_table.csv")
