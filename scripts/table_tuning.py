"""scripts/table_tuning.py — 論文 4.2 節參數調整之確認階段、表 7／表 8

用法
    python scripts/table_tuning.py results/case3_desk_fan/tuning [--budget 10000]

程序（五個方法相同，見 apps/run_tuning.cpp）
  階段 1 篩選：網格搜尋，seeds 1001–1010，依平均值排序
  階段 2 確認：篩選前 5 名以 seeds 2001–2030 重新執行
    * Friedman 檢定（seed 為區組，5 組參數為處理）
    * Friedman p < 0.05 時，平均值最高者與其餘 4 組做 Wilcoxon 符號等級檢定（雙尾、依 seed 配對），
      以 Holm 法校正；否則 p 值欄記為「—」
    * 確認階段平均值最高者為選定參數（表 7／表 8）
輸出：<資料夾>/tuning_B<E>_tables.md、tuning_B<E>_selected.csv
"""
import argparse
from pathlib import Path

import pandas as pd

from stats_common import METHOD_LABEL, METHOD_ORDER, fmt_p, friedman_p, holm, wilcoxon_p

STAGES = {"GA_DDQN": ["s1a", "s1b"], "QL_PSO": ["s1a", "s1b"], "QL_GA": ["grid"], "DMACO": ["grid"], "MBO_QL": ["grid"]}
STAGE_LABEL = {"grid": "完整網格", "s1a": "1a 搜尋參數", "s1b": "1b 學習參數"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--budget", type=int, default=10000)
    a = ap.parse_args()
    folder, B = Path(a.folder), a.budget
    md, sel = [f"# 參數調整結果（案例 3、E_max = {B:,}）", ""], []

    # 篩選階段組數
    md += ["## 階段 1　網格篩選（seeds 1001–1010）", "", "| 方法 | 階段 | 組數 | 第 1 名平均值 |", "|---|---|---:|---:|"]
    for m in METHOD_ORDER:
        for st in STAGES[m]:
            f = folder / f"{m}_{st}_B{B}_ranked.csv"
            if f.exists():
                r = pd.read_csv(f)
                md.append(f"| {METHOD_LABEL[m]} | {STAGE_LABEL[st]} | {len(r):,} | {r.Mean.iloc[0]:.3f} |")
    md.append("")

    # 確認階段
    for m in METHOD_ORDER:
        f = folder / f"{m}_confirm_B{B}_runs.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f)
        params = [c for c in d.columns if c not in ("ScreenRank", "Key", "Seed", "BestF", "kStar", "ConvCall")]
        P = d.pivot(index="Seed", columns="Key", values="BestF")
        info = d.drop_duplicates("Key").set_index("Key")
        P = P[info.sort_values("ScreenRank").index]                       # 同分時依篩選名次
        mean = P.mean().round(10).sort_values(ascending=False, kind="stable")
        best = mean.index[0]
        p_fr = friedman_p(P)
        others = [k for k in mean.index if k != best]
        padj = dict(zip(others, holm([wilcoxon_p(P[k], P[best]) for k in others]))) if p_fr == p_fr and p_fr < 0.05 else {}
        md += [f"## 階段 2　確認：{METHOD_LABEL[m]}（seeds 2001–2030）", "",
               "| 篩選名次 | " + " | ".join(params) + " | Mean | Std | Best | p 值 |",
               "|---:|" + "---:|" * len(params) + "---:|---:|---:|---:|"]
        for k in mean.index:
            row = info.loc[k]
            md.append(f"| {int(row.ScreenRank)} | " + " | ".join(f"{row[c]:g}" for c in params) +
                      f" | {P[k].mean():.3f} | {P[k].std(ddof=1):.3f} | {P[k].max():.3f} | {'—' if k == best else fmt_p(padj.get(k, float('nan')))} |")
        md += [f"| Friedman p = {fmt_p(p_fr)} |" + " |" * (len(params) + 4), ""]
        s = {"Method": m, **{c: info.loc[best, c] for c in params}, "ScreenRank": int(info.loc[best, "ScreenRank"]),
             "ConfirmMean": P[best].mean(), "ConfirmStd": P[best].std(ddof=1), "Friedman_p": p_fr}
        sel.append(s)

    md += ["## 選定參數（表 7／表 8）", ""]
    for s in sel:
        ps = ", ".join(f"{k} = {v:g}" for k, v in s.items() if k not in ("Method", "ScreenRank", "ConfirmMean", "ConfirmStd", "Friedman_p"))
        md.append(f"- **{METHOD_LABEL[s['Method']]}**：{ps}（篩選第 {s['ScreenRank']} 名；確認平均 {s['ConfirmMean']:.3f}）")
    out = folder / f"tuning_B{B}_tables.md"
    out.write_text("\n".join(md) + "\n", encoding="utf-8")
    pd.DataFrame(sel).to_csv(folder / f"tuning_B{B}_selected.csv", index=False)
    print("\n".join(md))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
