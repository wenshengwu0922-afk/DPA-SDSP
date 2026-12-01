"""scripts/excel_figures.py — 以 Excel 原生圖表繪製論文圖 10–13（向量，貼入 Word 不會有顆粒感）

用法
    pip install openpyxl
    python scripts/excel_figures.py results

讀取
    results/case2_ceiling_fan/convergence_curve/formal_B2000_<方法>_convergence.csv     圖 10
    results/case3_desk_fan/convergence_curve/formal_B40000_<方法>_convergence.csv      圖 11
    results/case3_desk_fan/ablation_B10000_runs.csv                                    圖 12
    results/case3_desk_fan/problem_analysis_B20000_runs.csv                            圖 13
輸出
    results/figures_excel.xlsx   每張圖一個工作表（資料在左、圖在右）；缺資料的圖會略過

格式依論文圖表規範：黃金比例、Times New Roman、刻度朝內且只在左下、無格線、圖例在圖內上方加框。
貼入 Word：在 Excel 點選圖表 → 複製 → Word「常用 → 貼上 → 選擇性貼上 → 圖片（增強型中繼檔）」，
或直接貼上保留 Excel 圖表（可在 Word 內修改）。不要另存成 PNG／JPG。
圖 13 為以儲存格著色之表格：選取 B3:H9（含軸標籤）→ 複製 → Word 選擇性貼上「圖片（增強型中繼檔）」。
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.chart import Reference, ScatterChart, Series
from openpyxl.chart.label import DataLabelList
from openpyxl.chart.layout import Layout, ManualLayout
from openpyxl.chart.legend import LegendEntry
from openpyxl.chart.marker import Marker
from openpyxl.chart.shapes import GraphicalProperties
from openpyxl.chart.text import RichText, Text
from openpyxl.chart.title import Title
from openpyxl.drawing.line import LineProperties
from openpyxl.drawing.text import CharacterProperties, Font as DFont, Paragraph, ParagraphProperties, RegularTextRun
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side

from stats_common import METHOD_LABEL, METHOD_ORDER

FONT = "Times New Roman"
W_CM = 15.0                                   # 圖寬（cm）；高 = 寬 / 1.618
PT = 12700                                    # 1 pt = 12700 EMU
STYLE = {  # 方法配色與線型（論文圖表規範）；線寬為細線版（pt）
    "GA_DDQN": ("1F5AA6", "solid", 1.25), "QL_PSO": ("D55E00", "dash", 0.9), "QL_GA": ("009E73", "dashDot", 0.9),
    "DMACO": ("E69F00", "sysDot", 1.1), "MBO_QL": ("CC79A7", "lgDashDotDot", 0.9)}
LABEL_STYLE = {METHOD_LABEL[k]: v for k, v in STYLE.items()}
AXIS_W = 0.75                                 # 軸線、外框線寬（pt）

VARIANTS = [("GA_DDQN", "GA+DDQN"), ("NO_STATE", "No state"), ("RANDOM_50", "Random 50%"), ("ONLY_A2", "A2 only"),
            ("ONLY_A1", "A1 only"), ("GA_ONLY", "GA only"), ("DROP_S3", "Drop s3"), ("DROP_S1", "Drop s1"),
            ("DROP_S2", "Drop s2")]
BKS_F = 373.78992
BAND = (368.0, 371.0)                         # 圖 12 灰色空白區間（所有執行皆未落入；上緣 371 = 失敗門檻）


# ---------------------------------------------------------------- 圖表格式工具
def _cp(size, bold=False, italic=False, color="000000"):
    from openpyxl.drawing.colors import ColorChoice
    return CharacterProperties(latin=DFont(typeface=FONT), cs=DFont(typeface=FONT), sz=int(size * 100), b=bold, i=italic,
                               solidFill=ColorChoice(srgbClr=color))


def _rich(size):
    cp = _cp(size)
    return RichText(p=[Paragraph(pPr=ParagraphProperties(defRPr=cp), endParaRPr=cp)])


def _title(text, size=12):
    cp = _cp(size)
    para = Paragraph(pPr=ParagraphProperties(defRPr=cp), r=[RegularTextRun(rPr=cp, t=text)])
    return Title(tx=Text(rich=RichText(p=[para])), overlay=False)


def _line(color="000000", width=AXIS_W, dash=None, smooth_join=False):
    ln = LineProperties(solidFill=color, w=int(width * PT))
    if dash:
        ln.prstDash = dash
    if smooth_join:                                                       # 圓角接點、平頭端點：避免轉折處尖角與鋸齒
        ln.round = True
        ln.cap = "flat"
    return ln


def _axis(ax, title, lo=None, hi=None, fmt=None, major=None):
    ax.delete = False
    ax.title = _title(title, 12)
    ax.majorGridlines = None
    ax.minorGridlines = None
    ax.majorTickMark = "in"
    ax.minorTickMark = "none"
    ax.tickLblPos = "low"
    ax.txPr = _rich(11)
    ax.spPr = GraphicalProperties(ln=_line())
    if lo is not None:
        ax.scaling.min = lo
    if hi is not None:
        ax.scaling.max = hi
    if fmt:
        ax.number_format = fmt
        ax.numFmt.sourceLinked = False
    if major:
        ax.majorUnit = major


def _frame(ch):
    ch.style = None
    ch.width, ch.height = W_CM, W_CM / 1.618
    ch.plot_area.spPr = GraphicalProperties(ln=_line("000000", AXIS_W))  # 四邊黑框
    ch.plot_area.spPr.noFill = False
    ch.graphical_properties = GraphicalProperties(ln=LineProperties(noFill=True))   # 圖表外框不顯示
    ch.legend.position = "t"
    ch.legend.overlay = True                                              # 圖例在圖內上方
    ch.legend.txPr = _rich(10)
    ch.legend.spPr = GraphicalProperties(ln=_line("000000", AXIS_W))
    ch.legend.spPr.solidFill = "FFFFFF"


def _print_area(ws, area):
    ws.print_area = area                                                  # 列印／匯出 PDF 時只輸出圖
    ws.page_setup.orientation = "landscape"
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = ws.page_setup.fitToHeight = 1


def _nice(lo, hi, n=6):
    span = hi - lo
    step = 10 ** np.floor(np.log10(span / n))
    for m in (1, 2, 2.5, 5, 10):
        if span / (m * step) <= n:
            step *= m
            break
    return np.floor(lo / step) * step, np.ceil(hi / step) * step, step


# ---------------------------------------------------------------- 圖 10、圖 11：平均收斂曲線
def convergence(wb, folder: Path, budget: int, sheet: str, caption: str):
    cols, lo = {}, np.inf
    for m in METHOD_ORDER:
        f = folder / "convergence_curve" / f"formal_B{budget}_{m}_convergence.csv"
        if not f.exists():
            continue
        c = pd.read_csv(f).pivot(index="NFE", columns="Seed", values="BestF").mean(axis=1)
        cols[m] = c
        lo = min(lo, float(c.iloc[min(len(c) - 1, budget // 20)]))
    if not cols:
        print(f"skip {sheet}: no convergence files in {folder}")
        return
    nfe = next(iter(cols.values())).index.to_numpy()
    keep = np.unique(np.concatenate([nfe[::max(1, budget // 10000)], nfe[-1:]]))   # 最多約 10,000 點
    ws = wb.create_sheet(sheet)
    ws.append([caption])
    ws.append(["NFE"] + [METHOD_LABEL[m] for m in cols])
    for x in keep:
        ws.append([int(x)] + [round(float(cols[m].loc[x]), 6) for m in cols])
    ws.column_dimensions["A"].width = 10
    _conv_chart(ws)


def _conv_chart(ws):
    """依工作表資料（第 2 列為表頭、A 欄為 NFE）建立收斂曲線圖。"""
    labels = [c.value for c in ws[2][1:] if c.value]
    data = [[c.value for c in r] for r in ws.iter_rows(min_row=3, values_only=False)]
    data = [[c for c in r] for r in data if r[0] is not None]
    n = len(data)
    nfe = np.array([r[0] for r in data], dtype=float)
    budget = int(nfe[-1])
    Y = np.array([[r[1 + j] for j in range(len(labels))] for r in data], dtype=float)
    i20 = int(np.searchsorted(nfe, budget / 20))
    lo, hi = float(Y[min(i20, n - 1)].min()), float(Y.max())
    ymin, ymax, ystep = _nice(lo, hi + 0.25 * (hi - lo))                 # 上方留約 20% 給圖例
    ch = ScatterChart()
    ch.scatterStyle = "lineMarker"
    xref = Reference(ws, min_col=1, min_row=3, max_row=2 + n)
    for j, lab in enumerate(labels):
        s = Series(Reference(ws, min_col=2 + j, min_row=2, max_row=2 + n), xref, title_from_data=True)
        col, dash, lw = LABEL_STYLE[lab]
        s.marker = Marker(symbol="none")
        s.smooth = False
        s.graphicalProperties = GraphicalProperties(ln=_line(col, lw, None if dash == "solid" else dash, smooth_join=True))
        ch.series.append(s)
    _frame(ch)
    _axis(ch.x_axis, "Number of function evaluations (NFE)", 0, budget, "#,##0", budget / 4)
    _axis(ch.y_axis, "Mean best objective value", ymin, ymax, "0" if ystep >= 1 else "0.0", ystep)
    ws._charts = []
    ws.add_chart(ch, "H3")
    _print_area(ws, "H2:R22")
    print(f"{ws.title}: {len(labels)} methods, {n} points, y = [{ymin:g}, {ymax:g}]")


# ---------------------------------------------------------------- 圖 12：消融分布
def ablation(wb, runs: Path):
    if not runs.exists():
        print(f"skip Fig12: {runs} not found")
        return
    d = pd.read_csv(runs)
    P = d.pivot(index="Seed", columns="Variant", values="BestF")
    order = [(k, lab) for k, lab in VARIANTS if k in P.columns]
    rng = np.random.default_rng(0)
    run_xy, bks_xy = [], []
    for y, (k, _) in enumerate(order[::-1]):
        f = P[k].to_numpy()
        yy = y + rng.uniform(-0.18, 0.18, len(f))
        for fx, fy in zip(f, yy):
            (bks_xy if fx >= BKS_F else run_xy).append((float(fx), float(fy)))
    xlo = np.floor(P.min().min()) - 1.0
    xmin, xmax, xstep = _nice(xlo, 375.0)
    ny = len(order)
    ws = wb.create_sheet("Fig12_ablation")
    ws.append(["圖 12　消融分析各變體之最終目標值分布（案例 3）"])
    hdr = ["Run_F", "Run_y", "BKS_F", "BKS_y", "Band_F", "Band_y", "Label_F", "Label_y", "Variant"]
    ws.append(hdr)
    band = _band_rows(ny)
    labels = [(xmin, float(y), lab) for y, (_, lab) in enumerate(order[::-1])]
    rows = max(len(run_xy), len(bks_xy), len(band), len(labels))
    for i in range(rows):
        r = []
        for arr in (run_xy, bks_xy, band):
            r += list(arr[i]) if i < len(arr) and arr[i] is not None else [None, None]
        r += list(labels[i]) if i < len(labels) else [None, None, None]
        ws.append(r)

    _abl_chart(ws)


def _band_rows(ny):
    """灰色區塊：密集水平線段（各段以空列分隔，不相連，邊界即 BAND）。"""
    rows = []
    for yv in np.arange(-0.6, ny + 1.2 + 1e-9, 0.02):
        rows += [(BAND[0], float(yv)), (BAND[1], float(yv)), None]
    return rows


def _abl_chart(ws):
    """依工作表資料（A–I 欄：Run、BKS、Band、Label）建立消融分布圖。"""
    from openpyxl.chart.series import SeriesLabel

    def count(col):
        return sum(1 for r in ws.iter_rows(min_row=3, min_col=col, max_col=col, values_only=True) if r[0] is not None)

    n_run, n_bks, n_lab = count(1), count(3), count(7)
    ny = n_lab
    band = _band_rows(ny)                                                 # 重寫灰色區塊資料（E、F 欄）
    for r in range(3, ws.max_row + 1):
        ws.cell(row=r, column=5).value = ws.cell(row=r, column=6).value = None
    for i, b in enumerate(band):
        if b is not None:
            ws.cell(row=3 + i, column=5, value=b[0])
            ws.cell(row=3 + i, column=6, value=b[1])
    n_band = len(band)
    xmin = float(ws.cell(row=3, column=7).value)
    xmin, xmax, xstep = _nice(xmin, 375.0)
    inside = [r[0] for r in ws.iter_rows(min_row=3, min_col=1, max_col=1, values_only=True)
              if r[0] is not None and BAND[0] < r[0] < BAND[1]]
    if inside:
        print(f"  WARNING: {len(inside)} run(s) inside the gray band {BAND}: {sorted(round(x, 3) for x in inside)}")

    def ser(cx, cy, n, title, r0=3):
        s = Series(Reference(ws, min_col=cy, min_row=r0, max_row=r0 + n - 1), Reference(ws, min_col=cx, min_row=r0, max_row=r0 + n - 1))
        s.tx = SeriesLabel(v=title)
        return s

    ch = ScatterChart()
    ch.scatterStyle = "lineMarker"
    s_band = ser(5, 6, n_band, f"No runs ({BAND[0]:g}–{BAND[1]:g})")
    s_band.marker = Marker(symbol="none")
    s_band.smooth = False                                                 # 不平滑，避免曲線外溢出 367–371
    s_band.graphicalProperties = GraphicalProperties(ln=_line("D9D9D9", 1.0, smooth_join=True))   # 線段重疊即成實心區塊
    s_run = ser(1, 2, n_run, "Run")
    s_run.marker = Marker(symbol="circle", size=3)
    s_run.marker.graphicalProperties = GraphicalProperties(solidFill="1F5AA6", ln=LineProperties(noFill=True))
    s_run.graphicalProperties = GraphicalProperties(ln=LineProperties(noFill=True))
    s_run.smooth = False
    s_bks = ser(3, 4, n_bks, "Reached BKS")
    s_bks.marker = Marker(symbol="star", size=5)
    s_bks.marker.graphicalProperties = GraphicalProperties(solidFill="D55E00", ln=_line("D55E00", 0.5))
    s_bks.graphicalProperties = GraphicalProperties(ln=LineProperties(noFill=True))
    s_bks.smooth = False
    ch.series += [s_band, s_run, s_bks]
    for i in range(n_lab):                                                # y 軸變體名稱：以資料標籤顯示
        s = ser(7, 8, 1, str(ws.cell(row=3 + i, column=9).value), r0=3 + i)
        s.marker = Marker(symbol="none")
        s.graphicalProperties = GraphicalProperties(ln=LineProperties(noFill=True))
        s.dLbls = DataLabelList(showSerName=True, showVal=False, showLegendKey=False, showCatName=False, dLblPos="l")
        s.dLbls.txPr = _rich(10)
        ch.series.append(s)
        ch.legend.legendEntry.append(LegendEntry(idx=3 + i, delete=True))
    _frame(ch)
    _axis(ch.x_axis, "Final objective value F", xmin, xmax, "0", xstep)
    _axis(ch.y_axis, "", -0.6, ny + 1.2)
    ch.y_axis.title = None
    ch.y_axis.number_format = ";;;"                                       # 隱藏數字刻度，以資料標籤顯示變體名稱
    ch.y_axis.numFmt.sourceLinked = False
    ch.y_axis.majorTickMark = "none"
    ch.x_axis.crosses = "min"                                             # x 軸置於底部
    ch.plot_area.layout = Layout(manualLayout=ManualLayout(layoutTarget="inner", xMode="edge", yMode="edge",
                                                           x=0.17, y=0.04, w=0.80, h=0.80))
    ws._charts = []
    ws.add_chart(ch, "K3")
    _print_area(ws, "K2:U22")
    print(f"{ws.title}: {ny} variants, {n_run + n_bks} runs ({n_bks} reached BKS)")


# ---------------------------------------------------------------- 圖 13：熱力圖（儲存格著色）
def _coolwarm(t):
    stops = [(0.0, (59, 76, 192)), (0.5, (221, 221, 221)), (1.0, (180, 4, 38))]
    for (a, ca), (b, cb) in zip(stops, stops[1:]):
        if t <= b:
            u = (t - a) / (b - a)
            return "".join(f"{int(round(x + (y - x) * u)):02X}" for x, y in zip(ca, cb))
    return "B40426"


def heatmap(wb, runs: Path):
    if not runs.exists():
        print(f"skip Fig13: {runs} not found")
        return
    df = pd.read_csv(runs)
    g = df[df.Group == "GRID"]
    G = g.loc[g.groupby("Scenario")["PlanF"].idxmax()].copy()           # 每情境取 10 次中最佳（同表 15）
    G["r3"] = G["r3"].round(2)
    G["w"] = G["w"].round(5)
    K = G.pivot(index="r3", columns="w", values="kStar").sort_index(ascending=False)
    F = G.pivot(index="r3", columns="w", values="TrueF").sort_index(ascending=False)
    base = df[df.Scenario == "ACC_FULL"].iloc[0]
    r3b, wb_ = round(float(base.r3), 2), round(float(base.w), 5)
    fmin, fmax = float(F.min().min()), float(F.max().max())
    ws = wb.create_sheet("Fig13_heatmap")
    ws["A1"] = "圖 13　殘體回收比例與單位拆卸成本之最佳終止點 k⋆ 與目標值 F（案例 3；粗框為基準設定）"
    thin = Side(style="thin", color="FFFFFF")
    thick = Side(style="medium", color="000000")
    f_cell = Font(name=FONT, size=9.5, color="000000")
    f_axis = Font(name=FONT, size=11, color="000000")
    ws.column_dimensions["B"].width = 8
    for j in range(F.shape[1]):
        ws.column_dimensions[chr(ord("C") + j)].width = 11
    ws.cell(row=3, column=2, value="r3 \\ w").font = f_axis
    for j, w in enumerate(F.columns):
        c = ws.cell(row=3, column=3 + j, value=f"{w:g}")
        c.font, c.alignment = f_axis, Alignment(horizontal="center")
    for i, r3 in enumerate(F.index):
        ws.row_dimensions[4 + i].height = 30
        c = ws.cell(row=4 + i, column=2, value=f"{r3:.2f}")
        c.font, c.alignment = f_axis, Alignment(horizontal="center", vertical="center")
        for j, w in enumerate(F.columns):
            f, k = float(F.iat[i, j]), int(K.iat[i, j])
            c = ws.cell(row=4 + i, column=3 + j, value=f"k* = {k}\n{f:.1f}")
            c.font = f_cell
            c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
            c.fill = PatternFill("solid", fgColor=_coolwarm((f - fmin) / (fmax - fmin)))
            isb = np.isclose(r3, r3b) and np.isclose(w, wb_)
            c.border = Border(left=thick if isb else thin, right=thick if isb else thin,
                              top=thick if isb else thin, bottom=thick if isb else thin)
    r = 5 + F.shape[0]
    ws.cell(row=r, column=3, value="Unit disassembly cost w（欄）；Residue recovery ratio r3（列）").font = f_axis
    # 色條
    ws.cell(row=3, column=4 + F.shape[1], value="F").font = f_axis
    for i in range(F.shape[0]):
        t = 1 - i / (F.shape[0] - 1)
        c = ws.cell(row=4 + i, column=4 + F.shape[1], value=f"{fmin + t * (fmax - fmin):.1f}")
        c.font, c.fill = f_cell, PatternFill("solid", fgColor=_coolwarm(t))
        c.alignment = Alignment(horizontal="center", vertical="center")
    _print_area(ws, f"A1:{chr(ord('D') + F.shape[1])}{r}")
    print(f"Fig13_heatmap: {F.shape[0]} x {F.shape[1]}, base r3 = {r3b}, w = {wb_:g}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="results")
    ap.add_argument("--restyle", metavar="XLSX", help="以既有 figures_excel.xlsx 之資料重建圖表（不需 results），輸出 *_restyled.xlsx")
    a = ap.parse_args()
    if a.restyle:
        from openpyxl import load_workbook
        src = Path(a.restyle)
        wb = load_workbook(src)
        for ws in wb.worksheets:
            if ws.title.startswith(("Fig10", "Fig11")):
                _conv_chart(ws)
            elif ws.title.startswith("Fig12"):
                _abl_chart(ws)
        out = src.with_name(src.stem + "_restyled.xlsx")
        wb.save(out)
        print(f"saved {out}")
        return
    R = Path(a.results)
    wb = Workbook()
    wb.remove(wb.active)
    convergence(wb, R / "case2_ceiling_fan", 2000, "Fig10_case2", "圖 10　案例 2 平均收斂曲線（E_max = 2,000）")
    convergence(wb, R / "case3_desk_fan", 40000, "Fig11_case3", "圖 11　案例 3 平均收斂曲線（E_max = 40,000）")
    ablation(wb, R / "case3_desk_fan" / "ablation_B10000_runs.csv")
    heatmap(wb, R / "case3_desk_fan" / "problem_analysis_B20000_runs.csv")
    if not wb.sheetnames:
        print("no data found")
        return
    out = R / "figures_excel.xlsx"
    wb.save(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
