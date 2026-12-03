"""scripts/excel_figures.py — Figs. 10–13 drawn as native Excel charts (vector graphics, no pixelation when pasted into Word)

Usage
    pip install openpyxl
    python scripts/excel_figures.py results

Input
    results/case2_ceiling_fan/convergence_curve/formal_B2000_<method>_convergence.csv     Fig. 10
    results/case3_desk_fan/convergence_curve/formal_B40000_<method>_convergence.csv      Fig. 11
    results/case3_desk_fan/ablation_B10000_runs.csv                                    Fig. 12
    results/case3_desk_fan/problem_analysis_B20000_runs.csv                            Fig. 13
Output
    results/figures_excel.xlsx   one worksheet per figure (data on the left, chart on the right); figures with missing data are skipped

Style: golden ratio, Times New Roman, inward ticks on the left and bottom only, no grid lines, framed legend at the top inside the axes.
Pasting into Word: select the chart in Excel -> Copy -> Word "Home -> Paste -> Paste Special -> Picture (Enhanced Metafile)",
or paste directly to keep the Excel chart (editable in Word). Do not save as PNG/JPG.
Fig. 13 is a chart built from the colored cell table B3:I9; it can be pasted into Word in the same way.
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
W_CM = 15.0                                   # chart width (cm); height = width / 1.618
PT = 12700                                    # 1 pt = 12700 EMU
STYLE = {  # color of each method; convergence curves always use thin solid lines (dashes look pixelated on dense step curves)
    "GA_DDQN": ("1F5AA6", "solid", 1.0), "QL_PSO": ("D55E00", "solid", 0.75), "QL_GA": ("009E73", "solid", 0.75),
    "DMACO": ("E69F00", "solid", 0.75), "MBO_QL": ("CC79A7", "solid", 0.75)}
LABEL_STYLE = {METHOD_LABEL[k]: v for k, v in STYLE.items()}
AXIS_W = 0.75                                 # axis and frame line width (pt)

VARIANTS = [("GA_DDQN", "GA+DDQN"), ("NO_STATE", "No state"), ("RANDOM_50", "Random 50%"), ("ONLY_A2", "A2 only"),
            ("ONLY_A1", "A1 only"), ("GA_ONLY", "GA only"), ("DROP_S3", "Drop s3"), ("DROP_S1", "Drop s1"),
            ("DROP_S2", "Drop s2")]
BKS_F = 373.78992
FAIL_F = 371.0
BAND = (368.0, 371.0)                         # gray empty interval in Fig. 12 (no run falls in it; upper edge 371 = failure threshold)


# ---------------------------------------------------------------- chart formatting helpers

def _text_pt(text, size):
    """Measure the text width (pt) with Liberation Serif (metric-compatible with Times New Roman)."""
    from PIL import ImageFont
    try:
        f = ImageFont.truetype("LiberationSerif-Regular.ttf", 100)
    except OSError:
        f = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf", 100)
    return f.getlength(str(text)) * size / 100.0


def _patch_nowrap(path):
    """openpyxl treats wrap="none" as unset and does not write it; add it after saving so Word/Excel do not wrap data labels."""
    import re, shutil, tempfile, zipfile
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".xlsx").name
    with zipfile.ZipFile(path) as zi, zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zo:
        for it in zi.infolist():
            data = zi.read(it.filename)
            if it.filename.startswith("xl/charts/chart"):
                txt = data.decode("utf-8")
                txt = re.sub(r'<a:bodyPr((?:(?!wrap=)[^>])*?)vert="horz"', r'<a:bodyPr\1vert="horz" wrap="none"', txt)
                data = txt.encode("utf-8")
            zo.writestr(it, data)
    shutil.move(tmp, path)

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


def _title_parts(parts, size=12):
    """parts: [(text, style)], style may contain 'i' (italic) and 'sub' (subscript)."""
    runs = []
    for t, st in parts:
        cp = _cp(size, italic="i" in st)
        if "sub" in st:
            cp.baseline = -25000
        runs.append(RegularTextRun(rPr=cp, t=t))
    para = Paragraph(pPr=ParagraphProperties(defRPr=_cp(size)), r=runs)
    return Title(tx=Text(rich=RichText(p=[para])), overlay=False)


def _line(color="000000", width=AXIS_W, dash=None, smooth_join=False):
    ln = LineProperties(solidFill=color, w=int(width * PT))
    if dash:
        ln.prstDash = dash
    if smooth_join:                                                       # round joins and flat caps: avoid sharp corners and jagged edges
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
    ch.plot_area.spPr = GraphicalProperties(ln=_line("000000", AXIS_W))  # black frame on all four sides
    ch.plot_area.spPr.noFill = False
    ch.graphical_properties = GraphicalProperties(ln=LineProperties(noFill=True))   # no outer chart border
    ch.legend.position = "t"
    ch.legend.overlay = True                                              # legend at the top inside the axes
    ch.legend.txPr = _rich(10)
    ch.legend.spPr = GraphicalProperties(ln=_line("000000", AXIS_W))
    ch.legend.spPr.solidFill = "FFFFFF"


def _print_area(ws, area):
    ws.print_area = area                                                  # print / PDF export shows only the chart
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


# ---------------------------------------------------------------- Figs. 10 and 11: mean convergence curves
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
    keep = np.unique(np.concatenate([nfe[::max(1, budget // 10000)], nfe[-1:]]))   # at most about 10,000 points
    ws = wb.create_sheet(sheet)
    ws.append([caption])
    ws.append(["NFE"] + [METHOD_LABEL[m] for m in cols])
    for x in keep:
        ws.append([int(x)] + [round(float(cols[m].loc[x]), 6) for m in cols])
    ws.column_dimensions["A"].width = 10
    _conv_chart(ws)


def _conv_chart(ws):
    """Build the convergence chart from the worksheet data (row 2 = header, column A = NFE)."""
    labels = [c.value for c in ws[2][1:] if c.value]
    data = [[c.value for c in r] for r in ws.iter_rows(min_row=3, values_only=False)]
    data = [[c for c in r] for r in data if r[0] is not None]
    n = len(data)
    nfe = np.array([r[0] for r in data], dtype=float)
    budget = int(nfe[-1])
    Y = np.array([[r[1 + j] for j in range(len(labels))] for r in data], dtype=float)
    i20 = int(np.searchsorted(nfe, budget / 20))
    lo, hi = float(Y[min(i20, n - 1)].min()), float(Y.max())
    ymin, ymax, ystep = _nice(lo, hi + 0.25 * (hi - lo))                 # leave about 20% at the top for the legend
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
    ch.plot_area.layout = Layout(manualLayout=ManualLayout(layoutTarget="inner", xMode="edge", yMode="edge",
                                                           x=0.12, y=0.05, w=0.84, h=0.74))
    ch.legend.layout = Layout(manualLayout=ManualLayout(xMode="edge", yMode="edge",            # legend fixed at the top inside the frame
                                                        x=0.16, y=0.07, w=0.76, h=0.075))
    _axis(ch.x_axis, "Number of function evaluations (NFE)", 0, budget, "#,##0", budget / 4)
    _axis(ch.y_axis, "Mean best objective value", ymin, ymax, "0" if ystep >= 1 else "0.0", ystep)
    ws._charts = []
    ws.add_chart(ch, "H3")
    _print_area(ws, "H2:R22")
    print(f"{ws.title}: {len(labels)} methods, {n} points, y = [{ymin:g}, {ymax:g}]")


# ---------------------------------------------------------------- Fig. 12: ablation distribution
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
    ws.append(["Fig. 12  Distribution of the final objective values of the ablation variants (Case 3)"])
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


def _band_rows(ny, lo=-0.6, hi=None):
    """Gray band: dense horizontal segments (separated by blank rows so they are not joined; the band edges are BAND)."""
    rows = []
    hi = ny + 1.2 if hi is None else hi
    for yv in np.arange(lo, hi + 1e-9, 0.02):
        rows += [(BAND[0], float(yv)), (BAND[1], float(yv)), None]
    return rows


def _abl_chart(ws):
    """Fig. 12 (modeled on the matplotlib version): failures (F < 371) orange ×, 371 <= F < BKS blue open circles, BKS reached green stars;
    gray empty interval, dashed line at F = 371, solid BKS line, separator between the component and state groups, group names on the right. Points are reclassified from columns A–D."""
    from openpyxl.chart.series import SeriesLabel
    from openpyxl.chart.label import DataLabel
    from openpyxl.chart.text import RichTextProperties
    # state variants are labeled by the retained state features: drop s1 -> s₂, s₃; drop s2 -> s₁, s₃; drop s3 -> s₁, s₂
    S1, S2, S3 = "s₂, s₃", "s₁, s₃", "s₁, s₂"
    RENAME = {"Drop s3": S3, "Drop s1": S1, "Drop s2": S2, "w/o s3": S3, "w/o s1": S1, "w/o s2": S2,
              "w/o s₃": S3, "w/o s₁": S1, "w/o s₂": S2, "No stagnation": S3, "No extra removal": S1, "No stop-point gap": S2,
              "Random 50%": "Random selection", "GA only": "GA backbone"}
    def col(c):
        return [r for r in ws.iter_rows(min_row=3, min_col=c, max_col=c + 1, values_only=True) if r[0] is not None]
    hdr = {ws.cell(row=2, column=c).value: c for c in range(1, 60) if ws.cell(row=2, column=c).value}
    if "Fail_F" in hdr:                                                  # layout already rebuilt
        pts = col(hdr["Fail_F"]) + col(hdr["Mid_F"]) + col(hdr["BKS_F"])
        lc0 = hdr["Label_F"]
    else:                                                                # original layout (Run, BKS, Band, Label)
        pts = col(1) + col(3)
        lc0 = 7
    labels = [(r[0], r[1], r[2]) for r in ws.iter_rows(min_row=3, min_col=lc0, max_col=lc0 + 2, values_only=True) if r[0] is not None]
    labels = [(x, y, RENAME.get(str(n), str(n))) for x, y, n in labels]
    ny = len(labels)
    # row order from top to bottom; points move together with their row (rounded y)
    TOP = ["GA+DDQN", "No state", "Random selection", "A2 only", "A1 only", "GA backbone", S3, S2, S1]
    names = [n for _, _, n in labels]
    if sorted(names) == sorted(TOP):
        newrow = {int(round(y)): ny - 1 - TOP.index(n) for _, y, n in labels}
        pts = [(x, y + newrow[int(round(y))] - int(round(y))) for x, y in pts]
        labels = sorted([(x, ny - 1 - TOP.index(n), n) for x, _, n in labels], key=lambda t: t[1])
    fail = [p for p in pts if p[0] < FAIL_F]
    mid = [p for p in pts if FAIL_F <= p[0] < BKS_F]
    bks = [p for p in pts if p[0] >= BKS_F]
    # all elements (frame, ticks, tick labels, variant names, group names, legend) are drawn inside the plot area so Excel cannot move labels
    # layout computed in points: measured text widths times a safety factor, so font differences or slight scaling in Excel/Word do not push text into the frame
    X0, X1 = 344.0, 376.0               # frame range (smallest data value about 346)
    y0, y1 = -0.5, ny - 0.5
    W_PT, H_PT = W_CM / 2.54 * 72, W_CM / 1.45 / 2.54 * 72
    SAFE = 1.25
    name_w = max(_text_pt(str(n), 11) for _, _, n in labels)
    GAP_PT = 5.0                                       # gap between variant names and the frame
    LEFT_PT = GAP_PT + SAFE * name_w + 6.0
    RIGHT_PT = 5.0 + SAFE * 13.0 + 6.0                 # vertical group names
    TOP_PT = 17.0                                      # room above the frame for "F = 371"
    T_TICK, T_TITLE, T_LG1, T_LG2, BOT_PT = 3.0, 33.0, 57.0, 73.0, 86.0   # points below the lower frame edge (text centers)
    R = (X1 - X0) / (1 - (LEFT_PT + RIGHT_PT) / W_PT)
    ppu = W_PT / R
    XL, XR = X0 - LEFT_PT / ppu, X1 + RIGHT_PT / ppu
    S = (y1 - y0) / (1 - (TOP_PT + BOT_PT) / H_PT)
    upu = H_PT / S
    YB, YT = y0 - BOT_PT / upu, y1 + TOP_PT / upu
    yd = lambda pt: y0 - pt / upu                      # pt points below the lower frame edge
    XN = X0 - GAP_PT / ppu                             # anchor of the variant names
    XG = X1 + 5.0 / ppu                                # anchor of the group names
    n_state = sum(1 for _, _, n in labels if str(n) in (S1, S2, S3))
    ysep = n_state - 0.5
    inside = [x for x, _ in pts if BAND[0] < x < BAND[1]]
    if inside:
        print(f"  WARNING: {len(inside)} run(s) inside the gray band {BAND}: {sorted(round(x, 3) for x in inside)}")
    for r in range(2, ws.max_row + 1):
        for c in range(1, 60):
            ws.cell(row=r, column=c).value = None
    ticks = []
    TICKS = list(range(int(-(-X0 // 5) * 5), int(X1) + 1, 5))
    for t in TICKS:
        ticks += [(t, y0), (t, y0 + 4.0 / upu), None]
    band_lbl = f"No runs ({BAND[0]:.1f}–{BAND[1]:.1f})"
    LY1, LY2 = yd(T_LG1), yd(T_LG2)     # two legend rows
    LXA, LXB = X0 + 0.06 * (X1 - X0), X0 + 0.54 * (X1 - X0)   # two legend columns
    groups = [("Band", _band_rows(ny, y0 + 0.02, y1 - 0.02)), ("Frame", [(X0, y0), (X1, y0), (X1, y1), (X0, y1), (X0, y0)]),
              ("Ticks", ticks), ("F371", [(FAIL_F, y0), (FAIL_F, y1)]), ("F371lbl", [(FAIL_F, y1)]),
              ("BKSline", [(BKS_F, y0), (BKS_F, y1 - 18.0 / upu), (BKS_F, y1)]), ("Sep", [(X0, ysep), (X1, ysep)]),
              ("Fail", fail), ("Mid", mid), ("BKS", bks),
              ("TickLbl", [(t, yd(T_TICK)) for t in TICKS]),
              ("Title", [((X0 + X1) / 2, yd(T_TITLE))]),
              ("LgFail", [(LXA, LY1)]), ("LgMid", [(LXA, LY2)]), ("LgBKS", [(LXB, LY1)]),
              ("LgBand", [(LXB - 0.55, LY2), (LXB + 0.55, LY2)]),
              ("Names", [(XN, y) for _, y, _ in labels]),
              ("Groups", [(XG, (ysep + y1) / 2), (XG, (y0 + ysep) / 2)])]
    refs = {}
    for g, (name, arr) in enumerate(groups):
        cx = 1 + 2 * g
        ws.cell(row=2, column=cx, value=name + "_F"); ws.cell(row=2, column=cx + 1, value=name + "_y")
        for i, p_ in enumerate(arr):
            if p_ is None:
                continue
            ws.cell(row=3 + i, column=cx, value=float(p_[0])); ws.cell(row=3 + i, column=cx + 1, value=float(p_[1]))
        refs[name] = (cx, len(arr))
    lc = 1 + 2 * len(groups)
    ws.cell(row=2, column=lc, value="Label_F"); ws.cell(row=2, column=lc + 1, value="Label_y"); ws.cell(row=2, column=lc + 2, value="Variant")
    for i, (x, y, n) in enumerate(labels):
        ws.cell(row=3 + i, column=lc, value=XN); ws.cell(row=3 + i, column=lc + 1, value=y); ws.cell(row=3 + i, column=lc + 2, value=n)

    def ser(name, title, i0=0, n=None):
        cx, cnt = refs[name]
        n = n or (cnt - i0)
        r0 = 3 + i0
        s_ = Series(Reference(ws, min_col=cx + 1, min_row=r0, max_row=r0 + n - 1), Reference(ws, min_col=cx, min_row=r0, max_row=r0 + n - 1))
        s_.tx = SeriesLabel(v=title); s_.smooth = False
        return s_
    def no_line(s_):
        s_.graphicalProperties = GraphicalProperties(ln=LineProperties(noFill=True))
    def lbl(idx, size=10, pos="r", color="000000", rot=None, italic=False):
        cp = _cp(size, italic=italic, color=color)
        rt = RichText(bodyPr=RichTextProperties(rot=rot, vert="horz", wrap="none"),     # wrap=none: Word does not wrap the text
                      p=[Paragraph(pPr=ParagraphProperties(defRPr=cp), endParaRPr=cp)])
        d = DataLabel(idx=idx, showSerName=True, showVal=False, showLegendKey=False, showCatName=False, dLblPos=pos)
        d.txPr = rt
        d.spPr = GraphicalProperties(noFill=True, ln=LineProperties(noFill=True))   # explicitly no border and no fill (otherwise Word may draw a box)
        return d
    def labelled(s_, dls):
        s_.dLbls = DataLabelList(dLbl=dls, showSerName=False, showVal=False, showLegendKey=False, showCatName=False)
    def marker(kind):
        if kind == "fail":
            m = Marker(symbol="x", size=5); m.graphicalProperties = GraphicalProperties(noFill=True, ln=_line("D55E00", 1.0))
        elif kind == "mid":
            m = Marker(symbol="circle", size=5); m.graphicalProperties = GraphicalProperties(noFill=True, ln=_line("1F5AA6", 0.9))
        else:
            m = Marker(symbol="star", size=6); m.graphicalProperties = GraphicalProperties(solidFill="009E73", ln=_line("009E73", 1.0))
        return m
    ch = ScatterChart(); ch.scatterStyle = "lineMarker"
    s_ = ser("Band", band_lbl); s_.marker = Marker(symbol="none")
    s_.graphicalProperties = GraphicalProperties(ln=_line("DDDDDD", 1.0, smooth_join=True)); ch.series.append(s_)
    s_ = ser("Sep", "sep"); s_.marker = Marker(symbol="none"); s_.graphicalProperties = GraphicalProperties(ln=_line("A6A6A6", 0.9)); ch.series.append(s_)
    s_ = ser("F371", "F371"); s_.marker = Marker(symbol="none"); s_.graphicalProperties = GraphicalProperties(ln=_line("D55E00", 1.0, "dash")); ch.series.append(s_)
    s_ = ser("F371lbl", "F = 371"); no_line(s_); s_.marker = Marker(symbol="none"); labelled(s_, [lbl(0, 10, "t", "D55E00", italic=True)]); ch.series.append(s_)
    s_ = ser("BKSline", "BKS"); s_.marker = Marker(symbol="none"); s_.graphicalProperties = GraphicalProperties(ln=_line("009E73", 1.25))
    labelled(s_, [lbl(1, 10, "r", "009E73", rot=-5400000)]); ch.series.append(s_)
    for name, title, kind in (("Fail", "Failure", "fail"), ("Mid", "Mid", "mid"), ("BKS", "BKS reached", "bks")):
        s_ = ser(name, title); no_line(s_); s_.marker = marker(kind); ch.series.append(s_)
    s_ = ser("Frame", "frame"); s_.marker = Marker(symbol="none"); s_.graphicalProperties = GraphicalProperties(ln=_line("000000", AXIS_W)); ch.series.append(s_)
    s_ = ser("Ticks", "ticks"); s_.marker = Marker(symbol="none"); s_.graphicalProperties = GraphicalProperties(ln=_line("000000", AXIS_W)); ch.series.append(s_)
    for i, t in enumerate(TICKS):                    # tick labels
        s_ = ser("TickLbl", str(t), i0=i, n=1); no_line(s_); s_.marker = Marker(symbol="none")
        labelled(s_, [lbl(0, 11, "b")]); ch.series.append(s_)
    s_ = ser("Title", "Final profit 𝐹"); no_line(s_); s_.marker = Marker(symbol="none"); labelled(s_, [lbl(0, 12, "ctr")]); ch.series.append(s_)
    for name, title, kind in (("LgFail", "Failure (F < 371)", "fail"), ("LgMid", "371 ≤ F < BKS", "mid"), ("LgBKS", "BKS reached", "bks")):
        s_ = ser(name, title); no_line(s_); s_.marker = marker(kind); labelled(s_, [lbl(0, 10, "r")]); ch.series.append(s_)
    s_ = ser("LgBand", band_lbl); s_.marker = Marker(symbol="none")
    s_.graphicalProperties = GraphicalProperties(ln=LineProperties(solidFill="DDDDDD", w=int(9 * PT), cap="flat"))
    labelled(s_, [lbl(1, 10, "r")]); ch.series.append(s_)
    for i, (_, _, n) in enumerate(labels):                                # variant names
        s_ = ser("Names", str(n), i0=i, n=1); no_line(s_); s_.marker = Marker(symbol="none")
        labelled(s_, [lbl(0, 11, "l")]); ch.series.append(s_)
    for i, g in enumerate(("Component", "State")):                       # group names (vertical)
        s_ = ser("Groups", g, i0=i, n=1); no_line(s_); s_.marker = Marker(symbol="none")
        labelled(s_, [lbl(0, 11, "r", "595959", rot=5400000)]); ch.series.append(s_)
    ch.legend = None
    ch.style = None
    ch.width, ch.height = W_CM, W_CM / 1.45
    ch.graphical_properties = GraphicalProperties(ln=LineProperties(noFill=True))
    ch.plot_area.spPr = GraphicalProperties(ln=LineProperties(noFill=True))
    for ax, lo, hi in ((ch.x_axis, XL, XR), (ch.y_axis, YB, YT)):
        ax.delete = False; ax.title = None
        ax.majorGridlines = None; ax.majorTickMark = "none"; ax.minorTickMark = "none"; ax.tickLblPos = "none"
        ax.number_format = ";;;"; ax.numFmt.sourceLinked = False
        ax.scaling.min = lo; ax.scaling.max = hi
        ax.spPr = GraphicalProperties(ln=LineProperties(noFill=True))
    ch.plot_area.layout = Layout(manualLayout=ManualLayout(layoutTarget="inner", xMode="edge", yMode="edge", x=0.0, y=0.0, w=1.0, h=1.0))
    ws._charts = []
    ws.add_chart(ch, "BZ3")
    _print_area(ws, "BZ2:CJ25")
    print(f"{ws.title}: {ny} variants, fail {len(fail)}, mid {len(mid)}, BKS {len(bks)}")


# ---------------------------------------------------------------- Fig. 13: heat map (colored cells)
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
    G = g.loc[g.groupby("Scenario")["PlanF"].idxmax()].copy()           # best of the 10 runs of each scenario (as in Table 15)
    G["r3"] = G["r3"].round(2)
    G["w"] = G["w"].round(5)
    K = G.pivot(index="r3", columns="w", values="kStar").sort_index(ascending=False)
    F = G.pivot(index="r3", columns="w", values="TrueF").sort_index(ascending=False)
    base = df[df.Scenario == "ACC_FULL"].iloc[0]
    r3b, wb_ = round(float(base.r3), 2), round(float(base.w), 5)
    fmin, fmax = float(F.min().min()), float(F.max().max())
    ws = wb.create_sheet("Fig13_heatmap")
    ws["A1"] = "Fig. 13  Best stopping point k⋆ and objective value F for combinations of the material recovery value ratio and the unit time disassembly cost (Case 3; bold frame = base setting)"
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
    ws.cell(row=r, column=3, value="Unit disassembly cost w (columns); Recycling value ratio r3 (rows)").font = f_axis
    # color bar
    ws.cell(row=3, column=4 + F.shape[1], value="F").font = f_axis
    for i in range(F.shape[0]):
        t = 1 - i / (F.shape[0] - 1)
        c = ws.cell(row=4 + i, column=4 + F.shape[1], value=f"{fmin + t * (fmax - fmin):.1f}")
        c.font, c.fill = f_cell, PatternFill("solid", fgColor=_coolwarm(t))
        c.alignment = Alignment(horizontal="center", vertical="center")
    _heat_chart(ws)
    print(f"Fig13_heatmap: {F.shape[0]} x {F.shape[1]}, base r3 = {r3b}, w = {wb_:g}")


# ---------------------------------------------------------------- Fig. 13: heat map (native Excel chart built from the cell table)
def _heat_chart(ws):
    """Build the heat map chart from the table B3:I9 (with fill colors): each cell is a thick line segment (color = fill color), data labels show k⋆ and F."""
    from openpyxl.chart.series import SeriesLabel
    from openpyxl.chart.label import DataLabel
    ws_vals = [[ws.cell(row=r, column=c) for c in range(3, 9)] for r in range(4, 10)]
    wlab = [str(ws.cell(row=3, column=c).value) for c in range(3, 9)]
    rlab = [str(ws.cell(row=r, column=2).value) for r in range(4, 10)]
    bar = [(str(ws.cell(row=r, column=10).value), ws.cell(row=r, column=10).fill.fgColor.rgb[-6:]) for r in range(4, 10)]
    nr, nc = len(ws_vals), len(ws_vals[0])
    UNIT_PT = 31.0                                        # row height (pt); the line width must be adjusted if the chart size changes
    DC = 26                                               # helper data in columns Z and AA (hidden)
    for r in range(1, ws.max_row + 1):
        for c in range(DC, DC + 2):
            ws.cell(row=r, column=c).value = None
    row = [2]
    def pts(xy):
        r0 = row[0]
        for k, (x, y) in enumerate(xy):
            ws.cell(row=r0 + k, column=DC, value=x); ws.cell(row=r0 + k, column=DC + 1, value=y)
        row[0] += len(xy)
        return r0, len(xy)
    def ser(r0, n, title):
        s_ = Series(Reference(ws, min_col=DC + 1, min_row=r0, max_row=r0 + n - 1),
                    Reference(ws, min_col=DC, min_row=r0, max_row=r0 + n - 1))
        s_.tx = SeriesLabel(v=title); s_.smooth = False
        return s_
    def label_only(s_, idx, size=9.5, pos="ctr", bold=False):
        s_.marker = Marker(symbol="none")
        dl = DataLabel(idx=idx, showSerName=True, showVal=False, showLegendKey=False, showCatName=False, dLblPos=pos)
        cp = _cp(size, bold=bold)
        dl.txPr = RichText(p=[Paragraph(pPr=ParagraphProperties(defRPr=cp), endParaRPr=cp)])
        s_.dLbls = DataLabelList(dLbl=[dl], showSerName=False, showVal=False, showLegendKey=False, showCatName=False)
    ch = ScatterChart(); ch.scatterStyle = "lineMarker"
    base = None
    for i in range(nr):
        y = nr - 1 - i
        for j in range(nc):
            c = ws_vals[i][j]
            txt = str(c.value).replace("k* =", "k⋆ =")
            r0, n = pts([(j + 0.03, y), (j + 0.5, y), (j + 0.97, y)])
            s_ = ser(r0, n, txt)
            s_.graphicalProperties = GraphicalProperties(ln=LineProperties(solidFill=c.fill.fgColor.rgb[-6:], w=int(UNIT_PT * 0.94 * PT), cap="flat"))
            label_only(s_, 1)
            ch.series.append(s_)
            if c.border.left.style == "medium":
                base = (j, y)
    for j, w in enumerate(wlab):                          # column labels (w)
        r0, n = pts([(j + 0.5, -0.75)])
        s_ = ser(r0, n, w); s_.graphicalProperties = GraphicalProperties(ln=LineProperties(noFill=True)); label_only(s_, 0, 11)
        ch.series.append(s_)
    for i, r3 in enumerate(rlab):                         # row labels (r3)
        r0, n = pts([(-0.35, nr - 1 - i)])
        s_ = ser(r0, n, r3); s_.graphicalProperties = GraphicalProperties(ln=LineProperties(noFill=True)); label_only(s_, 0, 11)
        ch.series.append(s_)
    # color bar: 6 segments per cell
    seg = 6 * (nr - 1)
    cols = [b[1] for b in bar]                            # from high to low
    for k in range(seg + 1):
        t = k / seg; a = min(int(t * (nr - 1)), nr - 2); u = t * (nr - 1) - a
        ca, cb = cols[a], cols[a + 1]
        col = "".join(f"{int(round(int(ca[2*m:2*m+2], 16) * (1 - u) + int(cb[2*m:2*m+2], 16) * u)):02X}" for m in range(3))
        yk = (nr - 1) - t * (nr - 1)
        r0, n = pts([(nc + 0.25, yk), (nc + 0.5, yk)])
        s_ = ser(r0, n, "")
        s_.marker = Marker(symbol="none")
        s_.graphicalProperties = GraphicalProperties(ln=LineProperties(solidFill=col, w=int(UNIT_PT / 6 * 1.15 * PT), cap="flat"))
        ch.series.append(s_)
    for i, (v, _) in enumerate(bar):
        r0, n = pts([(nc + 0.55, nr - 1 - i)])
        s_ = ser(r0, n, v); s_.graphicalProperties = GraphicalProperties(ln=LineProperties(noFill=True)); label_only(s_, 0, 9.5, "r")
        ch.series.append(s_)
    if base:                                              # bold frame for the base setting
        j, y = base
        r0, n = pts([(j, y - 0.5), (j + 1, y - 0.5), (j + 1, y + 0.5), (j, y + 0.5), (j, y - 0.5)])
        s_ = ser(r0, n, "base"); s_.marker = Marker(symbol="none")
        s_.graphicalProperties = GraphicalProperties(ln=_line("000000", 1.8))
        ch.series.append(s_)
    ch.legend = None
    ch.style = None
    ch.visible_cells_only = False                         # the helper columns are hidden but must still be plotted
    ws.column_dimensions["Z"].hidden = True
    ws.column_dimensions["AA"].hidden = True
    ch.width, ch.height = W_CM, W_CM / 1.618
    ch.graphical_properties = GraphicalProperties(ln=LineProperties(noFill=True))
    ch.plot_area.spPr = GraphicalProperties(ln=LineProperties(noFill=True))
    for ax, title, lo, hi in ((ch.x_axis, [("Unit disassembly cost ", ""), ("w", "i")], -0.8, nc + 1.3),
                              (ch.y_axis, [("Recycling value ratio ", ""), ("r", "i"), ("3", "sub")], -1.05, nr - 0.5)):
        ax.delete = False; ax.title = _title_parts(title, 12)
        ax.majorGridlines = None; ax.majorTickMark = "none"; ax.minorTickMark = "none"
        ax.number_format = ";;;"; ax.numFmt.sourceLinked = False
        ax.scaling.min = lo; ax.scaling.max = hi
        ax.spPr = GraphicalProperties(ln=LineProperties(noFill=True)); ax.txPr = _rich(11)
    ch.x_axis.crosses = "min"; ch.y_axis.crosses = "min"
    ch.plot_area.layout = Layout(manualLayout=ManualLayout(layoutTarget="inner", xMode="edge", yMode="edge",
                                                           x=0.08, y=0.02, w=0.90, h=0.83))
    ws._charts = []
    ws.add_chart(ch, "L13")
    _print_area(ws, "L12:V32")
    print(f"{ws.title}: chart {nr} x {nc}, base = {base}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="results")
    ap.add_argument("--restyle", metavar="XLSX", help="rebuild the charts from the data in an existing figures_excel.xlsx (no results needed); writes *_restyled.xlsx")
    ap.add_argument("--sheets", default="Fig10,Fig11,Fig12,Fig13", help="charts to rebuild with --restyle, e.g. Fig12,Fig13")
    a = ap.parse_args()
    if a.restyle:
        from openpyxl import load_workbook
        src = Path(a.restyle)
        wb = load_workbook(src)
        only = tuple(a.sheets.split(","))
        for ws in wb.worksheets:
            if not ws.title.startswith(only):
                continue
            if ws.title.startswith(("Fig10", "Fig11")):
                _conv_chart(ws)
            elif ws.title.startswith("Fig12"):
                _abl_chart(ws)
            elif ws.title.startswith("Fig13"):
                _heat_chart(ws)
        out = src.with_name(src.stem + "_restyled.xlsx")
        wb.save(out); _patch_nowrap(out)
        print(f"saved {out}")
        return
    R = Path(a.results)
    wb = Workbook()
    wb.remove(wb.active)
    convergence(wb, R / "case2_ceiling_fan", 2000, "Fig10_case2", "Fig. 10  Mean convergence curves, Case 2 (E_max = 2,000)")
    convergence(wb, R / "case3_desk_fan", 40000, "Fig11_case3", "Fig. 11  Mean convergence curves, Case 3 (E_max = 40,000)")
    ablation(wb, R / "case3_desk_fan" / "ablation_B10000_runs.csv")
    heatmap(wb, R / "case3_desk_fan" / "problem_analysis_B20000_runs.csv")
    if not wb.sheetnames:
        print("no data found")
        return
    out = R / "figures_excel.xlsx"
    wb.save(out); _patch_nowrap(out)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
