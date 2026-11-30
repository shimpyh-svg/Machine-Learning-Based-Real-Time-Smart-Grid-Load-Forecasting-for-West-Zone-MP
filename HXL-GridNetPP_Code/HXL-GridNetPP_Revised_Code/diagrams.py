"""Editable architecture (Fig. 2) and flowchart (Fig. 3) as native PowerPoint shapes."""
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE, MSO_CONNECTOR
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.oxml.ns import qn

INK = RGBColor(0x1F, 0x29, 0x37)
GREY = RGBColor(0x6B, 0x72, 0x80)
FILL = {"data": RGBColor(0xE8, 0xF1, 0xFB), "clean": RGBColor(0xFD, 0xF2, 0xE3), "feat": RGBColor(0xE9, 0xF6, 0xEC),
        "split": RGBColor(0xF3, 0xF4, 0xF6), "learn": RGBColor(0xEE, 0xEA, 0xFB), "fuse": RGBColor(0xFB, 0xE9, 0xEF),
        "out": RGBColor(0xE6, 0xF6, 0xF7), "excl": RGBColor(0xFF, 0xFF, 0xFF)}
EDGE = {"data": RGBColor(0x2F, 0x6D, 0xB5), "clean": RGBColor(0xC2, 0x7C, 0x0E), "feat": RGBColor(0x2E, 0x8B, 0x57),
        "split": RGBColor(0x6B, 0x72, 0x80), "learn": RGBColor(0x5B, 0x4B, 0xB7), "fuse": RGBColor(0xB8, 0x3B, 0x5E),
        "out": RGBColor(0x0E, 0x8A, 0x92), "excl": RGBColor(0xB9, 0x1C, 0x1C)}


def box(sl, x, y, w, h, text, kind, size=11, bold_first=True, shape=MSO_SHAPE.ROUNDED_RECTANGLE, dash=False):
    s = sl.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
    s.fill.solid(); s.fill.fore_color.rgb = FILL[kind]
    s.line.color.rgb = EDGE[kind]; s.line.width = Pt(1.25)
    if dash:
        s.line.dash_style = 4
    if shape == MSO_SHAPE.ROUNDED_RECTANGLE:
        s.adjustments[0] = 0.12
    tf = s.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05); tf.margin_top = tf.margin_bottom = Inches(0.03)
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, line in enumerate(text.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = line
        r.font.size = Pt(size if i == 0 else size - 1.5); r.font.name = "Arial"
        r.font.bold = bold_first and i == 0; r.font.color.rgb = INK
    s.shadow.inherit = False
    return s


def label(sl, x, y, w, h, text, size=10, color=GREY, bold=False, align=PP_ALIGN.LEFT, rot=0):
    t = sl.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = t.text_frame; tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    p = tf.paragraphs[0]; p.alignment = align
    r = p.add_run(); r.text = text; r.font.size = Pt(size); r.font.name = "Arial"; r.font.bold = bold; r.font.color.rgb = color
    t.rotation = rot
    return t


def arrow(sl, x1, y1, x2, y2, color=INK, dash=False):
    c = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = color; c.line.width = Pt(1.25)
    if dash:
        c.line.dash_style = 4
    ln = c.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return c


def elbow(sl, pts, color=INK, dash=False):
    for (a, b), (c_, d) in zip(pts[:-2], pts[1:-1]):
        ln = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(a), Inches(b), Inches(c_), Inches(d))
        ln.line.color.rgb = color; ln.line.width = Pt(1.25)
        if dash:
            ln.line.dash_style = 4
    arrow(sl, *pts[-2], *pts[-1], color=color, dash=dash)


def architecture(prs, nI=40, nM=38):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    W = 6.0
    label(sl, 0.1, 0.05, 1.2, 0.3, "Layer", 9, bold=True)
    rows = [("L1", 0.35), ("L2", 1.15), ("L3", 2.0), ("L4", 3.55), ("L5", 4.3), ("L6", 5.25), ("L7", 6.45)]
    names = ["Data", "Quality", "Features", "Split", "Learners", "Fusion", "Decision"]
    for (l, y), n in zip(rows, names):
        label(sl, 0.05, y + 0.12, 0.55, 0.4, f"{l}\n{n}", 8, bold=True)
    x0 = 0.65
    # L1
    box(sl, x0, 0.35, 2.4, 0.6, "Indore returns\n2023-2025, combined workbook", "data", 10)
    box(sl, x0 + 2.55, 0.35, 2.4, 0.6, "Mhow returns\nconsolidated workbook", "data", 10)
    # L2
    box(sl, x0, 1.15, 5.35, 0.65, "Schema harmonisation and admissibility filter  Eq. (5)-(6)\n ",
        "clean", 10)
    label(sl, x0 + 0.1, 1.5, 5.2, 0.25, "I > 0,  0 < ηb ≤ 100,  0 ≤ AT&C ≤ 100,  0 ≤ ηc ≤ 200,  |ηb(units) − ηb(reported)| ≤ 2,  one record per feeder-month",
          7.5, INK, align=PP_ALIGN.CENTER)
    # L3 feature blocks
    blocks = [("Calen-\ndar", "3"), ("Feeder\nhistory", "12"), ("Expan-\nding stats", "7"), ("Momen-\ntum", "2"),
              ("Energy\naccount (t)", f"{nI - 28} / {nM - 28}"), ("Identity\nprior", "1"), ("Categ-\norical", "3")]
    bw = 5.35 / 7
    for i, (b, n) in enumerate(blocks):
        box(sl, x0 + i * bw + 0.02, 2.0, bw - 0.04, 0.72, b, "feat", 8.5, bold_first=False)
        label(sl, x0 + i * bw, 2.75, bw, 0.2, n, 8, INK, True, PP_ALIGN.CENTER)
    box(sl, x0, 3.0, 5.35, 0.42, "Excluded: ηc(t), collection(t), CRPU(t), total realisation(t), loss gap, composite indices",
        "excl", 8, bold_first=False, dash=True)
    # L4
    box(sl, x0, 3.55, 3.7, 0.55, "Training partition, Jan 2023 - Dec 2024\nexpanding monthly folds: tuning and out-of-fold predictions", "split", 9)
    box(sl, x0 + 3.8, 3.55, 1.55, 0.55, "Test partition\nJan-Apr 2025", "split", 9)
    # L5
    for i, (n, e) in enumerate([("Ridge", "Eq. (11)"), ("XGBoost", "Eq. (12)"), ("ExtraTrees", "Eq. (13)")]):
        box(sl, x0 + i * 1.8, 4.3, 1.7, 0.6, f"{n}\n{e}", "learn", 10)
    # L6
    box(sl, x0, 5.25, 2.55, 0.65, "Variant A\ninverse-RMSE weights  Eq. (14)", "fuse", 9.5)
    box(sl, x0 + 2.8, 5.25, 2.55, 0.65, "Variant B\nconvex NNLS meta-learner  Eq. (15)-(16)", "fuse", 9.5)
    box(sl, x0 + 1.4, 6.0, 2.55, 0.35, "selection on out-of-fold RMSE  Eq. (17)", "fuse", 8.5, bold_first=False)
    # L7
    for i, (n, e) in enumerate([("TreeSHAP", "Eq. (18)"), ("Conformal band", "Eq. (19)-(20)"), ("Risk class", "Eq. (21)")]):
        box(sl, x0 + i * 1.8, 6.45, 1.7, 0.6, f"{n}\n{e}", "out", 9.5)
    # arrows
    for xa in (x0 + 1.2, x0 + 3.75):
        arrow(sl, xa, 0.95, xa, 1.15)
    arrow(sl, x0 + 2.67, 1.8, x0 + 2.67, 2.0)
    arrow(sl, x0 + 2.67, 3.42, x0 + 2.67, 3.55)
    for i in range(3):
        arrow(sl, x0 + 0.85 + i * 1.8, 4.1, x0 + 0.85 + i * 1.8, 4.3)
    for i in range(3):
        ln = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0 + 0.85 + i * 1.8), Inches(4.9), Inches(x0 + 0.85 + i * 1.8), Inches(5.12))
        ln.line.color.rgb = INK; ln.line.width = Pt(1.25)
    ln = sl.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x0 + 0.85), Inches(5.12), Inches(x0 + 4.45), Inches(5.12))
    ln.line.color.rgb = INK; ln.line.width = Pt(1.25)
    arrow(sl, x0 + 1.27, 5.12, x0 + 1.27, 5.25); arrow(sl, x0 + 4.07, 5.12, x0 + 4.07, 5.25)
    arrow(sl, x0 + 1.27, 5.9, x0 + 1.6, 6.0); arrow(sl, x0 + 4.07, 5.9, x0 + 3.8, 6.0)
    for i in range(3):
        arrow(sl, x0 + 2.67, 6.35, x0 + 0.85 + i * 1.8, 6.45)
    return sl


def flowchart(prs):
    sl = prs.slides.add_slide(prs.slide_layouts[6])
    cx, w, h = 3.2, 3.0, 0.42
    steps = [("S1  Load source workbooks", "data"), ("S2  Harmonise schema, Eq. (5)", "data"),
             (None, "clean"), ("S3  Build leakage-free features, Eq. (7)-(10)", "feat"),
             ("S4  Temporal split: train | test", "split"), ("S5  Tune Ridge, XGBoost, ExtraTrees on monthly folds", "learn"),
             ("S6  Out-of-fold predictions on expanding monthly folds", "learn"), ("S7  Inverse-RMSE weights and convex NNLS meta-learner", "fuse"),
             (None, "fuse"), ("S8  Refit components on full training partition", "learn"),
             ("S9  Predict test, apply frozen combination, clip to [0, 100]", "learn"),
             ("S10  TreeSHAP, conformal band, risk class", "out")]
    y = 0.2
    centers = []
    for s, k in steps:
        if s is None:
            if k == "clean":
                d = box(sl, cx - 1.1, y, 2.2, 0.75, "Admissible?\nEq. (6)", "clean", 9, shape=MSO_SHAPE.DIAMOND)
                box(sl, cx + 1.75, y + 0.17, 1.35, 0.42, "Reject and log\n(audit, Figure 1)", "excl", 8.5, dash=True)
                arrow(sl, cx + 1.1, y + 0.375, cx + 1.75, y + 0.375, EDGE["excl"], dash=True)
                label(sl, cx + 1.2, y + 0.12, 0.4, 0.2, "no", 8)
                label(sl, cx + 0.08, y + 0.78, 0.4, 0.2, "yes", 8)
                centers.append((y, y + 0.75)); y += 1.0
            else:
                box(sl, cx - 1.1, y, 2.2, 0.75, "RMSE_B < 0.99 RMSE_A\nout-of-fold?", "fuse", 8.5, shape=MSO_SHAPE.DIAMOND)
                box(sl, cx + 1.9, y + 0.17, 1.2, 0.42, "use variant A", "fuse", 8.5)
                box(sl, cx - 3.1, y + 0.17, 1.2, 0.42, "use variant B", "fuse", 8.5)
                arrow(sl, cx + 1.1, y + 0.375, cx + 1.9, y + 0.375); arrow(sl, cx - 1.1, y + 0.375, cx - 1.9, y + 0.375)
                label(sl, cx + 1.2, y + 0.12, 0.4, 0.2, "no", 8); label(sl, cx - 1.5, y + 0.12, 0.4, 0.2, "yes", 8)
                # both rejoin the main path
                elbow(sl, [(cx + 2.5, y + 0.59), (cx + 2.5, y + 0.92), (cx + 0.6, y + 0.92), (cx + 0.6, y + 1.0)])
                elbow(sl, [(cx - 2.5, y + 0.59), (cx - 2.5, y + 0.92), (cx - 0.6, y + 0.92), (cx - 0.6, y + 1.0)])
                centers.append((y, y + 0.75)); y += 1.0
        else:
            box(sl, cx - w / 2, y, w, h, s, k, 9, bold_first=False)
            centers.append((y, y + h)); y += h + 0.2
    for (a, b), (c, d) in zip(centers[:-1], centers[1:]):
        if c - b > 0.21:   # after the selection diamond the elbows already join
            continue
        arrow(sl, cx, b, cx, c)
    label(sl, cx + 1.6, centers[5][0] - 0.02, 1.6, 0.5, "training data only:\nno test information", 7.5, EDGE["fuse"], True)
    return sl, y


if __name__ == "__main__":
    prs = Presentation(); prs.slide_width = Inches(6.2); prs.slide_height = Inches(7.15)
    architecture(prs)
    prs2 = Presentation(); prs2.slide_width = Inches(6.4); prs2.slide_height = Inches(8.6)
    flowchart(prs2)
    prs.save("test_arch.pptx"); prs2.save("test_flow.pptx")
