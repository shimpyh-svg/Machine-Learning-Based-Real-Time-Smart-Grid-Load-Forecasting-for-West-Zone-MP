"""Result figures: matplotlib PNG (for the manuscript) + native editable charts in one PPTX."""
import json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.chart.data import CategoryChartData, XyChartData
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
import diagrams

R = json.load(open(os.path.join(os.environ.get("RESULTS_DIR", "Results"), "results.json")))
RES = os.environ.get("RESULTS_DIR", "Results")
FIG = os.environ.get("FIG_DIR", "Figures")
CI, CM = "#2F6DB5", "#C2410C"          # Indore blue, Mhow orange
CG = "#9CA3AF"
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 7, "axes.titlesize": 7.5, "axes.labelsize": 7,
                     "xtick.labelsize": 6.5, "ytick.labelsize": 6.5, "legend.fontsize": 6.5, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.linewidth": 0.6, "savefig.dpi": 300})
W = 3.4
SITES = ["Indore", "Mhow"]
COL = {"Indore": CI, "Mhow": CM}


def save(fig, name):
    fig.savefig(f"{FIG}/{name}.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


# ---------------------------------------------------------------- data shaping
def audit_rows():
    keys = [("missing_target", "Missing AT&C"), ("atc_negative", "AT&C < 0"), ("atc_above_100", "AT&C > 100"),
            ("sold_gt_input", "Billed > injected"), ("input_nonpositive", "Injected ≤ 0"),
            ("be_inconsistent_shifted", "Row inconsistency"), ("duplicates_removed", "Duplicates"), ("accepted", "Accepted")]
    return [(lab, [R[s]["N"]["audit"][k] for s in SITES]) for k, lab in keys]


def monthly(site):
    m = pd.DataFrame(R[site]["N"]["monthly"], columns=["month", "n", "mean", "q25", "q75"])
    return m


def ablation(site):
    return pd.DataFrame(R[site]["N"]["ablation"])


def seasonal(site):
    s = pd.DataFrame(R[site]["N"]["seasonal_rolling"]).set_index("Season").reindex(["Winter", "Summer", "Monsoon"])
    return s


def shap_top(site, k=10):
    return list(R[site]["N"]["shap"].items())[:k]


PRETTY = {"TD": "T&D loss (t)", "BE": "Billing eff. (t)", "ATC_PRIOR": "Identity prior", "SUBSIDY_TO_DEMAND": "Subsidy/demand (t)",
          "ARREAR_TO_DEMAND": "Arrears/demand (t)", "ABR_T": "Avg. billing rate (t)", "LOG_LOAD": "log connected load",
          "LOG_DEMAND": "log billed demand (t)", "LOG_INPUT": "log injected units (t)", "LOG_SOLD": "log billed units (t)",
          "INPUT_PER_KW": "Injected per kW (t)", "INPUT_PER_DTR": "Injected per DTR (t)", "CONS_PER_DTR": "Consumers per DTR",
          "QUARTER": "Quarter", "MONTH_SIN": "Month (sine)", "MONTH_COS": "Month (cosine)", "SEASON_ENC": "Season",
          "SUBSTATION_ENC": "Substation", "FEEDER_TYPE_ENC": "Feeder type", "N_HIST": "History length",
          "ATC_MOM": "AT&C momentum", "CE_MOM": "Coll. eff. momentum"}


def pretty(f):
    if f in PRETTY:
        return PRETTY[f]
    for v, lab in (("ATC", "AT&C"), ("BE", "Billing eff."), ("CE", "Coll. eff."), ("AGE", "Age")):
        if f.startswith(v + "_PREV"):
            return f"{lab} lag {f[-1]}"
        if f == v + "_HMEAN":
            return f"{lab} hist. mean"
        if f == v + "_HSTD":
            return f"{lab} hist. s.d."
    return f


# ---------------------------------------------------------------- matplotlib
def png_all():
    # Fig 1 audit
    rows = audit_rows()
    fig, ax = plt.subplots(figsize=(W, 2.1))
    y = np.arange(len(rows))
    ax.barh(y - 0.2, [r[1][0] for r in rows], 0.4, color=CI, label="Indore")
    ax.barh(y + 0.2, [r[1][1] for r in rows], 0.4, color=CM, label="Mhow")
    for i, r in enumerate(rows):
        ax.text(r[1][0] + 30, i - 0.2, str(r[1][0]), va="center", fontsize=5.5)
        ax.text(r[1][1] + 30, i + 0.2, str(r[1][1]), va="center", fontsize=5.5)
    ax.set_yticks(y, [r[0] for r in rows]); ax.invert_yaxis(); ax.set_xlabel("Records")
    ax.set_xlim(0, 3300); ax.legend(frameon=False, loc="center right"); save(fig, "fig1_audit")
    # Fig 4 corpus
    fig, axs = plt.subplots(2, 1, figsize=(W, 3.3))
    mI, mM = monthly("Indore"), monthly("Mhow")
    months = sorted(set(mI.month) | set(mM.month))
    x = np.arange(len(months))
    nI = mI.set_index("month").reindex(months)["n"].fillna(0); nM = mM.set_index("month").reindex(months)["n"].fillna(0)
    axs[0].bar(x - 0.2, nI, 0.4, color=CI, label="Indore"); axs[0].bar(x + 0.2, nM, 0.4, color=CM, label="Mhow")
    axs[0].set_ylabel("Admissible records"); axs[0].legend(frameon=False, ncol=2); axs[0].set_title("(a) Admissible feeder-months per month", loc="left")
    for m, c, lab in ((mI, CI, "Indore"), (mM, CM, "Mhow")):
        mm = m.set_index("month").reindex(months)
        mm.loc[mm["n"] < 20, ["mean", "q25", "q75"]] = np.nan     # months with fewer than 20 records are not plotted
        axs[1].plot(x, mm["mean"], "-o", ms=2, lw=0.9, color=c, label=lab)
        axs[1].fill_between(x, mm["q25"], mm["q75"], color=c, alpha=0.15, lw=0)
    axs[1].set_ylabel("AT&C loss (%)"); axs[1].set_title("(b) Monthly mean AT&C loss with interquartile range", loc="left")
    for a in axs:
        lab = [pd.Timestamp(m + "-01").strftime("%b-%y") for m in months]
        a.set_xticks(x[::4], lab[::4], rotation=0)
        a.axvline(months.index("2025-01") - 0.5 if "2025-01" in months else len(months) - 4.5, color="k", lw=0.6, ls="--")
    axs[1].text(months.index("2025-01") - 0.3, 75, "test", fontsize=6)
    fig.tight_layout(h_pad=0.6); save(fig, "fig4_corpus")
    # Fig 5 actual vs predicted
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.85), sharey=True)
    for a, s, t in zip(axs, SITES, "ab"):
        p = pd.read_csv(f"{RES}/pred_{s}_N.csv")
        a.scatter(p.y, p.yhat, s=2.5, alpha=0.45, color=COL[s], lw=0)
        a.plot([0, 100], [0, 100], "k--", lw=0.6); a.set_xlim(0, 100); a.set_ylim(0, 100)
        b = [r for r in R[s]["N"]["bench"] if r["Model"].startswith("HXL-GridNet++ (selected")][0]
        a.set_title(f"({t}) {s}, n = {len(p)}", loc="left"); a.set_xlabel("Observed AT&C (%)")
        a.text(3, 90, f"MAE {b['MAE']:.2f}\nR² {b['R2']:.3f}", fontsize=6)
    axs[0].set_ylabel("Predicted AT&C (%)"); fig.tight_layout(w_pad=0.5); save(fig, "fig5_pred")
    # Fig 6 ablation
    fig, ax = plt.subplots(figsize=(W, 2.2))
    aI, aM = ablation("Indore"), ablation("Mhow")
    labs = [c.replace("ExtraTrees", "ET").replace("XGBoost", "XGB").replace("Full, convex NNLS meta-learner (variant B)", "Full, meta (B)") for c in aI.Configuration]
    y = np.arange(len(labs))
    ax.barh(y - 0.2, aI.RMSE, 0.4, color=CI, label="Indore"); ax.barh(y + 0.2, aM.RMSE, 0.4, color=CM, label="Mhow")
    for i in range(len(labs)):
        ax.text(aI.RMSE[i] + 0.1, i - 0.2, f"{aI.RMSE[i]:.2f}", va="center", fontsize=5.5)
        ax.text(aM.RMSE[i] + 0.1, i + 0.2, f"{aM.RMSE[i]:.2f}", va="center", fontsize=5.5)
    lo = min(aI.RMSE.min(), aM.RMSE.min())
    ax.set_xlim(lo - 3, max(aI.RMSE.max(), aM.RMSE.max()) + 1.5)
    ax.set_yticks(y, labs); ax.invert_yaxis(); ax.set_xlabel("Test RMSE (AT&C percentage points)")
    ax.legend(frameon=False, loc="lower right"); save(fig, "fig6_ablation")
    # Fig 7 seasonal
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.8), sharey=True)
    for a, s, t in zip(axs, SITES, "ab"):
        sd = seasonal(s); x = np.arange(3)
        a.bar(x - 0.2, sd["RMSE"], 0.4, color=COL[s], label="HXL-GridNet++")
        a.bar(x + 0.2, sd["Persistence RMSE"], 0.4, color=CG, label="Persistence")
        for i, (v1, v2, n) in enumerate(zip(sd["RMSE"], sd["Persistence RMSE"], sd["n"])):
            a.text(i - 0.2, v1 + 0.4, f"{v1:.1f}", ha="center", fontsize=5.3)
            a.text(i + 0.2, v2 + 0.4, f"{v2:.1f}", ha="center", fontsize=5.3)
        a.set_xticks(x, [f"{k}\n(n={int(n)})" for k, n in zip(sd.index, sd["n"])]); a.set_title(f"({t}) {s}", loc="left")
    axs[0].set_ylabel("RMSE (percentage points)")
    for a in axs:
        a.set_ylim(0, 38)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=CI, label="HXL-GridNet++ (Indore)"), Patch(color=CM, label="HXL-GridNet++ (Mhow)"), Patch(color=CG, label="Persistence")],
               frameon=False, ncol=3, fontsize=5.6, loc="upper center", bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout(w_pad=0.4); save(fig, "fig7_season")
    # Fig 8 confusion
    fig, axs = plt.subplots(1, 2, figsize=(W, 1.75))
    labs = ["Low", "Med.", "High"]
    for a, s, t in zip(axs, SITES, "ab"):
        cm = np.array(R[s]["N"]["risk"]["cm"])
        a.imshow(cm, cmap="Blues" if s == "Indore" else "Oranges")
        for i in range(3):
            for j in range(3):
                a.text(j, i, cm[i, j], ha="center", va="center", fontsize=6.5, color="white" if cm[i, j] > cm.max() * 0.6 else "black")
        a.set_xticks(range(3), labs); a.set_yticks(range(3), labs)
        a.set_xlabel("Predicted class"); a.set_title(f"({t}) {s}, acc. {100 * R[s]['N']['risk']['acc']:.1f}%", loc="left")
        a.spines[:].set_visible(False)
    axs[0].set_ylabel("Observed class"); fig.tight_layout(w_pad=0.8); save(fig, "fig8_risk")
    # Fig 9 SHAP
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.2))
    for a, s, t in zip(axs, SITES, "ab"):
        top = shap_top(s)[::-1]
        a.barh(range(len(top)), [v for _, v in top], color=COL[s])
        a.set_yticks(range(len(top)), [pretty(f) for f, _ in top], fontsize=5.6)
        a.set_title(f"({t}) {s}", loc="left"); a.set_xlabel("mean |SHAP|", fontsize=6)
    fig.tight_layout(w_pad=0.3); save(fig, "fig9_shap")
    # Fig 10 coverage
    fig, ax = plt.subplots(figsize=(W, 1.9))
    for s in SITES:
        cv = pd.DataFrame(R[s]["N"]["coverage"])
        ax.plot(cv.Nominal * 100, cv["Conformal coverage"] * 100, "-o", ms=3, color=COL[s], lw=0.9, label=f"{s}, conformal")
        ax.plot(cv.Nominal * 100, cv["Residual+disagreement coverage"] * 100, "--s", ms=2.5, color=COL[s], lw=0.8, alpha=0.7,
                label=f"{s}, residual + disagreement")
    ax.plot([78, 97], [78, 97], "k:", lw=0.6, label="ideal")
    ax.set_xlabel("Nominal coverage (%)"); ax.set_ylabel("Empirical test coverage (%)"); ax.legend(frameon=False, fontsize=5.3)
    save(fig, "fig10_coverage")


# ---------------------------------------------------------------- editable PPTX
def _style(ch, legend=True, size=9):
    ch.font.size = Pt(size); ch.font.name = "Arial"
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.BOTTOM; ch.legend.include_in_layout = False


def _color(series, hexcol):
    f = series.format.fill; f.solid(); f.fore_color.rgb = RGBColor.from_string(hexcol.strip("#"))


def title(sl, text, sub=None):
    diagrams.label(sl, 0.3, 0.12, 9.4, 0.4, text, 14, RGBColor(0x11, 0x18, 0x27), True)
    if sub:
        diagrams.label(sl, 0.3, 0.5, 9.4, 0.3, sub, 9, RGBColor(0x6B, 0x72, 0x80))


def bar(sl, x, y, w, h, cats, series, colors, horiz=False, legend=True, ttl=None, labels=True, fmt='0.00'):
    cd = CategoryChartData(); cd.categories = cats
    for n, v in series:
        cd.add_series(n, [float(a) for a in v])
    t = XL_CHART_TYPE.BAR_CLUSTERED if horiz else XL_CHART_TYPE.COLUMN_CLUSTERED
    ch = sl.shapes.add_chart(t, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    _style(ch, legend)
    for s, c in zip(ch.series, colors):
        _color(s, c)
    if labels:
        pl = ch.plots[0]; pl.has_data_labels = True; pl.data_labels.number_format = fmt
        pl.data_labels.number_format_is_linked = False; pl.data_labels.font.size = Pt(7)
    if horiz:
        ch.category_axis.reverse_order = True
    if ttl:
        ch.has_title = True; ch.chart_title.text_frame.text = ttl
        ch.chart_title.text_frame.paragraphs[0].runs[0].font.size = Pt(10)
    return ch


def pptx_all():
    prs = Presentation(); prs.slide_width = Inches(10); prs.slide_height = Inches(9.0)
    blank = prs.slide_layouts[6]
    nI, nM = R["Indore"]["N"]["n_feat"], R["Mhow"]["N"]["n_feat"]
    # Fig 1
    sl = prs.slides.add_slide(blank); title(sl, "Figure 1. Data-quality audit and admissibility filter", "record counts per constraint (edit values in the chart data sheet)")
    rows = audit_rows()
    bar(sl, 0.4, 0.9, 9.2, 6.3, [r[0] for r in rows], [("Indore", [r[1][0] for r in rows]), ("Mhow", [r[1][1] for r in rows])], [CI, CM], horiz=True, fmt='0')
    # Fig 2, 3 diagrams (native shapes), each on its own slide
    s2 = diagrams.architecture(prs, nI, nM)
    diagrams.label(s2, 7.0, 0.3, 2.8, 1.0, "Figure 2. Layered architecture of HXL-GridNet++ (all boxes, arrows and labels are editable shapes)", 11, RGBColor(0x11, 0x18, 0x27), True)
    s3, _ = diagrams.flowchart(prs)
    diagrams.label(s3, 7.0, 0.3, 2.8, 1.0, "Figure 3. Processing flowchart of HXL-GridNet++ (editable shapes)", 11, RGBColor(0x11, 0x18, 0x27), True)
    # Fig 4
    sl = prs.slides.add_slide(blank); title(sl, "Figure 4. Corpus characterisation (admissible records)")
    mI, mM = monthly("Indore"), monthly("Mhow"); months = sorted(set(mI.month) | set(mM.month))
    nIs = mI.set_index("month").reindex(months)["n"].fillna(0); nMs = mM.set_index("month").reindex(months)["n"].fillna(0)
    bar(sl, 0.3, 0.8, 9.4, 3.2, months, [("Indore", nIs), ("Mhow", nMs)], [CI, CM], labels=False, ttl="(a) Admissible feeder-months per month")
    cd = CategoryChartData(); cd.categories = months
    cd.add_series("Indore mean AT&C (%)", [None if pd.isna(v) else float(v) for v in mI.set_index("month").reindex(months)["mean"]])
    cd.add_series("Mhow mean AT&C (%)", [None if pd.isna(v) else float(v) for v in mM.set_index("month").reindex(months)["mean"]])
    ch = sl.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS, Inches(0.3), Inches(4.1), Inches(9.4), Inches(3.3), cd).chart
    _style(ch); ch.has_title = True; ch.chart_title.text_frame.text = "(b) Monthly mean AT&C loss"
    for s, c in zip(ch.series, [CI, CM]):
        s.format.line.color.rgb = RGBColor.from_string(c[1:]); s.marker.format.fill.solid(); s.marker.format.fill.fore_color.rgb = RGBColor.from_string(c[1:])
    # Fig 5 scatter
    sl = prs.slides.add_slide(blank); title(sl, "Figure 5. Observed vs predicted AT&C loss on the test partition")
    for i, s in enumerate(SITES):
        p = pd.read_csv(f"{RES}/pred_{s}_N.csv")
        cd = XyChartData(); ser = cd.add_series(f"{s} test feeder-months")
        for a, b in zip(p.y, p.yhat):
            ser.add_data_point(float(a), float(b))
        ide = cd.add_series("y = x"); ide.add_data_point(0, 0); ide.add_data_point(100, 100)
        ch = sl.shapes.add_chart(XL_CHART_TYPE.XY_SCATTER, Inches(0.3 + i * 4.8), Inches(0.9), Inches(4.6), Inches(6.2), cd).chart
        _style(ch); ch.has_title = True; ch.chart_title.text_frame.text = f"({'ab'[i]}) {s}"
        s0 = ch.series[0]; s0.format.line.fill.background(); s0.marker.style = XL_MARKER_STYLE.CIRCLE; s0.marker.size = 3
        s0.marker.format.fill.solid(); s0.marker.format.fill.fore_color.rgb = RGBColor.from_string(COL[s][1:])
        s0.marker.format.line.fill.background()
        s1 = ch.series[1]; s1.marker.style = XL_MARKER_STYLE.NONE; s1.format.line.color.rgb = RGBColor(0, 0, 0); s1.format.line.dash_style = 4
        for ax in (ch.category_axis, ch.value_axis):
            ax.minimum_scale = 0; ax.maximum_scale = 100; ax.has_major_gridlines = False
        ch.category_axis.has_title = True; ch.category_axis.axis_title.text_frame.text = "Observed AT&C (%)"
        ch.value_axis.has_title = True; ch.value_axis.axis_title.text_frame.text = "Predicted AT&C (%)"
    # Fig 6 ablation
    sl = prs.slides.add_slide(blank); title(sl, "Figure 6. Component ablation (test RMSE, percentage points)")
    aI, aM = ablation("Indore"), ablation("Mhow")
    bar(sl, 0.4, 0.8, 9.2, 6.4, list(aI.Configuration), [("Indore", aI.RMSE), ("Mhow", aM.RMSE)], [CI, CM], horiz=True)
    # Fig 7 seasonal
    sl = prs.slides.add_slide(blank); title(sl, "Figure 7. Season-wise RMSE, rolling-origin evaluation (Mar 2024 - Apr 2025)")
    for i, s in enumerate(SITES):
        sd = seasonal(s)
        bar(sl, 0.3 + i * 4.8, 0.9, 4.6, 6.2, [f"{k} (n={int(n)})" for k, n in zip(sd.index, sd["n"])],
            [("HXL-GridNet++", sd["RMSE"]), ("Persistence", sd["Persistence RMSE"])], [COL[s], CG], ttl=f"({'ab'[i]}) {s}", fmt='0.0')
    # Fig 8 confusion as tables
    sl = prs.slides.add_slide(blank); title(sl, "Figure 9. Risk-class confusion matrices (rows observed, columns predicted)")
    for i, s in enumerate(SITES):
        cm = R[s]["N"]["risk"]["cm"]
        tb = sl.shapes.add_table(4, 4, Inches(0.5 + i * 4.8), Inches(1.5), Inches(4.2), Inches(2.6)).table
        hdr = ["Obs. \\ Pred.", "Low", "Medium", "High"]
        for j, h in enumerate(hdr):
            tb.cell(0, j).text = h
        for r_ in range(3):
            tb.cell(r_ + 1, 0).text = hdr[r_ + 1]
            for c_ in range(3):
                tb.cell(r_ + 1, c_ + 1).text = str(cm[r_][c_])
        for r_ in range(4):
            for c_ in range(4):
                for p in tb.cell(r_, c_).text_frame.paragraphs:
                    p.alignment = PP_ALIGN.CENTER
                    for run in p.runs:
                        run.font.size = Pt(12)
        diagrams.label(sl, 0.5 + i * 4.8, 1.05, 4.2, 0.4, f"({'ab'[i]}) {s}, accuracy {100 * R[s]['N']['risk']['acc']:.1f}%", 12, bold=True)
    # Fig 9 SHAP
    sl = prs.slides.add_slide(blank); title(sl, "Figure 10. Mean absolute TreeSHAP attribution, top ten features")
    for i, s in enumerate(SITES):
        top = shap_top(s)
        bar(sl, 0.3 + i * 4.8, 0.9, 4.6, 6.3, [pretty(f) for f, _ in top], [(s, [v for _, v in top])], [COL[s]], horiz=True,
            legend=False, ttl=f"({'ab'[i]}) {s}", fmt='0.00')
    # Fig 10 coverage
    sl = prs.slides.add_slide(blank); title(sl, "Figure 8. Empirical coverage of prediction intervals on the test partition")
    cd = CategoryChartData(); cd.categories = ["80%", "90%", "95%"]
    for s in SITES:
        cv = pd.DataFrame(R[s]["N"]["coverage"])
        cd.add_series(f"{s}, conformal", [float(v) * 100 for v in cv["Conformal coverage"]])
        cd.add_series(f"{s}, residual + disagreement", [float(v) * 100 for v in cv["Residual+disagreement coverage"]])
    cd.add_series("Nominal", [80, 90, 95])
    ch = sl.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(0.4), Inches(0.9), Inches(9.2), Inches(6.3), cd).chart
    _style(ch)
    for s, c in zip(ch.series, [CI, "#93B4DE", CM, "#F2A27A", "#4B5563"]):
        _color(s, c)
    pl = ch.plots[0]; pl.has_data_labels = True; pl.data_labels.number_format = '0.0'; pl.data_labels.number_format_is_linked = False
    pl.data_labels.font.size = Pt(7)
    # slide order must follow figure numbering: move the coverage slide (last) before the risk slide
    lst = prs.slides._sldIdLst; ids = list(lst)
    cov = ids[-1]; lst.remove(cov); lst.insert(7, cov)
    prs.save(f"{FIG}/HXL-GridNet++_Figures_Editable.pptx")
    # diagrams alone for raster rendering into the manuscript
    p2 = Presentation(); p2.slide_width = Inches(6.2); p2.slide_height = Inches(7.15); diagrams.architecture(p2, nI, nM); p2.save(f"{FIG}/fig2_arch.pptx")
    p3 = Presentation(); p3.slide_width = Inches(6.4); p3.slide_height = Inches(8.6); diagrams.flowchart(p3); p3.save(f"{FIG}/fig3_flow.pptx")


if __name__ == "__main__":
    png_all(); pptx_all(); print("figures done")
