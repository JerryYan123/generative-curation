"""Paper figure: F1 vs lpv11 against end-to-end throughput, every classifier + shipped pipelines + lpv11. Broken y-axis."""

import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
# COST=classifier (default): model cost only, extraction excluded. COST=pipeline: end-to-end incl. resiliparse-rs.
CLASSIFIER_ONLY = os.environ.get("COST", "classifier") != "pipeline"
D = json.load(open(os.path.join(HERE, "planner_series.json")))
A = D["anchors"]
REG = {r["id"]: r for r in D["registry"]}

INK, INK2, MUTED, GRID, SURF = "#111111", "#444444", "#8a8985", "#e3e3e0", "#ffffff"
FAM_COLOR = {"ModernBERT Family": "#2a78d6", "Pooled Transformer": "#1baf7a", "FastText": "#eda100"}
V1C = V2C = INK

# Same rcParams as the paper's loss figures (experiments/scaling_law_sweeps/plot_loss_vs_tokens_by_size.py PAPER_RCPARAMS).
mpl.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "font.family": "DejaVu Sans",
    "font.size": 37, "axes.titlesize": 37, "axes.labelsize": 37, "xtick.labelsize": 33, "ytick.labelsize": 33, "legend.fontsize": 31,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 1.2,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 1.2, "ytick.major.width": 1.2,
    "legend.frameon": False, "figure.dpi": 120,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True, "pdf.fonttype": 42,
})

FLEET_CHIPS, FLEET_CORES, CPU_PER_CHIP = 1000, 5000, 5
TOTAL_DOCS = D["meta"]["totalDocs"]


def chip_sec(r, classifier_only=CLASSIFIER_ONLY):
    """Accelerator-seconds for the whole corpus. classifier_only drops the extractor stage (resiliparse-rs), so a
    point is the model's own cost; Generative Curation has no classifier stage, so it is always its full cost."""
    total = 0.0
    for b in r["breakdown"]:
        if classifier_only and b["label"].startswith("resiliparse-rs"):
            continue
        total += b["days"] * (FLEET_CHIPS if b["device"] == "tpu" else FLEET_CORES / CPU_PER_CHIP) * 86400
    return total


def tput(r):
    """Classifier throughput relative to Generative Curation (ratio of documents per accelerator-second)."""
    return chip_sec(A["lpv11"]) / chip_sec(r)


def family(sid):
    if sid.startswith("fasttext"):
        return "FastText"
    if "pooled" in sid:
        return "Pooled Transformer"
    return "ModernBERT Family"


singles = [s for s in D["singles"] if not s["id"].startswith("fasttext_w")]  # drop the 3 hq-trained fastText
pts = []
for s in singles:
    pts.append(dict(id=s["id"], x=tput(s["best"]), y=s["best"]["f1"], text=bool(s["requires_text"]), fam=family(s["id"])))
by_id = {p["id"]: p for p in pts}

# HTML -> TEXT twins (same architecture and training size)
TWINS = [("fasttext_lpv11_w640", "fasttext_lpv11_text_w640"), ("pooled_lpv11_1M_r5", "text_pooled_1M"), ("pooled_lpv11_10M", "text_pooled_10M"),
         ("pooled_lpv11_90M", "text_pooled_90M"), ("bert_lpv11_base_1M", "text_base_1M"), ("bert_lpv11_base_10M", "text_base_10M"),
         ("sweep_ettin68_1M", "text_ettin68_1M"), ("bert_lpv11_ettin68_10M", "text_ettin68_10M")]
CASCADE = ["fasttext_lpv11_text_w640", "text_pooled_90M", "text_ettin68_10M_c2048"]
LABELS = {  # id: (text, dx, dy, ha, va)
    "text_base_10M": ("ModernBERT-base 10M", -16, 0, "right", "center"),
    "text_ettin68_10M_c2048": ("Ettin-68M @ 2k", 0, -18, "center", "top"),
    "text_pooled_90M": ("Pooled Transformer", 15, 7, "left", "bottom"),
    "fasttext_lpv11_text_w640": ("FastText", 0, -14, "center", "top"),
}

v1, v2, lp = A["v1"], A["v2"], A["lpv11"]
x1, y1, x2, y2, xl = tput(v1), v1["f1"], tput(v2), v2["f1"], tput(lp)

XBREAK = os.environ.get("XBREAK", "0") == "1"
fig = plt.figure(figsize=(16.5, 11))
# 2x2 grid: narrow left column holds only the 1x reference; top row holds only F1 = 1. Data lives lower-right.
gs = fig.add_gridspec(2, 2, height_ratios=[1.35, 7.5], width_ratios=[1, 9] if XBREAK else [0.0001, 9], hspace=0.06, wspace=0.05 if XBREAK else 0.0)
axTL, axT, axL, ax = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
XL_LIM, XR_LIM = ((0.6, 1.7), (20, 12000)) if XBREAK else ((0.6, 1.7), (0.6, 80000 if CLASSIFIER_ONLY else 14000))
for a_ in (axTL, axT, axL, ax):
    a_.set_xscale("log")
axTL.set_xlim(*XL_LIM); axL.set_xlim(*XL_LIM); axT.set_xlim(*XR_LIM); ax.set_xlim(*XR_LIM)
axTL.set_ylim(0.982, 1.018); axT.set_ylim(0.982, 1.018)
axL.set_ylim(0.765, 0.892); ax.set_ylim(0.765, 0.892)
# spines: outer frame only
for a_ in (axTL, axT):
    a_.spines["bottom"].set_visible(False)
    a_.tick_params(axis="x", which="both", bottom=False, labelbottom=False)
for a_ in (axT, ax):
    a_.spines["left"].set_visible(False)
    a_.tick_params(axis="y", which="both", left=False, labelleft=False)
for a_ in (axL, ax):
    a_.spines["top"].set_visible(False)
axTL.set_yticks([1.0])
axL.set_xticks([1.0]); axL.set_xticklabels(["1×"])
axL.xaxis.set_minor_locator(mpl.ticker.NullLocator())
axTL.xaxis.set_minor_locator(mpl.ticker.NullLocator())
for a_ in (axTL, axL):
    a_.grid(False)
fig.subplots_adjust(left=0.14, right=0.975, top=0.97, bottom=0.15)
# break marks: short diagonals at every seam. y-break on the left column, x-break on the bottom row.
BK = dict(color="#777777", clip_on=False, lw=1.6)
# marks in figure-fraction units so both breaks look identical regardless of panel size
def mark(x, y, w=0.007, h=0.012):
    fig.add_artist(Line2D([x - w, x + w], [y - h, y + h], transform=fig.transFigure, **BK))
if not XBREAK:
    for a_ in (axTL, axL):
        a_.set_visible(False)
    for a_ in (axT, ax):
        a_.spines["left"].set_visible(True)
        a_.tick_params(axis="y", which="both", left=True, labelleft=True)
    axT.set_yticks([1.0])
bb_L, bb_TL, bb_R = axL.get_position(), axTL.get_position(), ax.get_position()
# y-break on the left spine: one mark at the bottom of the top-left panel, one at the top of the bottom-left panel
if XBREAK:
    mark(bb_L.x0, bb_TL.y0); mark(bb_L.x0, bb_L.y1)
    mark(bb_L.x1, bb_L.y0); mark(bb_R.x0, bb_R.y0)
else:
    mark(bb_R.x0, bb_TL.y0); mark(bb_R.x0, bb_R.y1)

# classifiers
for p in pts:
    c = FAM_COLOR[p["fam"]]
    if p["id"] in CASCADE:
        ax.plot(p["x"], p["y"], "o", ms=28, mfc=c, mec=INK, mew=3.6, zorder=4)
    else:
        ax.plot(p["x"], p["y"], "o", ms=21, mfc=c, mec=SURF, mew=1.2, zorder=3)
# shipped pipelines and lpv11
ax.plot(x2, y2, "D", ms=30, mfc=INK, mec=SURF, mew=1.0, zorder=7)
ax.annotate(f"GC-Cascade\nF1 {y2:.3f}, {x2:,.0f}×", (x2, y2), (30, 0), textcoords="offset points", ha="left", va="center", fontsize=33, color=V2C, fontweight="bold")
(axTL if XBREAK else axT).plot(xl, 1.0, "*", ms=38, mfc=INK, mec=SURF, mew=0.6, zorder=6)
_sa = axTL if XBREAK else axT
fig.text(_sa.transData.transform((xl, 1.0))[0] / fig.bbox.width + 0.012, _sa.transData.transform((xl, 1.0))[1] / fig.bbox.height, "GC-LLM\nF1 1.000, 1×", ha="left", va="center", fontsize=33, color=INK, fontweight="bold")
# speed-up guide: dotted verticals from lpv11 through the panel break
ax.axvline(x2, color="#d0d0cc", lw=0.6, ls=(0, (1, 3)), zorder=0)


fig.supxlabel("Relative Throughput (log scale)", x=0.56, y=0.025)
fig.supylabel("Keep/Filter Agreement (F1)", x=0.01, y=0.55)
ax.xaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}×"))
h = [Line2D([], [], marker="o", ls="", ms=21, mfc=FAM_COLOR[k], mec=FAM_COLOR[k], label=k) for k in FAM_COLOR]
h += [Line2D([], [], marker="o", ls="", ms=26, mfc=SURF, mec=INK, mew=3.6, label="GC-Cascade Stage"),
      Line2D([], [], marker="D", ls="", ms=26, mfc=INK, mec=INK, label="GC-Cascade")]
ax.legend(handles=h, loc="lower left", bbox_to_anchor=(-0.13 if XBREAK else 0.0, 0.0), ncol=1, handletextpad=0.5, borderaxespad=0.3, labelspacing=0.35)
for ext in ("png", "pdf"):
    fig.savefig(os.path.join(HERE, f"gc_cascade_f1_vs_throughput_{'classifier' if CLASSIFIER_ONLY else 'pipeline'}{'_xbreak' if XBREAK else ''}.{ext}"), dpi=200, bbox_inches="tight", pad_inches=0.3)
print(f"wrote gc_cascade_f1_vs_throughput_{'classifier' if CLASSIFIER_ONLY else 'pipeline'}{'_xbreak' if XBREAK else ''}.{{png,pdf}}")
print(f"cascade {x2:,.0f}x | base-10M {by_id['text_base_10M']['x']:,.0f}x | pooled90M-text {by_id['text_pooled_90M']['x']:,.0f}x | fastText-text {by_id['fasttext_lpv11_text_w640']['x']:,.0f}x")
print("lpv11 breakdown:", A["lpv11"]["breakdown"]); print("v2 breakdown:", [(b["label"], round(b["days"], 2)) for b in v2["breakdown"]])
