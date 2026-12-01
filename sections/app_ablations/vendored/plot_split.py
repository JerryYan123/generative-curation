"""Render the filter and extractor ablation figures, one controlled comparison per row.

A row holds one component fixed and varies the other, says so in its
title, and names only the varied component in its legend. Color is per corpus, so a corpus keeps
its color across both figures. Reads the frozen records snapshot, so nothing touches GCS.

Usage (from the marin repo root):
    uv run --no-sync python scratch/filter_extract_ablation/plot_split.py SNAPSHOT.json OUTPUT_DIR
"""

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

from experiments.scaling_law_sweeps.plot_loss_vs_tokens_by_size import PAPER_RCPARAMS
from experiments.scaling_law_sweeps.plot_olmixexact_bpb_by_size import METRIC_LABEL, _legend_label, _tokens_label

METRIC = "olmix51_bpb"
DIMS = (512, 1536, 2432)
SUFFIX = "_mix_olmixexact_lambda0p01"
NO_FILTER_RESILIPARSE = "resiliparse_10k" + SUFFIX
GC_CASCADE = "lpv11_fastpipe_v2_10k" + SUFFIX
LLM_FILTER_CASCADE_EXTRACTOR = "lpv11_forkrs_10k" + SUFFIX
GC_LLM = "lpv11_10k" + SUFFIX

# Locked curation colors: Resiliparse purple, GC-Cascade dark green, GC-LLM light green,
# fork-extracted lpv11 brown.
COLOR = {
    NO_FILTER_RESILIPARSE: "#9467bd",
    GC_CASCADE: "#006d2c",
    LLM_FILTER_CASCADE_EXTRACTOR: "#7f3b08",
    GC_LLM: "#74c476",
}
LINEWIDTH = {GC_CASCADE: 4.2, GC_LLM: 4.2}
DEFAULT_LINEWIDTH = 3.0
LEGEND_SIZE = 20


@dataclass(frozen=True)
class Row:
    note: str
    lines: tuple[tuple[str, str], ...]  # (method, legend label), in legend order


FIGURES = {
    "filter_ablation_cascade_extractor": (
        Row(
            "Held fixed: Cascade Extractor — varying: Filter",
            # The unfiltered corpus uses upstream Resiliparse, not the cascade extractor. Under the
            # cascade filter the two extractors give the same bpb, so it stands in as the no-filter arm.
            (
                (NO_FILTER_RESILIPARSE, "No Filter (Resiliparse)"),
                (LLM_FILTER_CASCADE_EXTRACTOR, "LLM Filter"),
                (GC_CASCADE, "Cascade Filter"),
            ),
        ),
    ),
    "extract_ablation_llm_filter": (
        Row(
            "Held fixed: LLM Filter — varying: Extractor",
            ((GC_LLM, "LLM Extractor"), (LLM_FILTER_CASCADE_EXTRACTOR, "Cascade Extractor")),
        ),
    ),
}


def _draw_row(subfig, row: Row, records: list[dict]) -> None:
    axes = subfig.subplots(1, len(DIMS), sharey=True)
    for ax, dim in zip(axes, DIMS, strict=True):
        params = next(r["total_params"] for r in records if r["hidden_dim"] == dim)
        for method, label in row.lines:
            pts = sorted(
                (r["tokens"], r["bpb"][METRIC]) for r in records if r["method"] == method and r["hidden_dim"] == dim
            )
            if not pts:
                continue
            x, y = np.array([p[0] for p in pts]), np.array([p[1] for p in pts])
            width = LINEWIDTH.get(method, DEFAULT_LINEWIDTH)
            # Thinner lines draw on top so a thin line stays visible where it overlaps a thick one.
            z = 10 - width
            ax.plot(
                x,
                y,
                "-",
                color=COLOR[method],
                linewidth=width,
                alpha=0.95,
                marker="o",
                markersize=9.2,
                markeredgecolor="white",
                markeredgewidth=0.8,
                label=_legend_label(method, label),
                zorder=z,
            )
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        subs = (1.0,) if np.log10(hi / lo) > 1.6 else (1.0, 2.0, 5.0)
        ax.xaxis.set_major_locator(mticker.LogLocator(base=10, subs=subs))
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(_tokens_label))
        ax.xaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_title(f"{params / 1e9:.1f}B params" if params >= 1e9 else f"{params / 1e6:.0f}M params")
        ax.set_xlabel("Tokens trained")
        ax.grid(True, which="major", linewidth=0.5, alpha=0.35)
    axes[0].set_ylabel(METRIC_LABEL[METRIC])
    subfig.suptitle(row.note, style="italic", fontsize=plt.rcParams.get("axes.titlesize", 16))
    handles, labels = axes[0].get_legend_handles_labels()
    subfig.legend(handles, labels, loc="lower center", ncol=len(labels), fontsize=LEGEND_SIZE, frameon=False)
    subfig.subplots_adjust(top=0.80, bottom=0.25, wspace=0.12)


def main() -> None:
    snapshot, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    records = [r for r in json.loads(snapshot.read_text()) if METRIC in r["bpb"] and r["hidden_dim"] in DIMS]
    plt.rcParams.update(PAPER_RCPARAMS)
    for name, rows in FIGURES.items():
        fig = plt.figure(figsize=(7.2 * len(DIMS), 7.6 * len(rows)))
        for subfig, row in zip(fig.subfigures(len(rows), 1, hspace=0.04, squeeze=False).ravel(), rows, strict=True):
            _draw_row(subfig, row, records)
        stem = out_dir / f"olmixexact_{METRIC}_by_size_{name}"
        fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight", pad_inches=0.3)
        fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0)
        plt.close(fig)
        print(f"wrote {stem}.{{png,pdf}}")


if __name__ == "__main__":
    main()
