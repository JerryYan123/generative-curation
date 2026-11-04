# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 1 figures: ``fig:headline-figure`` (Figure 1) and ``fig:curation-examples`` (Figure 2).

Both are Keynote composites and ship as the exported PDFs. Figure 1's right panel was pasted from a matplotlib
render (2026-10-29); that panel is redrawn here by the as-run script from its frozen points cache, and its six
markers (each arm's pool size and lowest Uncheatable Eval loss, sizes up to 2.9B) are checked against the
values the 2026-10-29 render plots.
"""

import shutil
from pathlib import Path

from generative_curation.pretraining.min_vs_corpus import panel_markers, render_panel

CACHE = Path(__file__).parent / "cache"
FIGURE_1 = CACHE / "assets" / "Figure1-v6.pdf"
FIGURE_2 = CACHE / "assets" / "Figure2_v2.pdf"
PANEL_POINTS = CACHE / "fig1b_panel" / "points_cache_uncheatable_macro_loss.json"
PANEL_PNG = "olmixexact_min_uncheatable_macro_loss_vs_corpus_6arm_linear.png"
# Marker names in the registry: the arms' corpus keys without the shared mixture suffix.
ARM_SUFFIX = "_10k_mix_olmixexact_lambda0p01"
BILLION = 1e9


def headline_figure(out_dir: Path) -> dict[str, float]:
    shutil.copyfile(FIGURE_1, out_dir / FIGURE_1.name)
    render_panel(PANEL_POINTS, out_dir)
    (out_dir / PANEL_PNG).unlink()  # the PNG twin is not part of the paper
    values = {}
    for method, (tokens, loss) in panel_markers(PANEL_POINTS).items():
        arm = method.removesuffix(ARM_SUFFIX)
        values[f"tokens_B:{arm}"] = tokens / BILLION
        values[f"min_loss:{arm}"] = loss
    return values


def curation_examples(out_dir: Path) -> None:
    shutil.copyfile(FIGURE_2, out_dir / FIGURE_2.name)
