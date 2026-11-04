# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Figure 1's scatter panel (``fig:headline-figure``): each arm's lowest Uncheatable Eval loss against pool size.

Figure 1 is a Keynote composite; its right panel was pasted from the matplotlib PDF that the author's
working-tree ``plot_olmixexact_min_bpb_vs_corpus.py`` drew on 2026-10-29 from its local points cache. The panel
is redrawn here by that script's own ``render`` on the frozen points cache, and ``panel_markers`` applies the
same selection to give the six plotted values.
"""

import json
import shutil
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from generative_curation.pretraining.asrun import (
    SWEEPS,
    TAG,
    VENDORED,
    core_v2_stand_in,
    curation_plan_stand_in,
    marin_modules,
    no_network,
    paper_style_stand_in,
    pool_tokens,
    scratch_tree,
)
from generative_curation.pretraining.by_size import BPB_SCRIPT, UNCHEATABLE_SCRIPT, WORKTREE_20261101
from generative_curation.pretraining.olmo_bpb import loader_stand_in
from generative_curation.provenance import stub_module

WORKTREE_20261029 = VENDORED / "worktree_20261029"
PANEL_SCRIPT = "plot_olmixexact_min_bpb_vs_corpus.py"
PANEL_MODULE = f"{SWEEPS}.plot_olmixexact_min_bpb_vs_corpus"
# The script writes beside its checkout.
PAPER_PLOTS = "scratch/plots/olmo_bpb_10k/paper"
PANEL_METRIC = "uncheatable_macro_loss"
PANEL_SUFFIX = "_6arm"


def render_panel(points_cache: Path, out_dir: Path) -> None:
    """Draw the linear-axis, six-arm ``uncheatable_macro_loss`` variant the paper used."""
    with _panel_module() as (panel, tree):
        variant = _paper_variant(panel)
        panel.render(variant, json.loads(points_cache.read_text()), set(panel.DEFAULT_DIMS), dict(panel.PAPER_RELABEL))
        for figure in (tree / PAPER_PLOTS).iterdir():
            shutil.move(figure, out_dir / figure.name)


def panel_markers(points_cache: Path) -> dict[str, tuple[float, float]]:
    """Arm -> (pool tokens, lowest value) as the script's ``render`` selects them (sizes up to 2.9B)."""
    with _panel_module() as (panel, _):
        variant = _paper_variant(panel)
        dims, methods = set(panel.DEFAULT_DIMS), set(variant.methods)
    best: dict[str, float] = {}
    for point in json.loads(points_cache.read_text()):
        if point["method"] in methods and point["dim"] in dims:
            best[point["method"]] = min(best.get(point["method"], point["value"]), point["value"])
    tokens = pool_tokens()
    return {method: (tokens[method], value) for method, value in best.items()}


def _paper_variant(panel):
    return next(v for v in panel.PAPER_VARIANTS if v.metric == PANEL_METRIC and v.suffix == PANEL_SUFFIX and v.linear_x)


@contextmanager
def _panel_module() -> Iterator[tuple[types.ModuleType, Path]]:
    """The panel script, executed from a scratch checkout (it writes beside itself), and that checkout."""
    stand_ins = [
        curation_plan_stand_in(),
        core_v2_stand_in(),
        paper_style_stand_in(),
        loader_stand_in([]),
        stub_module("fsspec", filesystem=no_network),
    ]
    with scratch_tree({f"experiments/scaling_law_sweeps/{PANEL_SCRIPT}": WORKTREE_20261029 / PANEL_SCRIPT}) as tree:
        # The panel imports the BPB script's display table (identical in the tag and this working tree) and the
        # Uncheatable script's W&B helpers, which the frozen path never calls.
        vendored = [
            (f"{SWEEPS}.plot_olmixexact_bpb_by_size", WORKTREE_20261101 / BPB_SCRIPT),
            (f"{SWEEPS}.plot_olmixexact_uncheatable_by_size", TAG / UNCHEATABLE_SCRIPT),
            (PANEL_MODULE, tree / "experiments/scaling_law_sweeps" / PANEL_SCRIPT),
        ]
        with marin_modules(stand_ins, vendored) as modules:
            yield modules[PANEL_MODULE], tree
