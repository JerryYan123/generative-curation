# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""BPB against tokens trained, one panel per model size, from the as-run Marin scripts.

Two scripts draw four of the paper's figures: ``plot_olmixexact_bpb_by_size`` (Olmix 51-task BPB:
``fig:main-results``, ``fig:single_spec``, ``fig:fx-curves``) and ``plot_olmixexact_uncheatable_by_size``
(Uncheatable Eval BPB: ``fig:main-results-uncheatable``). Each figure runs the script in the source state it
was drawn with; the data come from frozen records or a frozen W&B cache instead of cloud storage.
"""

import shutil
from collections.abc import Sequence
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
    scratch_tree,
)
from generative_curation.pretraining.olmo_bpb import BpbRecord, loader_stand_in
from generative_curation.provenance import run_script, stub_module

BPB_SCRIPT = "plot_olmixexact_bpb_by_size.py"
UNCHEATABLE_SCRIPT = "plot_olmixexact_uncheatable_by_size.py"
# Source states of the two scripts (see each directory's origin in the registry).
REPLAY_20260925 = VENDORED / "replay_20260925T0906Z"  # transcript replay at the Fig 4/7 render of 2026-09-25
INFERRED_20260926 = VENDORED / "inferred_20260926T1050Z"  # the replay plus the final as-paper --recolor hunk
WORKTREE_20261101 = VENDORED / "worktree_20261101"  # author's working tree of 2026-11-01 23:41 PST
TAG_STATE = TAG  # lpv11-8m-as-run
# Where the Uncheatable script keeps its W&B cache and writes its figures, relative to its checkout.
PAPER_PLOTS = "scratch/plots/olmo_bpb_10k/paper"
WANDB_CACHE = "wandb_uncheatable_olmixexact_cache.json"


def render_olmix51(script_state: Path, records: Sequence[BpbRecord], argv: Sequence[str]) -> None:
    """Run ``plot_olmixexact_bpb_by_size`` of ``script_state`` with its record loader serving ``records``."""
    with marin_modules(_bpb_stand_ins(records)):
        run_script(script_state / BPB_SCRIPT, argv)


def render_uncheatable(
    script_state: Path, bpb_state: Path, wandb_cache: Path, argv: Sequence[str], out_dir: Path
) -> None:
    """Run ``plot_olmixexact_uncheatable_by_size`` of ``script_state`` on a frozen W&B cache.

    The script reads its cache from, and writes its figures to, ``scratch/plots/olmo_bpb_10k/paper`` beside its
    own checkout, so it runs from a scratch tree laid out that way. It takes its legend labels and colours from
    the BPB script of ``bpb_state``.
    """
    script = f"experiments/scaling_law_sweeps/{UNCHEATABLE_SCRIPT}"
    with scratch_tree({script: script_state / UNCHEATABLE_SCRIPT, f"{PAPER_PLOTS}/{WANDB_CACHE}": wandb_cache}) as tree:
        stand_ins = [*_bpb_stand_ins([]), stub_module("fsspec", filesystem=no_network)]
        with marin_modules(stand_ins, [(f"{SWEEPS}.plot_olmixexact_bpb_by_size", bpb_state / BPB_SCRIPT)]):
            run_script(tree / script, argv)
        for figure in (tree / PAPER_PLOTS).iterdir():
            if figure.suffix in (".pdf", ".png"):
                shutil.move(figure, out_dir / figure.name)


def _bpb_stand_ins(records: Sequence[BpbRecord]):
    return [curation_plan_stand_in(), core_v2_stand_in(), paper_style_stand_in(), loader_stand_in(records)]
