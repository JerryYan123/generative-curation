# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""BPB against tokens trained, one panel per model size, from the as-run Marin scripts.

Two scripts draw these figures: ``plot_olmixexact_bpb_by_size`` (Olmix 51-task BPB: ``fig:main-results``,
``fig:single_spec``) and ``plot_olmixexact_uncheatable_by_size`` (Uncheatable Eval BPB:
``fig:main-results-uncheatable``), the latter called by the rerun's ``plot_fig11_rerun`` wrapper in the Dec-1
paper. Each figure runs the scripts in the source state it was drawn with; the data come from frozen records or
a frozen cache instead of cloud storage or W&B.
"""

import shutil
from collections.abc import Sequence
from pathlib import Path

from generative_curation.pretraining.asrun import (
    CURATION_PLAN,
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
# Source states of the BPB script (see each directory's origin in the registry).
WORKTREE_20261101 = VENDORED / "worktree_20261101"  # author's working tree of 2026-11-01 23:41 PST
# Marin 54891ca34f, the c075 rerun's as-run snapshot: the Dec-1 BPB script, its curation plan and two wrappers.
RERUN_20261201 = VENDORED / "rerun_20261201"
RERUN_CURATION_PLAN = RERUN_20261201 / "curation_plan.py"
FIG11_SCRIPT = "plot_fig11_rerun.py"
GC_RERUN = ".cache/gc_rerun"  # where the rerun's wrappers lived in the author's Marin checkout
# plot_fig11_rerun's record cache (completion-record points), kept beside the figures.
GCS_RECORDS = "uncheatable_gcs_records_rerun.json"
# Where the Uncheatable script writes its figures (and the rerun wrapper its records), relative to its checkout.
PAPER_PLOTS = "scratch/plots/olmo_bpb_10k/paper"


def render_olmix51(
    script_state: Path, records: Sequence[BpbRecord], argv: Sequence[str], curation_plan: Path = CURATION_PLAN
) -> None:
    """Run ``plot_olmixexact_bpb_by_size`` of ``script_state`` with its record loader serving ``records``.

    The legend's pool sizes come from ``curation_plan`` (the tag's unless the state carries its own).
    """
    with marin_modules(_bpb_stand_ins(records, curation_plan)):
        run_script(script_state / BPB_SCRIPT, argv)


def render_uncheatable_rerun(records: Path, argv: Sequence[str], out_dir: Path) -> None:
    """Run the rerun's ``plot_fig11_rerun`` on frozen completion-record points.

    The wrapper keeps its points in ``uncheatable_gcs_records_rerun.json`` beside the figures and fetches only the
    arms that file lacks, which a frozen file never does. It then draws with the as-run Uncheatable script's
    ``main``, whose legend labels and colours come from the rerun BPB script and pool sizes from its curation plan.
    """
    wrapper = f"{GC_RERUN}/{FIG11_SCRIPT}"
    uncheatable = f"experiments/scaling_law_sweeps/{UNCHEATABLE_SCRIPT}"
    files = {
        wrapper: RERUN_20261201 / FIG11_SCRIPT,
        uncheatable: TAG / UNCHEATABLE_SCRIPT,
        f"{PAPER_PLOTS}/{GCS_RECORDS}": records,
    }
    with scratch_tree(files) as tree:
        stand_ins = [
            *_bpb_stand_ins([], RERUN_CURATION_PLAN),
            stub_module("fsspec", filesystem=no_network),
            stub_module(f"{SWEEPS}.launch_10k_natural", enumerate_10k_natural_plans=no_network),
        ]
        vendored = [
            (f"{SWEEPS}.plot_olmixexact_bpb_by_size", RERUN_20261201 / BPB_SCRIPT),
            (f"{SWEEPS}.plot_olmixexact_uncheatable_by_size", tree / uncheatable),
        ]
        with marin_modules(stand_ins, vendored):
            run_script(tree / wrapper, argv)
        for figure in (tree / PAPER_PLOTS).iterdir():
            if figure.suffix in (".pdf", ".png"):
                shutil.move(figure, out_dir / figure.name)


def _bpb_stand_ins(records: Sequence[BpbRecord], curation_plan: Path = CURATION_PLAN):
    return [curation_plan_stand_in(curation_plan), core_v2_stand_in(), paper_style_stand_in(), loader_stand_in(records)]
