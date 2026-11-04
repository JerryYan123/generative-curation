# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Appendix figure ``fig:fx-curves``: Olmix-51 BPB of the five filter-by-extractor corpora.

The author's 2026-11-01 working-tree ``plot_olmixexact_bpb_by_size.py`` runs on the Olmix-51 records of the
2026-11-03 GCS scan, with the flags of the appendix README (``cache/scripts/README.md``), as its
``plot_from_snapshot.py`` ran it.
"""

from pathlib import Path

from generative_curation.pretraining.by_size import WORKTREE_20261101, render_olmix51
from generative_curation.pretraining.olmo_bpb import load_records

CACHE = Path(__file__).parent / "cache"
RECORDS = CACHE / "records" / "olmix51_records_2026-11-03.json"
ARM = "_mix_olmixexact_lambda0p01"
R, U, C, F, L = (
    f"{corpus}{ARM}"
    for corpus in (
        "resiliparse_10k",
        "lpv11_fastpipe_v2_upstreamrs_10k",
        "lpv11_fastpipe_v2_10k",
        "lpv11_forkrs_10k",
        "lpv11_10k",
    )
)
# The command in cache/scripts/README.md (render of 2026-11-03 01:23:25 PST).
PAPER_ARGS = (
    "--suffix", "_filter_extract_ablation", "--dims", "512", "1536", "2432",
    "--methods", R, C, U, F, L,
    "--relabel", f"{R}=Resiliparse (no filter)", f"{U}=Cascade filter + Resiliparse",
    f"{C}=GC-Cascade (cascade filter + our fork)", f"{F}=LLM filter + our fork",
    f"{L}=GC-LLM (LLM filter + LLM extraction)",
    "--recolor", f"{U}=#006d2c", f"{F}=#74c476",
    "--linestyle", f"{R}=:", f"{U}=:", f"{C}=-", f"{F}=-", f"{L}=--",
    "--marker", f"{R}=v", f"{U}=v", f"{C}=o", f"{F}=o", f"{L}=s",
    "--legend-ncol", "2", "--legend-size", "20", "--fig-height", "6.4",
)  # fmt: skip


def fx_curves(out_dir: Path) -> None:
    render_olmix51(WORKTREE_20261101, load_records(RECORDS), ["--output-dir", str(out_dir), *PAPER_ARGS])
