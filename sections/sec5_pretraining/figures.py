# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 5 figures, and the appendix figures drawn from the same pretraining runs.

Each runs the as-run Marin script (vendored under ``generative_curation/pretraining/vendored``) in the source
state that drew the paper's file, on inputs frozen as of the render time:

* ``fig:main-results``: the 2026-11-01 working-tree script, whose defaults are the paper's flags, on the
  Olmix-51 records of the 2026-11-03 GCS scan.
* ``fig:main-results-uncheatable``: the 2026-09-25 transcript replay on the W&B snapshot of 09-25 08:23Z.
* ``fig:domain-comparison-1b`` / ``-157``: the as-run bar script on the MMLU rollup as of each render.
* ``fig:single_spec``: the as-paper script of 2026-09-26 on the Olmix-51 results that existed at 09:59:54Z.
"""

import shutil
import tempfile
from pathlib import Path

from generative_curation.pretraining.by_size import (
    INFERRED_20260926,
    REPLAY_20260925,
    TAG_STATE,
    WORKTREE_20261101,
    render_olmix51,
    render_uncheatable,
)
from generative_curation.pretraining.domain_bars import render_domain_bars
from generative_curation.pretraining.olmo_bpb import load_records, snapshot_records

CACHE = Path(__file__).parent / "cache"
ARM = "_mix_olmixexact_lambda0p01"
DCLM, NEMOTRON, RESILIPARSE = f"dclm_10k{ARM}", f"nemotron_full_10k{ARM}", f"resiliparse_10k{ARM}"
GC_LLM, GC_CASCADE, SINGLE_SPEC = f"lpv11_10k{ARM}", f"lpv11_fastpipe_v2_10k{ARM}", f"high_quality_10k{ARM}"
PAPER_DIMS = ("--dims", "512", "1536", "2432")
PAPER_LABELS = ("--relabel", f"{GC_LLM}=GC LLM", f"{GC_CASCADE}=GC Cascade")
# Render command of the Sep-25 Figures 4 and 7 (transcript 4dc222d4, 2026-09-25 09:06:53Z); Fig 7 has no --legend-ncol.
UNCHEATABLE_ARGS = (
    "--methods", DCLM, NEMOTRON, RESILIPARSE, GC_LLM, GC_CASCADE, *PAPER_LABELS,
    *PAPER_DIMS, "--legend-size", "22", "--fig-height", "5.6", "--suffix", "_5arm",
)  # fmt: skip
NOV3_RECORDS = CACHE / "fig_main_results_nov3" / "olmix51_records_2026-11-03.json"
UNCHEATABLE_SEP25 = CACHE / "paper_snapshot" / "wandb" / "uncheatable_cache_asof_2026-09-25T082305Z.json"
UNCHEATABLE_NOV02 = CACHE / "wandb" / "uncheatable_cache_2026-11-02.json"
ROLLUP_1B = CACHE / "mmlu" / "rollup_asof_2026-11-02T0256Z.csv.gz"
ROLLUP_157M = CACHE / "mmlu" / "rollup_asof_2026-09-26T1050Z.csv.gz"
SINGLE_SPEC_CUTOFF = "2026-09-26T09:59:54Z"
# The paper-time copy of this cell's training summary was overwritten on 2026-09-27 by a rerun of the same
# configuration. Its eval scored the checkpoint of the rescue run "-h6f" (step 35638), whose summary carries
# the same tokens, parameters and step count as the rewritten copy; the W&B snapshot pins the same run.
RESCUED_CELL = f"curation-{GC_LLM}-expFM_natural-9e+20-d1536-L16-B1024"
RESCUE_RUNS = {RESCUED_CELL: f"{RESCUED_CELL}-h6f"}


def main_results(out_dir: Path) -> None:
    render_olmix51(WORKTREE_20261101, load_records(NOV3_RECORDS), ["--output-dir", str(out_dir)])


def main_results_uncheatable(out_dir: Path) -> None:
    render_uncheatable(REPLAY_20260925, REPLAY_20260925, UNCHEATABLE_SEP25, UNCHEATABLE_ARGS, out_dir)


def main_results_uncheatable_refreshed(out_dir: Path) -> None:
    """The 2026-11-02 refresh (as-run tag script, W&B cache of 11-02 17:03 PST); the paper prints the Sep-25 file."""
    render_uncheatable(TAG_STATE, WORKTREE_20261101, UNCHEATABLE_NOV02, UNCHEATABLE_ARGS, out_dir)


def domain_comparison_1b(out_dir: Path) -> None:
    _domain_bars(ROLLUP_1B, "domain_comparison_bars_1b", out_dir)


def domain_comparison_157(out_dir: Path) -> None:
    _domain_bars(ROLLUP_157M, "domain_comparison_bars_157m", out_dir)


def single_spec(out_dir: Path) -> None:
    methods = (GC_LLM, GC_CASCADE, SINGLE_SPEC)
    records = snapshot_records(CACHE, "paper_snapshot", SINGLE_SPEC_CUTOFF, methods, RESCUE_RUNS)
    argv = [
        "--methods", *methods, *PAPER_LABELS, f"{SINGLE_SPEC}=Single-Spec (High Quality)",
        "--recolor", f"{SINGLE_SPEC}=#d62728", *PAPER_DIMS, "--suffix", "_singlespec", "--output-dir", str(out_dir),
    ]  # fmt: skip
    render_olmix51(INFERRED_20260926, records, argv)


def _domain_bars(rollup: Path, stem: str, out_dir: Path) -> None:
    """The split layout draws both model sizes; keep the one this figure prints."""
    with tempfile.TemporaryDirectory() as scratch:
        render_domain_bars(rollup, Path(scratch))
        for suffix in (".pdf", ".png"):
            shutil.move(Path(scratch) / f"{stem}{suffix}", out_dir / f"{stem}{suffix}")
