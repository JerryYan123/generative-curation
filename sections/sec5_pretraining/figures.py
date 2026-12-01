# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 5 figures, and the appendix figures drawn from the same pretraining runs.

All five were drawn for the c075 rerun, with the as-run scripts of Marin 54891ca34f (vendored under
``generative_curation/pretraining/vendored/rerun_20261201``), on inputs frozen as of each render:

* ``fig:main-results``: ``plot_olmixexact_bpb_by_size`` (2026-11-28 05:13Z) on the records the as-run loader
  returned for the six arms then.
* ``fig:main-results-uncheatable``: ``plot_fig11_rerun`` (2026-11-30 15:49Z) on the completion-record points it
  plotted.
* ``fig:single_spec``: ``plot_olmixexact_bpb_by_size`` (2026-11-30 15:49Z) on the loader's records then.
* ``fig:domain-comparison-1b`` / ``-157``: ``plot_mmlu_bars_rerun`` (2026-11-30 15:57Z) on the MMLU rollup it
  read. It draws two variants of each size; the paper prints ``common`` (best over the budgets every arm has).

Each script writes under its as-run suffix; the entry renames the files to the paper's names.
"""

import shutil
import tempfile
from pathlib import Path

from generative_curation.pretraining.by_size import (
    RERUN_20261201,
    RERUN_CURATION_PLAN,
    render_olmix51,
    render_uncheatable_rerun,
)
from generative_curation.pretraining.domain_bars import render_domain_bars_rerun
from generative_curation.pretraining.olmo_bpb import load_records

CACHE = Path(__file__).parent / "cache"
RERUN = CACHE / "rerun_dec1"
ARM = "_10k_mix_olmixexact_lambda0p01"
# The rerun's arms: baseline reproductions on the same WARCs, and the corpora with the shipped c075 dedup.
DCLM_REPRO, NEMOTRON_REPRO, NEMOTRON_REPRO_ORG = (
    f"dclm_repro{ARM}",
    f"nemotron_repro_full{ARM}",
    f"nemotron_repro_org{ARM}",
)
RESILIPARSE_C075, GC_LLM_C075, GC_CASCADE_C075 = f"resiliparse_c075{ARM}", f"gc_llm_c075{ARM}", f"gc_cascade_c075{ARM}"
HIGH_QUALITY = f"high_quality{ARM}"
MAIN_ARMS = (DCLM_REPRO, RESILIPARSE_C075, NEMOTRON_REPRO, NEMOTRON_REPRO_ORG, GC_LLM_C075, GC_CASCADE_C075)
RERUN_LABELS = ("--relabel", f"{DCLM_REPRO}=DCLM", f"{NEMOTRON_REPRO_ORG}=Nemotron-CC (org)")
RERUN_COLORS = ("--recolor", f"{NEMOTRON_REPRO_ORG}=#fdae6b")
# The render commands, as run (transcript of the rerun session).
MAIN_RESULTS_ARGS = ("--methods", *MAIN_ARMS, *RERUN_LABELS, *RERUN_COLORS, "--suffix", "_rerun_20261128_final")
UNCHEATABLE_ARGS = ("--suffix", "_rerun_final", "--arms", *MAIN_ARMS, *RERUN_LABELS, *RERUN_COLORS)
SINGLE_SPEC_ARGS = (
    "--methods", GC_LLM_C075, GC_CASCADE_C075, HIGH_QUALITY, "--relabel", f"{HIGH_QUALITY}=Single-Spec (High Quality)",
    "--recolor", f"{HIGH_QUALITY}=#d62728", "--suffix", "_singlespec_rerun",
)  # fmt: skip
MAIN_RECORDS = RERUN / "olmix51_records_asof_2026-11-28T051329Z.json"
SINGLE_SPEC_RECORDS = RERUN / "olmix51_records_asof_2026-11-30T154939Z.json"
UNCHEATABLE_RECORDS = RERUN / "uncheatable_gcs_records_rerun_rerun_final.json"
MMLU_ROLLUP = RERUN / "mmlu_rollup_asof_2026-11-30T155738Z.csv.gz"
COMMON = "common"  # the bar variant the paper prints

# Read by claims.py (C65, the Nov-3 Single-Spec claim) until the claims are re-pinned: the Nov-3 arms and the
# 2026-09-26 snapshot cutoff of the earlier single_spec render. The paper-time copy of the rescued cell's training
# summary was overwritten on 2026-09-27 by a rerun of the same configuration; its eval scored the checkpoint of
# the rescue run "-h6f" (step 35638), whose summary carries the same tokens, parameters and step count.
GC_LLM, GC_CASCADE, SINGLE_SPEC = f"lpv11{ARM}", f"lpv11_fastpipe_v2{ARM}", HIGH_QUALITY
SINGLE_SPEC_CUTOFF = "2026-09-26T09:59:54Z"
RESCUED_CELL = f"curation-{GC_LLM}-expFM_natural-9e+20-d1536-L16-B1024"
RESCUE_RUNS = {RESCUED_CELL: f"{RESCUED_CELL}-h6f"}


def main_results(out_dir: Path) -> None:
    argv = [*MAIN_RESULTS_ARGS, "--output-dir", str(out_dir)]
    render_olmix51(RERUN_20261201, load_records(MAIN_RECORDS), argv, RERUN_CURATION_PLAN)
    _rename(out_dir, "olmixexact_olmix51_bpb_by_size_rerun_20261128_final", "olmixexact_olmix51_bpb_by_size_5arm")


def main_results_uncheatable(out_dir: Path) -> None:
    render_uncheatable_rerun(UNCHEATABLE_RECORDS, UNCHEATABLE_ARGS, out_dir)
    _rename(
        out_dir,
        "olmixexact_uncheatable_macro_bpb_by_size_rerun_final",
        "olmixexact_uncheatable_macro_bpb_by_size_5arm",
    )


def single_spec(out_dir: Path) -> None:
    argv = [*SINGLE_SPEC_ARGS, "--output-dir", str(out_dir)]
    render_olmix51(RERUN_20261201, load_records(SINGLE_SPEC_RECORDS), argv, RERUN_CURATION_PLAN)
    _rename(out_dir, "olmixexact_olmix51_bpb_by_size_singlespec_rerun", "olmixexact_olmix51_bpb_by_size_singlespec")


def domain_comparison_1b(out_dir: Path) -> None:
    _domain_bars("domain_comparison_bars_1b", out_dir)


def domain_comparison_157(out_dir: Path) -> None:
    _domain_bars("domain_comparison_bars_157m", out_dir)


def _domain_bars(stem: str, out_dir: Path) -> None:
    """The wrapper draws both model sizes in both variants; keep the common-budget one of this figure's size."""
    with tempfile.TemporaryDirectory() as scratch:
        render_domain_bars_rerun(MMLU_ROLLUP, Path(scratch))
        for suffix in (".pdf", ".png"):
            shutil.move(Path(scratch) / COMMON / f"{stem}{suffix}", out_dir / f"{stem}{suffix}")


def _rename(out_dir: Path, drawn: str, paper: str) -> None:
    """The script's output under its as-run suffix, renamed to the paper's file name."""
    for suffix in (".pdf", ".png"):
        (out_dir / f"{drawn}{suffix}").replace(out_dir / f"{paper}{suffix}")
