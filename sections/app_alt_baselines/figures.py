# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Appendix figures of the alternative-baseline reproduction: the released baselines filtered to the pool.

Each runs the command that drew the paper's file on 2026-11-30, from the rerun's as-run tree, on the numbers it drew:

* ``fig:alt-baselines-olmix``: ``plot_olmixexact_bpb_by_size --methods <5 arms> --output-dir
  scratch/plots/alt_baselines --suffix _released_baselines`` (15:54:45Z), on the olmo_bpb records its loader returned
  then.
* ``fig:alt-baselines-uncheatable``: ``.cache/gc_rerun/plot_fig11_rerun.py --suffix _released_baselines --arms
  <5 arms>`` (15:54:45Z), on the training completion records it cached for those arms.
* ``fig:alt-baselines-natural``: ``.cache/gc_rerun/alt_baselines.py`` (15:53:53Z), on its snapshots and those of
  ``natural_mix_rerun.py``. It prints the appendix's comparisons first and writes the rows it plots; both are kept
  (``alt_baselines_report.txt``, ``alt_baselines_natural_olmix51_merged.csv``).

The author copied each render into the paper under a new name; the outputs carry the paper's names.
"""

from pathlib import Path

from generative_curation.natural_alt.rerun import ALT_DRIVER, BPB_SCRIPT, UNCHEATABLE_DRIVER, run_driver
from generative_curation.pretraining.olmo_bpb import load_records

CACHE = Path(__file__).parent / "cache"
NATURAL_CACHE = Path(__file__).parent.parent / "app_natural_mix" / "cache" / "natural_mix_rerun"
ARM = "_10k_mix_olmixexact_lambda0p01"
ARMS = tuple(f"{m}{ARM}" for m in ("dclm", "nemotron_full", "resiliparse_c075", "gc_llm_c075", "gc_cascade_c075"))
SUFFIX = "_released_baselines"
# Output and snapshot directories of the drivers in the Marin checkout.
ALT_OUT = "scratch/plots/alt_baselines"
NATURAL_OUT = "scratch/plots/natural_mix_rerun"
PAPER_PLOTS = "scratch/plots/olmo_bpb_10k/paper"
OLMIX_RECORDS = CACHE / "olmix_records" / "alt_olmix51_records_asof_2026-11-30T155445Z.json"
# plot_fig11_rerun's record cache for these arms, as it wrote it beside its shared cache at 15:55:14Z; staged as the
# shared cache, it holds every arm requested, so the driver reads it without a GCS pull.
UNCHEATABLE_RECORDS = CACHE / "olmo_bpb_10k_paper" / f"uncheatable_gcs_records_rerun{SUFFIX}.json"
ALT_SNAPSHOTS = ("released_natural_olmix51.csv", "released_mix_olmix51.csv", "released_mix_uncheatable.json")
NATURAL_SNAPSHOTS = ("natural_olmix51_points_rerun.csv", "mix_olmix51_points_rerun.csv", "mix_uncheatable_rerun.json")
REPORT = "alt_baselines_report.txt"
# The rows the natural figure plots, which the driver writes before drawing.
MERGED = "alt_baselines_natural_olmix51_merged.csv"


def alt_baselines_olmix(out_dir: Path) -> None:
    argv = ["--methods", *ARMS, "--output-dir", ALT_OUT, "--suffix", SUFFIX]
    produced = f"{ALT_OUT}/olmixexact_olmix51_bpb_by_size{SUFFIX}.pdf"
    outputs = {produced: "alt_baselines_olmix51_bpb_by_size.pdf"}
    run_driver(BPB_SCRIPT, argv, {}, outputs, out_dir, records=load_records(OLMIX_RECORDS))


def alt_baselines_uncheatable(out_dir: Path) -> None:
    snapshots = {f"{PAPER_PLOTS}/uncheatable_gcs_records_rerun.json": UNCHEATABLE_RECORDS}
    produced = f"{PAPER_PLOTS}/olmixexact_uncheatable_macro_bpb_by_size{SUFFIX}.pdf"
    outputs = {produced: "alt_baselines_uncheatable_bpb_by_size.pdf"}
    run_driver(UNCHEATABLE_DRIVER, ["--suffix", SUFFIX, "--arms", *ARMS], snapshots, outputs, out_dir)


def alt_baselines_natural(out_dir: Path) -> None:
    snapshots = {f"{ALT_OUT}/{name}": CACHE / "alt_baselines" / name for name in ALT_SNAPSHOTS}
    snapshots |= {f"{NATURAL_OUT}/{name}": NATURAL_CACHE / name for name in NATURAL_SNAPSHOTS}
    outputs = {
        f"{ALT_OUT}/natural_olmix51_bpb_by_size.pdf": "alt_baselines_natural_olmix51_bpb_by_size.pdf",
        f"{ALT_OUT}/natural_olmix51_merged.csv": MERGED,
    }
    report = run_driver(ALT_DRIVER, [], snapshots, outputs, out_dir)
    (out_dir.resolve() / REPORT).write_text(report)
