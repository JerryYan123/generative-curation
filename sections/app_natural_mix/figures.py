# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Appendix figure ``fig:natural-mix``: Olmix-51 BPB of every corpus trained on its natural distribution.

The paper's file is the render of ``.cache/gc_rerun/natural_mix_rerun.py --refresh`` (2026-11-30 14:07:29Z), which
froze the Olmix-51 points and W&B Uncheatable rows into its two snapshots and drew both natural-mix figures with
``scratch/natural_mix_ablation/plot_natural.py``. Without ``--refresh`` the driver reads those snapshots, frozen
here, and draws the same figures; the paper prints the Olmix-51 one.
"""

from pathlib import Path

from generative_curation.natural_alt.rerun import NATURAL_DRIVER, run_driver

CACHE = Path(__file__).parent / "cache"
# The driver's snapshot and output directory in the Marin checkout, mirrored by cache/natural_mix_rerun/.
OUT = "scratch/plots/natural_mix_rerun"
SNAPSHOTS = ("natural_olmix51_points_rerun.csv", "natural_uncheatable_rerun.json")
FIGURE = "natural_olmix51_bpb_by_size.pdf"


def natural_mix(out_dir: Path) -> None:
    snapshots = {f"{OUT}/{name}": CACHE / "natural_mix_rerun" / name for name in SNAPSHOTS}
    run_driver(NATURAL_DRIVER, [], snapshots, {f"{OUT}/{FIGURE}": FIGURE}, out_dir)
