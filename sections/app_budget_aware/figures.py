# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Budget-aware appendix figures: ``fig:scaling_pool_results`` and ``fig:winner_regions``.

Both run the as-paper Marin scripts (84077cbfd2) unmodified on frozen inputs: the 182 run summaries that
existed at the Figure 11 render (with the HQ 3e19 cell's final eval from its ``eval_metrics.jsonl``), and for
Figure 12 the gold CSV, the frozen V3 fit and the B=100 bootstrap (losslessly recompressed).
"""

from pathlib import Path

from generative_curation.scaling_law.option_b import render_winner_regions
from generative_curation.scaling_law.warc_scaling import render_scaling_pool

CACHE = Path(__file__).parent / "cache"
SUMMARIES = CACHE / "fig10" / "summaries_asof_2026-05-26T093310Z"
GOLD_CSV = CACHE / "fit" / "warc_scaling_streamlined.csv"
FIT_PARAMS = CACHE / "fit" / "fit_params_V3.json"
BOOTSTRAP = CACHE / "fit" / "optionB_bootstrap_B100.npz"


def scaling_pool_results(out_dir: Path) -> None:
    render_scaling_pool(SUMMARIES, out_dir)


def winner_regions(out_dir: Path) -> None:
    render_winner_regions(GOLD_CSV, FIT_PARAMS, BOOTSTRAP, out_dir)
