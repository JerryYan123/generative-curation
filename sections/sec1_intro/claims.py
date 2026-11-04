# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of the introduction (and the abstract and conclusion) about Atlantic-CC's size.

The measured corpus size comes from the Figure 1 panel script's corpus-size labels (``RELEASED_TOKENS``), the
script that drew the Nov-3 ``fig:headline-figure`` panel; the projected sizes are carried as data.
"""

from pathlib import Path

from generative_curation.claims.bpb import Arm
from generative_curation.pretraining.asrun import constant

REPO = Path(__file__).resolve().parents[2]
FIGURE_1 = REPO / "src/generative_curation/pretraining/vendored/worktree_20261029/plot_olmixexact_min_bpb_vs_corpus.py"
TRILLION = 1e12


def c06() -> dict[str, float]:
    return {"intro_tokens_t": constant(FIGURE_1, "RELEASED_TOKENS")[Arm.GC_CASCADE.method] / TRILLION}
