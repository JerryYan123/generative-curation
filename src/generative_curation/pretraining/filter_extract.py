# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The filter-versus-extraction appendix: its five corpora (``tab:fx-design``) and matched-cell contrasts
(``tab:fx-contrasts``).

A contrast compares two corpora over their matched cells, the (model size, compute budget) pairs at which
both have an evaluated model: the mean BPB difference ``from - to`` (positive when the change lowers BPB),
per model size and pooled, and the number of cells in which the change lowers BPB. This is the computation
of the appendix's ``analyze.py``, which printed four decimals; it is kept at full precision here.
"""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from generative_curation.pretraining.asrun import pool_tokens

ARM_SUFFIX = "_mix_olmixexact_lambda0p01"
# Corpus shorthand of analyze.py: (filter, extractor) of each arm.
ARMS = {
    "R": "resiliparse_10k",  # no filter, upstream Resiliparse
    "U": "lpv11_fastpipe_v2_upstreamrs_10k",  # cascade filter, upstream Resiliparse
    "C": "lpv11_fastpipe_v2_10k",  # cascade filter, our fork (GC-Cascade)
    "F": "lpv11_forkrs_10k",  # LLM filter, our fork
    "L": "lpv11_10k",  # LLM filter, LLM extraction (GC-LLM)
}
SIZES = {512: "157M", 1536: "998M", 2432: "2.9B"}
POOLED = "all"
WINS = "wins"
CELLS = "cells"


@dataclass(frozen=True)
class Contrast:
    """One table row: the change from corpus ``source`` to corpus ``target``."""

    key: str
    source: str
    target: str


# Table rows, in the paper's order.
CONTRASTS = (
    Contrast("filter", "R", "U"),  # no filter -> cascade filter (upstream Resiliparse held fixed)
    Contrast("extractor", "U", "C"),  # upstream Resiliparse -> our fork (cascade filter held fixed)
    Contrast("llm_extraction", "L", "F"),  # LLM extraction -> our fork (LLM filter held fixed)
    Contrast("llm_filter", "F", "C"),  # LLM filter -> cascade filter (our fork held fixed)
    Contrast("resiliparse_to_cascade", "R", "C"),  # both components change
    Contrast("llm_to_cascade", "L", "C"),  # both components change
)


def matched_cells(records: Iterable[Mapping], metric: str) -> dict[tuple[int, str], dict[str, float]]:
    """(hidden size, budget) -> {arm: BPB} for the five arms at the paper's three sizes."""
    arms = {f"{name}{ARM_SUFFIX}": short for short, name in ARMS.items()}
    cells: dict[tuple[int, str], dict[str, float]] = defaultdict(dict)
    for record in records:
        short = arms.get(record["method"])
        if short is None or metric not in record["bpb"] or record["hidden_dim"] not in SIZES:
            continue
        cells[(record["hidden_dim"], record["budget"])][short] = record["bpb"][metric]
    return cells


def contrasts(records: Iterable[Mapping], metric: str) -> dict[str, float]:
    """Each row's per-size and pooled mean difference, wins and matched-cell count, keyed ``row:column``.

    A row or size without matched cells is left out, as analyze.py leaves it out.
    """
    cells = matched_cells(records, metric)
    values: dict[str, float] = {}
    for row in CONTRASTS:
        keys = sorted(k for k, arms in cells.items() if row.source in arms and row.target in arms)
        if not keys:
            continue
        deltas = np.array([cells[k][row.source] - cells[k][row.target] for k in keys])
        for dim, size in SIZES.items():
            at_size = [delta for k, delta in zip(keys, deltas, strict=True) if k[0] == dim]
            if at_size:
                values[f"{row.key}:{size}"] = float(np.array(at_size).mean())
        values[f"{row.key}:{POOLED}"] = float(deltas.mean())
        values[f"{row.key}:{WINS}"] = int((deltas > 0).sum())
        values[f"{row.key}:{CELLS}"] = len(deltas)
    return values


def corpus_tokens() -> dict[str, float]:
    """Each arm's training-pool size in billions of tokens (``tab:fx-design``)."""
    tokens = pool_tokens()
    return {short: tokens[f"{name}{ARM_SUFFIX}"] / 1e9 for short, name in ARMS.items()}
