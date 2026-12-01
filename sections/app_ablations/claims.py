# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of App J (data curation ablations): filtering and extraction, each varied with the other held fixed.

The contrasts are ``generative_curation.pretraining.filter_extract``'s (the matched-cell means of
``cache/scripts/analyze.py``) on the Olmix-51 records the two ablation figures plot. The arms keep the earlier
deduplication, as the figures do: No-Filter is Resiliparse (``R``), the LLM Filter arm re-extracts GC-LLM's
documents with the Cascade Extractor (``F``), the Cascade Filter arm is GC-Cascade (``C``), and the LLM Extractor
arm is GC-LLM (``L``). Pool sizes come from the as-run curation plan; the filter agreement is §4's (claim C04).
"""

import functools
import json
from pathlib import Path

import numpy as np

from generative_curation.harness import load_entry
from generative_curation.pretraining.filter_extract import SIZES, contrasts, corpus_tokens, matched_cells
from generative_curation.registry import EntryRef

HERE = Path(__file__).parent
REPO = HERE.parents[1]
RECORDS = HERE / "cache" / "records" / "olmix51_records_2026-11-03.json"  # fig:filter-ablation, fig:extractor-ablation
METRIC = "olmix51_bpb"
AGREEMENT = EntryRef("sections/sec4_gc_cascade/claims.py", "c04")
LARGE = (1536, 2432)
PERCENT = 100


@functools.cache
def _cells() -> dict:
    return matched_cells(json.loads(RECORDS.read_text()), METRIC)


def _deltas(source: str, target: str, dims) -> np.ndarray:
    """``source`` minus ``target`` BPB over the cells both ran at ``dims`` (positive: ``target`` is lower)."""
    return np.array(
        [
            arms[source] - arms[target]
            for (d, _), arms in sorted(_cells().items())
            if d in dims and source in arms and target in arms
        ]
    )


def c86() -> dict[str, float]:
    olmix = contrasts(json.loads(RECORDS.read_text()), METRIC)
    at_2p9b = [(arms["L"], arms["F"]) for (d, _), arms in _cells().items() if d == 2432 and "L" in arms and "F" in arms]
    tokens = corpus_tokens()
    return {
        "sizes": len(SIZES),
        "agreement_pct": load_entry(REPO, AGREEMENT)()["agreement_pct"],
        "extractor_gain_2p9b": olmix["llm_extraction:2.9B"],
        "extractor_gain_2p9b_pct": PERCENT * float(np.mean([(llm - fork) / llm for llm, fork in at_2p9b])),
        "extractor_wins_2p9b": int((_deltas("L", "F", (2432,)) > 0).sum()),
        "budgets_2p9b": len(at_2p9b),
        "filters_beat_no_filter_everywhere": sum(bool((_deltas("R", arm, SIZES) > 0).all()) for arm in ("F", "C")),
        "no_filter_token_ratio": tokens["R"] / max(tokens["F"], tokens["C"]),
        "cascade_filter_lead": olmix["llm_filter:all"],
        "extractor_wins_large_sizes": sum(bool((_deltas("L", "F", (dim,)) > 0).all()) for dim in LARGE),
        "fork_fewer_tokens_pct": PERCENT * (1 - tokens["F"] / tokens["L"]),
    }
