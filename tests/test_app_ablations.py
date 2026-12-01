# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Data Curation Ablations: matched-cell contrasts over the frozen Olmix-51 records of the ablation arms."""

import contextlib
import io
import json
import re
import runpy
import sys
from pathlib import Path

from generative_curation.pretraining.filter_extract import contrasts

CACHE = Path(__file__).resolve().parents[1] / "sections" / "app_ablations" / "cache"
RECORDS = CACHE / "records" / "olmix51_records_2026-11-03.json"
METRIC = "olmix51_bpb"


def test_contrasts_are_mean_differences_over_matched_cells():
    arm = "_mix_olmixexact_lambda0p01"

    def record(corpus, dim, budget, bpb):
        return {"method": f"{corpus}{arm}", "hidden_dim": dim, "budget": budget, "bpb": {"m": bpb}}

    records = [
        record("lpv11_forkrs_10k", 512, "1e+17", 2.0),
        record("lpv11_fastpipe_v2_10k", 512, "1e+17", 1.5),
        record("lpv11_forkrs_10k", 512, "3e+17", 1.0),
        record("lpv11_fastpipe_v2_10k", 512, "3e+17", 1.25),
        record("lpv11_forkrs_10k", 1536, "1e+17", 1.0),
        record("lpv11_fastpipe_v2_10k", 1536, "1e+17", 0.5),
        record("lpv11_forkrs_10k", 2432, "1e+17", 1.0),  # unmatched
        record("lpv11_fastpipe_v2_10k", 1024, "1e+17", 0.5),  # not a paper size
    ]
    values = contrasts(records, "m")
    assert {k: values[f"llm_filter:{k}"] for k in ("157M", "998M", "all", "wins", "cells")} == {
        "157M": 0.125,
        "998M": 0.5,
        "all": 0.25,
        "wins": 2,
        "cells": 3,
    }


def _analyze_output() -> str:
    """The as-run analyze.py's report on the frozen records, as it printed it."""
    out = io.StringIO()
    argv = sys.argv
    sys.argv = ["analyze.py", str(RECORDS), METRIC, "512,1536,2432"]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(CACHE / "scripts" / "analyze.py"), run_name="__main__")
    finally:
        sys.argv = argv
    return out.getvalue()


def test_the_generator_reproduces_analyze_py_at_its_printed_precision():
    values = contrasts(json.loads(RECORDS.read_text()), METRIC)
    # The figures' two comparisons: LLM filter -> cascade filter (F-C), LLM -> cascade extraction (L-F).
    rows = {"F-C": "llm_filter", "L-F": "llm_extraction", "R-C": "resiliparse_to_cascade"}
    pairs = re.findall(r": (\w-\w) n=(\d+) mean=([+-]\d\.\d{4}) .*? better (\d+)/\d+", _analyze_output())
    assert {p[0] for p in pairs} >= set(rows)
    for pair, n, mean, wins in pairs:
        if pair in rows:
            row = rows[pair]
            assert (f"{values[f'{row}:all']:+.4f}", values[f"{row}:wins"], values[f"{row}:cells"]) == (
                mean,
                int(wins),
                int(n),
            )
