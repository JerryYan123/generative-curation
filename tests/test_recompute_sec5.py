# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path

import pytest

SECTION = Path(__file__).parent.parent / "sections" / "sec5_pretraining"
SPOTCHECK = SECTION / "cache" / "seed_spotcheck" / "seed_spotcheck_2026-11-05.json"


@pytest.fixture(scope="module")
def recompute():
    pytest.importorskip("fsspec")  # recompute.py reads its inputs through fsspec (the gcs extra)
    spec = importlib.util.spec_from_file_location("gencur_test_sec5_recompute", SECTION / "recompute.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cached_seed_spotcheck_is_the_summary_of_its_own_seeds(recompute):
    cached = json.loads(SPOTCHECK.read_text())
    cells = {}
    for key, cell in cached["cells"].items():
        seeds = {int(s): values for s, values in cell["seeds"].items()}
        assert recompute.cell_stats(cell["paper"], seeds) == cell["stats"]
        cells[key] = {**cell, "seeds": seeds}
    for key, gaps in cached["gaps_to_dclm"].items():
        arm, budget = key.rsplit(" ", 1)
        assert {m: recompute.gap_to_baseline(cells, arm, budget, m) for m in recompute.METRICS} == gaps


def test_seed_zero_reproduces_the_papers_dclm_runs_exactly():
    # The paper's DCLM runs used v4-8 in us-central2, like the spot-check; the other arms' runs did not. Seed 0
    # at 1e17 is the spike's run (not rerun), so only the reruns at 3e17 and 9e17 are checked here.
    cells = json.loads(SPOTCHECK.read_text())["cells"]
    for budget in ("3e+17", "9e+17"):
        cell = cells[f"DCLM {budget}"]
        assert cell["seeds"]["0"] == cell["paper"]
