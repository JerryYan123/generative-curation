# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The shared claim helpers: as-run source readers, vendored pins, and best-observed BPB comparisons."""

from pathlib import Path

import pytest

from generative_curation.claims import asrun
from generative_curation.claims.bpb import (
    FIGURE_ARMS,
    Arm,
    Run,
    best,
    best_reductions,
    lowest_count,
    olmix_runs,
    reduction_percent,
    uncheatable_runs,
)
from generative_curation.provenance import verify_vendored

REPO = Path(__file__).parent.parent
SEC5 = REPO / "sections" / "sec5_pretraining" / "cache"

SOURCE = """
import argparse

POOL = [
    Pattern("a.com", "host"),
    Pattern("b.org", "domain"),
]
OTHER = [Pattern("c.net", "host")]

def build(args):
    run(num_perms=286, num_bands=args.bands)
    meta = {"threshold": 0.75, "name": "x"}
    parser = argparse.ArgumentParser()
    parser.add_argument("--ngram", type=int, default=15)
    parser.add_argument("--flag", action="store_true")
"""


@pytest.fixture
def source(tmp_path) -> Path:
    path = tmp_path / "experiment.py"
    path.write_text(SOURCE)
    return path


def test_readers_return_the_literals_written_in_the_source(source):
    assert asrun.keyword_literals(source, "num_perms") == [286]
    assert asrun.keyword_literals(source, "num_bands") == []  # computed at run time, not a setting
    assert asrun.dict_literals(source, "threshold") == [0.75]
    assert asrun.argparse_default(source, "--ngram") == 15
    assert sorted(asrun.constructor_args(source, "Pattern")) == [
        ("a.com", "host"),
        ("b.org", "domain"),
        ("c.net", "host"),
    ]
    assert asrun.constructor_args(source, "Pattern", within="POOL") == [("a.com", "host"), ("b.org", "domain")]


def test_an_argument_without_a_default_is_an_error(source):
    with pytest.raises(ValueError):
        asrun.argparse_default(source, "--flag")
    with pytest.raises(KeyError):
        asrun.argparse_default(source, "--missing")


def test_vendored_sources_are_byte_copies_of_their_pins():
    assert asrun.VENDORED
    assert verify_vendored(REPO, asrun.VENDORED) == []
    assert asrun.source("flop_calculator.py").name == "flop_calculator.py"


def _run(arm: Arm, dim: int, budget: float, bpb: float) -> Run:
    return Run(arm=arm, dim=dim, budget=budget, tokens=budget / 1e9, bpb=bpb)


RUNS = (
    _run(Arm.DCLM, 512, 1e18, 1.50),
    _run(Arm.DCLM, 512, 2e18, 1.40),
    _run(Arm.DCLM, 1536, 1e19, 1.20),
    _run(Arm.GC_LLM, 512, 1e18, 1.45),
    _run(Arm.GC_LLM, 512, 2e18, 1.26),
    _run(Arm.GC_LLM, 1536, 1e19, 1.08),
    _run(Arm.GC_CASCADE, 512, 1e18, 1.46),
    _run(Arm.GC_CASCADE, 512, 2e18, 1.20),
)


def test_best_observed_takes_the_minimum_over_budgets_per_size_or_overall():
    assert best(RUNS, Arm.DCLM, 512).budget == 2e18
    assert best(RUNS, Arm.DCLM).bpb == 1.20
    assert reduction_percent(1.25, 1.0) == 20.0
    assert best_reductions(RUNS, Arm.GC_LLM, (Arm.DCLM,), (512, 1536)) == pytest.approx([10.0, 10.0])


def test_lowest_count_compares_only_cells_the_arm_ran_against_a_rival():
    # Cells (512, 1e18): LLM lowest; (512, 2e18): cascade lowest; (1536, 1e19): no cascade run.
    assert lowest_count(RUNS, Arm.GC_CASCADE, (Arm.DCLM, Arm.GC_LLM, Arm.GC_CASCADE)) == (1, 2)


def test_the_figure_inputs_hold_the_points_the_figures_plot():
    olmix = [
        r
        for r in olmix_runs(SEC5 / "fig_main_results_nov3" / "olmix51_records_2026-11-03.json")
        if r.arm in FIGURE_ARMS
    ]
    unch = uncheatable_runs(SEC5 / "paper_snapshot" / "wandb" / "uncheatable_cache_asof_2026-09-25T082305Z.json")
    assert len(olmix) == 127  # fig:main-results, Nov-3
    assert len([r for r in unch if r.arm in FIGURE_ARMS]) == 118  # fig:main-results-uncheatable, as printed
