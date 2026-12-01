# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Every registered claim computes each value it prints from the frozen inputs, offline."""

import math
from pathlib import Path

import pytest

from generative_curation import harness
from generative_curation.claims.bpb import FIGURE_ARMS, Arm, olmix_runs, snapshot_olmix_runs
from generative_curation.harness import load_entry
from generative_curation.registry import EntryRef, load_claims, load_registry

REPO = Path(__file__).parent.parent
CLAIMS = load_claims(REPO / "claims.yaml")
SEC5 = "sections/sec5_pretraining/claims.py"


@pytest.mark.parametrize("claim", [c for c in CLAIMS.claims if c.entry is not None], ids=lambda c: c.id)
def test_entry_computes_every_value_it_prints(claim):
    with harness.offline():
        values = load_entry(REPO, claim.entry)()
    computed = {p.key for p in claim.printed if p.recorded is None}
    assert computed <= set(values), f"{claim.id} computes no value for {sorted(computed - set(values))}"
    assert all(math.isfinite(float(values[key])) for key in computed)


def test_claim_ids_are_the_paper_claims():
    ids = {c.id for c in CLAIMS.claims}
    assert {f"C{i:02d}" for i in range(1, 87)} <= ids
    # ReScraper: R4-R6 quoted sentences the final revision dropped (precision/recall trade, WebMainBench deletions,
    # the Table 2 footnote).
    assert {f"R{i}" for i in (1, 2, 3, 7, 8, 9)} <= ids
    assert not {"R4", "R5", "R6"} & ids


@pytest.mark.parametrize(
    ("figure", "constant"),
    [
        ("fig:main-results", "OLMIX_RECORDS"),
        ("fig:main-results-uncheatable", "UNCHEATABLE_CACHE"),
        ("fig:single_spec", "SINGLE_SPEC_RECORDS"),
        ("fig:domain-comparison-1b", "ROLLUP"),
    ],
)
def test_bpb_claims_read_the_inputs_the_figures_plot(figure, constant):
    """A re-pinned figure input must move the abstract and §5 claims with it."""
    path = load_entry(REPO, EntryRef(SEC5, constant))
    assert path.relative_to(REPO).as_posix() in load_registry(REPO / "registry.yaml").get(figure).inputs


def test_the_headline_snapshot_holds_the_figure_values_for_the_plotted_arms():
    """FineWeb's runs come from paper_numbers_rerun's snapshot; for the six plotted arms it equals fig:main-results."""
    figure = {(r.arm, r.dim, r.budget): r.bpb for r in olmix_runs(load_entry(REPO, EntryRef(SEC5, "OLMIX_RECORDS")))}
    snapshot = {
        (r.arm, r.dim, r.budget): r.bpb
        for r in snapshot_olmix_runs(load_entry(REPO, EntryRef(SEC5, "MIX_POINTS"))).values()
        if r.arm in FIGURE_ARMS
    }
    assert snapshot.keys() == figure.keys()
    assert max(abs(snapshot[k] - figure[k]) for k in figure) < 1e-6  # the snapshot prints 6 decimals
    assert len({k[0] for k in figure}) == len(FIGURE_ARMS) and Arm.FINEWEB not in {k[0] for k in figure}
