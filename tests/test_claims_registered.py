# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Every registered claim computes each value it prints from the frozen inputs, offline."""

import math
from pathlib import Path

import pytest

from generative_curation import harness
from generative_curation.claims.bpb import Arm
from generative_curation.harness import load_entry
from generative_curation.pretraining.asrun import SWEEPS, TAG, marin_modules, paper_style_stand_in
from generative_curation.pretraining.domain_bars import MMLU_LOADER, rollup_filesystem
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
    assert {f"C{i:02d}" for i in range(1, 72)} <= ids
    assert {f"R{i}" for i in range(1, 10)} | {f"I{i}" for i in range(1, 13)} <= ids


def test_domain_bars_are_the_bars_the_as_run_table_picks():
    """The claims' bar picker also keeps each bar's mixture generation; its heights must be the as-run table's."""
    rollup = REPO / "sections" / "sec5_pretraining" / "cache" / "mmlu" / "rollup_asof_2026-11-02T0256Z.csv.gz"
    vendored = [
        (f"{SWEEPS}.olmo_bpb.mmlu_olmes", TAG / "mmlu_olmes.py"),
        (f"{SWEEPS}.plot_domain_v2_mmlu", MMLU_LOADER),
        (f"{SWEEPS}.make_domain_comparison_table", TAG / "make_domain_comparison_table.py"),
    ]
    with marin_modules([paper_style_stand_in(), rollup_filesystem(rollup)], vendored) as modules:
        table = modules[f"{SWEEPS}.make_domain_comparison_table"].best_cells()
    bars = load_entry(REPO, EntryRef(SEC5, "domain_bars"))(rollup, 1536)
    expected = {(corpus, target): value for (corpus, target, dim), value in table.items() if dim == 1536}
    assert {key: value for key, (value, generation) in bars.items() if generation != "natural"} == expected
    assert {gen for (corpus, _), (_, gen) in bars.items() if corpus == f"{Arm.FINEWEB_EDU.value}_10k"} == {"natural"}


@pytest.mark.parametrize(
    ("figure", "constant"),
    [("fig:main-results", "OLMIX_RECORDS"), ("fig:main-results-uncheatable", "UNCHEATABLE_CACHE")],
)
def test_bpb_claims_read_the_inputs_the_figures_plot(figure, constant):
    """A re-pinned figure input must move the abstract and §5 range claims with it."""
    path = load_entry(REPO, EntryRef(SEC5, constant))
    assert path.relative_to(REPO).as_posix() in load_registry(REPO / "registry.yaml").get(figure).inputs
