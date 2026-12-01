# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 5 and appendix numbers: the MMLU rollup snapshot and the AdamH recipe."""

import gzip

from generative_curation.pretraining.adamh import recipe
from generative_curation.pretraining.domain_bars import rollup_asof, write_rollup

LISTED = "2026-09-20T00:00:00.000000+00:00"


def _listing(run: str, created: str, soft: str = "", name: str = "results.json") -> list[str]:
    return [
        "marin-us-east5",
        f"metadata/mmlu_target_models/5shot/{run}/{name}",
        "1",
        "1",
        "1",
        created,
        "",
        "",
        "",
        soft,
    ]


def test_the_rollup_snapshot_keeps_runs_whose_results_existed_at_the_cutoff():
    rollup = [["run", "task", "clp", "acc"], ["a", "t", "-1", "0.5"], ["b", "t", "-2", "0.4"], ["c", "t", "-3", "0.3"]]
    listing = [
        _listing("a", "2026-09-27T00:00:00.000000+00:00"),
        _listing("a", LISTED),  # an earlier copy in another region counts
        _listing("b", "2026-09-27T00:00:00.000000+00:00"),
        _listing("b", LISTED, soft="soft"),  # soft-deleted copies do not
        _listing("c", LISTED, name="provenance.json"),
    ]
    assert list(rollup_asof(rollup, listing, "2026-09-26T10:50:00Z")) == [rollup[0], rollup[1]]


def test_frozen_rollups_are_reproducible_bytes(tmp_path):
    rows = [["run", "task", "clp", "acc"], ["a", "mmlu_sl_verb_5shot", "-4.7", "0.25"]]
    write_rollup(rows, tmp_path / "one.csv.gz")
    write_rollup(rows, tmp_path / "two.csv.gz")
    assert (tmp_path / "one.csv.gz").read_bytes() == (tmp_path / "two.csv.gz").read_bytes()
    assert (
        gzip.decompress((tmp_path / "one.csv.gz").read_bytes()) == b"run,task,clp,acc\na,mmlu_sl_verb_5shot,-4.7,0.25\n"
    )


def test_the_adamh_recipe_is_read_from_the_as_run_heuristic():
    assert recipe() == {
        "lr_base": 0.0063,
        "lr_token_exponent": 0.3,
        "adam_lr_base": 0.000656,
        "epsilon_base": 1.85e-08,
        "beta2_base": 0.9999,
        "min_beta2": 0.9,
        "max_beta2": 0.9999,
        "beta1": 0.9,
        "reference_batch_size": 64,
        "steps_per_run_log2": 16.0,
        "max_grad_norm": 0.1,
        "warmup_percent": 10.0,
        "decay_percent": 20.0,
        "min_lr_ratio": 0.0,
        "z_loss_weight": 1e-07,
        "max_learning_rate": 0.01,
    }
