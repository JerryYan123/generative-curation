# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 5 and appendix numbers: the MMLU rollup snapshot, the App I contrasts, the AdamH recipe, Figure 1's panel."""

import contextlib
import gzip
import io
import json
import re
import runpy
import sys
from pathlib import Path

import pytest

from generative_curation.pretraining.adamh import recipe
from generative_curation.pretraining.domain_bars import rollup_asof, write_rollup
from generative_curation.pretraining.filter_extract import contrasts, corpus_tokens
from generative_curation.pretraining.min_vs_corpus import panel_markers
from generative_curation.registry import load_registry

REPO = Path(__file__).parent.parent
FX = REPO / "sections" / "app_filter_vs_extraction" / "cache"
SUITES = {
    "olmix": (FX / "records" / "olmix51_records_2026-11-03.json", "olmix51_bpb"),
    "uncheatable": (FX / "records" / "uncheatable_records_2026-11-02_clean.json", "uncheatable_macro_bpb"),
}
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


def test_contrasts_are_mean_differences_over_matched_cells():
    arm = "_mix_olmixexact_lambda0p01"

    def record(corpus, dim, budget, bpb):
        return {"method": f"{corpus}{arm}", "hidden_dim": dim, "budget": budget, "bpb": {"m": bpb}}

    records = [
        record("resiliparse_10k", 512, "1e+17", 2.0),
        record("lpv11_fastpipe_v2_upstreamrs_10k", 512, "1e+17", 1.5),
        record("resiliparse_10k", 512, "3e+17", 1.0),
        record("lpv11_fastpipe_v2_upstreamrs_10k", 512, "3e+17", 1.25),
        record("resiliparse_10k", 1536, "1e+17", 1.0),
        record("lpv11_fastpipe_v2_upstreamrs_10k", 1536, "1e+17", 0.5),
        record("resiliparse_10k", 2432, "1e+17", 1.0),  # unmatched
        record("lpv11_fastpipe_v2_upstreamrs_10k", 1024, "1e+17", 0.5),  # not a paper size
    ]
    values = contrasts(records, "m")
    assert {k: values[f"filter:{k}"] for k in ("157M", "998M", "all", "wins", "cells")} == {
        "157M": 0.125,
        "998M": 0.5,
        "all": 0.25,
        "wins": 2,
        "cells": 3,
    }


def _analyze_output(records: Path, metric: str) -> str:
    """The as-paper analyze.py's report on the frozen records, as it printed it."""
    out = io.StringIO()
    argv = sys.argv
    sys.argv = ["analyze.py", str(records), metric, "512,1536,2432"]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(FX / "scripts" / "analyze.py"), run_name="__main__")
    finally:
        sys.argv = argv
    return out.getvalue()


@pytest.mark.parametrize("suite", sorted(SUITES))
def test_the_generator_reproduces_analyze_py_at_its_printed_precision(suite):
    records, metric = SUITES[suite]
    values = contrasts(json.loads(records.read_text()), metric)
    report = _analyze_output(records, metric)
    rows = {"R-U": "filter", "U-C": "extractor", "L-F": "llm_extraction", "F-C": "llm_filter"}
    rows |= {"R-C": "resiliparse_to_cascade", "L-C": "llm_to_cascade"}
    pairs = re.findall(r": (\w-\w) n=(\d+) mean=([+-]\d\.\d{4}) .*? better (\d+)/\d+", report)
    assert {p[0] for p in pairs} >= set(rows)
    for pair, n, mean, wins in pairs:
        if pair in rows:
            row = rows[pair]
            assert (f"{values[f'{row}:all']:+.4f}", values[f"{row}:wins"], values[f"{row}:cells"]) == (
                mean,
                int(wins),
                int(n),
            )


def test_the_registry_carries_exactly_the_cells_the_paper_prints():
    table = (FX / "reference" / "tab-fx-contrasts.tex").read_text()
    printed = []
    for line in table.splitlines():
        if "&" in line and "rowcolor" not in line:
            cells = line.replace(r"\phantom{+}", "").split("&")[2:]
            for cell in cells:
                for number, wins, cells_ in re.findall(r"([+-]?\d+\.\d+)|\((\d+)/(\d+)\)", cell):
                    printed += [number.lstrip("+")] if number else [wins, cells_]
    texts = [p.text for p in load_registry(REPO / "registry.yaml").get("tab:fx-contrasts").printed]
    olmix, uncheatable = [], []
    for row in range(6):
        olmix += printed[12 * row : 12 * row + 6]
        uncheatable += printed[12 * row + 6 : 12 * row + 12]
    assert texts == olmix + uncheatable


def test_fx_design_token_counts_are_the_plan_s_pool_sizes():
    assert {k: round(v, 1) for k, v in corpus_tokens().items()} == {
        "R": 340.0,
        "U": 84.2,
        "C": 91.7,
        "F": 94.4,
        "L": 111.3,
    }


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


def test_figure_1_panel_markers_are_each_arm_s_lowest_loss_up_to_2_9b():
    points = REPO / "sections" / "sec1_intro" / "cache" / "fig1b_panel" / "points_cache_uncheatable_macro_loss.json"
    markers = panel_markers(points)
    arm = "_10k_mix_olmixexact_lambda0p01"
    assert {m.removesuffix(arm): (t, round(v, 6)) for m, (t, v) in markers.items()} == {
        "dclm": (7_331_583_927, 2.636709),
        "nemotron_full": (10_130_086_896, 2.913716),
        "fineweb_cc": (28_004_233_781, 3.163607),
        "resiliparse": (339_971_302_028, 2.595732),
        "lpv11": (111_324_334_812, 2.556217),
        "lpv11_fastpipe_v2": (91_653_647_234, 2.404966),
    }
    with points.open() as fh:
        larger = [p for p in json.load(fh) if p["dim"] not in (512, 1536, 2432)]
    assert larger, "the cache also holds sizes the panel leaves out"
