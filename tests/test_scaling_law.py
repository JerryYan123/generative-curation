# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The budget-aware fit table, and the alternate Uncheatable figure frozen for a pending re-pin."""

import hashlib
from pathlib import Path

from generative_curation.harness import load_entry
from generative_curation.registry import EntryRef, RenderSpec
from generative_curation.render.env import paper_render
from generative_curation.scaling_law.option_b import fit_table

REPO = Path(__file__).parent.parent
FIT = REPO / "sections" / "app_budget_aware" / "cache" / "fit"


def test_r2_and_rmse_follow_from_the_frozen_fit_over_the_299_gold_runs():
    values = fit_table(FIT / "warc_scaling_streamlined.csv", FIT / "fit_params_V3.json")
    assert values["runs"] == 299
    assert values["rmse"] == 0.08499119420998262  # the fit cache's own manifest value
    assert {spec: round(values[f"R2/{spec}"], 5) for spec in ("low_quality", "med_quality", "high_quality")} == {
        "low_quality": 0.99387,
        "med_quality": 0.99179,
        "high_quality": 0.98301,
    }
    assert values["B/high_quality"] == 82.7502107614253


def test_the_2026_11_02_uncheatable_refresh_renders_its_frozen_file(tmp_path):
    render = load_entry(REPO, EntryRef("sections/sec5_pretraining/figures.py", "main_results_uncheatable_refreshed"))
    with paper_render(RenderSpec(1, "D:20261102170321-07'00'", None, False, ("DejaVu Sans",))):
        render(tmp_path)
    reference = (
        REPO / "sections/sec5_pretraining/cache/reference/olmixexact_uncheatable_macro_bpb_by_size_5arm_20261102.pdf"
    )
    produced = tmp_path / "olmixexact_uncheatable_macro_bpb_by_size_5arm.pdf"
    assert hashlib.md5(produced.read_bytes()).hexdigest() == hashlib.md5(reference.read_bytes()).hexdigest()
    assert hashlib.md5(reference.read_bytes()).hexdigest() == "46da1ab0251661d45cf871f56057badb"
