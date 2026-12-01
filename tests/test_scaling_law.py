# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The budget-aware fit table."""

from pathlib import Path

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
