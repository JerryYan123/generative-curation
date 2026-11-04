# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Behavior of the sec3_gc_llm and app_domain_cpt entries beyond what ``gencur verify`` checks byte for byte."""

import dataclasses
import importlib.util
import sys
from pathlib import Path

import pytest

from generative_curation.curator import asrun

REPO_ROOT = Path(__file__).parent.parent


def _section_module(path: str):
    spec = importlib.util.spec_from_file_location(
        "test_section_" + path.replace("/", "_").removesuffix(".py"), REPO_ROOT / path
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


TABLES = _section_module("sections/sec3_gc_llm/tables.py")
TEXT = _section_module("sections/sec3_gc_llm/text.py")
DOMAIN = _section_module("sections/app_domain_cpt/tables.py")
DOMAIN_SPECS = _section_module("sections/app_domain_cpt/specs.py")
GUARDRAILS = (REPO_ROOT / "sections/sec3_gc_llm/vendored/guardrails.tex").read_text()


def test_fill_template_requires_one_placeholder_per_part():
    assert TEXT.fill_template("a\n%%GENCUR:x%%\nb", {"x": r"\textbf{1}"}) == "a\n\\textbf{1}\nb"
    with pytest.raises(ValueError):
        TEXT.fill_template("%%GENCUR:x%%", {"x": "1", "y": "2"})
    with pytest.raises(ValueError):
        TEXT.fill_template("%%GENCUR:x%% %%GENCUR:x%%", {"x": "1"})


def test_printed_spec_spells_four_glyphs_in_ascii_and_drops_the_final_newline():
    assert TEXT.printed_spec("a — b – c → d… é\n\n") == "a -- b - c -> d... é"


def test_guardrails_table_matches_the_as_run_guard_set():
    assert TABLES.guardrail_problems(GUARDRAILS) == []


def test_guardrail_check_catches_a_guard_switched_off_and_a_missing_row(monkeypatch):
    specs = asrun.module("pipeline_specs")
    monkeypatch.setattr(specs, "GUARDS_V1_1", dataclasses.replace(specs.GUARDS_V1_1, view_choice=False))
    problems = TABLES.guardrail_problems(GUARDRAILS.replace("\nRe-chunking & ", "\nRechunking & "))
    assert any("view_choice" in p for p in problems)
    assert any("no table row 'Re-chunking'" in p for p in problems)


def test_frozen_gcs_paths_map_into_the_cache_and_nowhere_else():
    fs = DOMAIN.FrozenGCS()
    summaries = "gs://marin-us-central1/metadata/math_sft_base_eval_results"
    assert DOMAIN.frozen_path(summaries) == DOMAIN.CACHE / "may_summaries" / "math_sft_base_eval_results"
    listed = fs.ls(summaries)
    assert listed and all(p.startswith("marin-us-central1/metadata/math_sft_base_eval_results/") for p in listed)
    assert fs.unstrip_protocol(listed[0]).startswith("gs://")
    with pytest.raises(FileNotFoundError, match="outside the frozen cache"):
        DOMAIN.frozen_path("gs://marin-eu-west4/eval_baselines/x")


def test_ray_era_14b_gains_are_differences_of_rounded_scores():
    assert f"{DOMAIN.gain(77.439, 54.268, DOMAIN.Delta.RAW):.1f}" == "23.2"
    assert f"{DOMAIN.gain(77.439, 54.268, DOMAIN.Delta.ROUNDED):.1f}" == "23.1"


def test_shipped_domain_specs_equal_their_as_run_constants(tmp_path):
    DOMAIN_SPECS.domain_specs(tmp_path)
    for name in DOMAIN_SPECS.DOMAIN_SPECS:
        assert (tmp_path / name).read_bytes() == (DOMAIN_SPECS.SHIPPED / name).read_bytes()
