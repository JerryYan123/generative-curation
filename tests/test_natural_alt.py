# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The natural-mix and alternative-baseline appendices: the rerun's drivers on their frozen snapshots."""

import csv
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path

import pytest

from generative_curation.harness import detect_host, render, verify
from generative_curation.natural_alt.rerun import NATURAL_DRIVER, pool_tokens, run_driver, static_constant
from generative_curation.registry import Status, load_registry

REPO = Path(__file__).parent.parent
NATURAL_CACHE = REPO / "sections" / "app_natural_mix" / "cache" / "natural_mix_rerun"
ALT_CACHE = REPO / "sections" / "app_alt_baselines" / "cache"
RECORDS = ALT_CACHE / "olmix_records" / "alt_olmix51_records_asof_2026-11-30T155445Z.json"
LISTING = ALT_CACHE / "olmix_records" / "alt_olmix51_gcs_listing.tsv"
RENDER_STARTED = datetime.fromisoformat("2026-11-30T15:54:45+00:00")
PLOTTED_DIMS = (512, 1536, 2432)
# sha256 of scratch/plots/alt_baselines/natural_olmix51_merged.csv as the author's 15:53:53Z run wrote it.
AUTHOR_MERGED_SHA256 = "a84b514bfc9f27dde1f72a6266faf5214deba196766f0d40bfff003523da2bec"

PLAN = """\
_D_OBS_DEFAULTS = {"cache-a": 10, "cache-b": 20, "cache-c": 30}
SUFFIX = "_x"
METHODS: dict = {
    "a": _method("a", "cache-a"),
    "b_mix": _grid_mix_method("b_mix", "cache-b", "b"),
    "custom": CurationMethod(name="custom", d_obs_tokens=5),
    "named": _method("named", SUFFIX),
    **{
        f"{grid}_mix_{arm}": _grid_mix_method(f"{grid}_mix_{arm}", base, grid, mixture_tag=f"_{arm}")
        for grid, base in (("c", "cache-c"), ("a2", "cache-a"))
        for arm in ("one", "two")
    },
    "c_mix_one": _method("c_mix_one", "cache-b"),
}
"""


def _section_module(path: str):
    spec = importlib.util.spec_from_file_location("test_natural_alt_" + Path(path).parent.name, REPO / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ALT_FIGURES = _section_module("sections/app_alt_baselines/figures.py")


def test_pool_sizes_expand_the_plans_dict_comprehensions_without_running_it(tmp_path):
    plan = tmp_path / "curation_plan.py"
    plan.write_text(PLAN)
    assert pool_tokens(plan) == {
        "a": 10,
        "b_mix": 20,
        "c_mix_one": 20,  # a later literal entry overrides the comprehension's, as in the dict display
        "c_mix_two": 30,
        "a2_mix_one": 10,
        "a2_mix_two": 10,
    }


def test_pool_sizes_of_the_rerun_arms_come_from_the_as_run_plan():
    tokens = pool_tokens()
    arm = "_mix_olmixexact_lambda0p01"
    assert {m: tokens[m] for m in ("dclm_10k", "atlantic_cc_10k", "gc_llm_c075_10k_natural")} == {
        "dclm_10k": 7_331_583_927,
        "atlantic_cc_10k": 23_475_610_169,
        "gc_llm_c075_10k_natural": 128_306_662_707,
    }
    # Built by the plan's comprehensions over the reproduced and c075 grids.
    assert tokens[f"gc_cascade_c075_10k{arm}"] == 103_539_122_178
    assert tokens[f"resiliparse_c075_10k{arm}"] == 387_530_349_605
    assert tokens[f"nemotron_repro_org_10k{arm}"] == 69_179_291_184


def test_driver_constants_resolve_the_literal_names_they_use(tmp_path):
    source = tmp_path / "driver.py"
    source.write_text(
        'SFX = "_mix"\nARMS = {"A": ("a", "a" + SFX, None), "B": (f"b{SFX}", None, "#fff")}\nBAD = f(1)\n'
    )
    assert static_constant(source, "ARMS", "SFX") == {"A": ("a", "a_mix", None), "B": ("b_mix", None, "#fff")}
    with pytest.raises(ValueError):
        static_constant(source, "ARMS")  # SFX is not in scope
    with pytest.raises(ValueError):
        static_constant(source, "BAD")


def test_a_frozen_render_refuses_the_drivers_refresh_path(tmp_path):
    snapshots = {
        f"scratch/plots/natural_mix_rerun/{name}": NATURAL_CACHE / name
        for name in ("natural_olmix51_points_rerun.csv", "natural_uncheatable_rerun.json")
    }
    with pytest.raises(RuntimeError, match="re-pulls GCS or W&B"):
        run_driver(NATURAL_DRIVER, ["--refresh"], snapshots, {}, tmp_path)


def test_frozen_olmix_records_were_read_from_objects_that_existed_at_the_render():
    with LISTING.open(newline="") as fh:
        listing = {row["uri"]: row for row in csv.DictReader(fh, delimiter="\t")}
    assert all(datetime.fromisoformat(row["time_created"]) <= RENDER_STARTED for row in listing.values())
    results = {uri.split("/")[-2] for uri in listing if uri.endswith("/results.json")}
    summaries = {uri.rsplit("/", 1)[-1].removesuffix(".json") for uri in listing if "natural_results/" in uri}
    stems = {record["run_stem"] for record in json.loads(RECORDS.read_text())}
    assert stems == results == summaries


def test_frozen_olmix_records_agree_with_the_drivers_own_snapshots_of_the_same_runs():
    rows = [
        *csv.DictReader((ALT_CACHE / "alt_baselines" / "released_mix_olmix51.csv").open()),
        *csv.DictReader((NATURAL_CACHE / "mix_olmix51_points_rerun.csv").open()),
    ]
    snapshot = {row["run_name"]: (row["bpb"], float(row["tokens"])) for row in rows}
    plotted = [r for r in json.loads(RECORDS.read_text()) if r["hidden_dim"] in PLOTTED_DIMS]
    assert len(plotted) == 5 * 25
    assert {r["run_stem"]: (f"{r['bpb']['olmix51_bpb']:.6f}", r["tokens"]) for r in plotted} == {
        r["run_stem"]: snapshot[r["run_stem"]] for r in plotted
    }


def test_the_natural_figure_plots_the_rows_the_authors_run_wrote(tmp_path):
    registry = load_registry(REPO / "registry.yaml")
    render(registry, registry.get("fig:alt-baselines-natural"), tmp_path)
    assert hashlib.sha256((tmp_path / ALT_FIGURES.MERGED).read_bytes()).hexdigest() == AUTHOR_MERGED_SHA256
    report = (tmp_path / ALT_FIGURES.REPORT).read_text()
    assert "DCLM-baseline  n=25 mean -0.0353  repro better in 25/25" in report
    assert "FineWeb-Edu    n=22 -2.14%" in report


@pytest.mark.parametrize("section", ["app_natural_mix", "app_alt_baselines"])
def test_every_artifact_of_the_section_verifies_offline(section, tmp_path):
    registry = load_registry(REPO / "registry.yaml")
    artifacts = registry.select(section=section)
    results = verify(registry, artifacts, tmp_path, detect_host(artifacts))
    assert {r.id: r.status for r in results} == {a.id: Status.PASS for a in artifacts}
