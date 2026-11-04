# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 parity records and the helpers of the planner-chain and App L recomputes."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from generative_curation.recompute.parity import FamilyResult, Match, close, exact, same_file, write_result

REPO = Path(__file__).resolve().parents[1]


def load(path: str):
    spec = importlib.util.spec_from_file_location(Path(path).parent.name + "_recompute", REPO / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_checks_classify_exact_tolerance_and_diff(tmp_path):
    assert exact("a", [1.0, 2.0], [1.0, 2.0]).match is Match.EXACT
    assert exact("a", 0.1 + 0.2, 0.3).match is Match.DIFF  # bit for bit
    assert close("sd", 0.20, 0.19, 0.005, "noise").match is Match.DIFF
    assert close("sd", 0.194, 0.19, 0.005, "noise").match is Match.TOLERANCE
    assert close("sd", 0.19, 0.19, 0.005, "noise").match is Match.EXACT
    assert close("sd", float("nan"), 0.19, 0.005, "noise").match is Match.DIFF
    with pytest.raises(ValueError):
        close("sd", 0.19, 0.19, 0.005, "")
    (tmp_path / "x").write_bytes(b"1")
    (tmp_path / "y").write_bytes(b"1")
    assert same_file("f", tmp_path / "x", tmp_path / "y").match is Match.EXACT


def test_family_result_is_its_worst_check_and_round_trips_as_json(tmp_path):
    result = FamilyResult("fam", ["fig:x"], {"in": "sha"}, [exact("a", 1, 1), close("b", 1.0, 1.001, 0.01, "why")])
    assert result.match is Match.TOLERANCE and result.counts() == {"exact": 1, "tolerance": 1, "diff": 0}
    data = json.loads(write_result(result, tmp_path).read_text())
    assert data["match"] == "tolerance" and data["checks"][1]["reason"] == "why"
    with pytest.raises(ValueError):
        _ = FamilyResult("empty", [], {}).match


def test_planner_stage_changes_only_the_bootstrap_and_root_lines(tmp_path):
    planner = load("sections/sec4_gc_cascade/recompute.py")
    gen = tmp_path / "gen_data.js"
    gen.write_text('// x\nconst ROOT = "/elsewhere/pipeline_planner/";\nconst B = 7;\n')
    engine = tmp_path / "engine.js"
    engine.write_text(f"  {planner.BOOTSTRAP_DEFAULT}\n    return B;\n  }}\n")
    matrix = tmp_path / "m.json"
    matrix.write_text("{}")
    configs = tmp_path / "configs"
    configs.mkdir()
    (configs / "pipeline_config-2.json").write_text("{}")
    script_dir = planner.stage(tmp_path / "work", gen, engine, matrix, configs)
    root = tmp_path / "work" / "marin_planner"
    assert (script_dir / "gen_data.js").read_text() == f'// x\nconst ROOT = "{root}/";\nconst B = 7;\n'
    assert (script_dir / "engine_fast.js").read_text() == f"  {planner.BOOTSTRAP_FAST}\n    return B;\n  }}\n"
    assert (root / "web/data/pipeline_matrix_100k.json").resolve() == matrix.resolve()
    assert (tmp_path / "work/home/Downloads/pipeline_config-2.json").exists()
    with pytest.raises(ValueError):
        planner.replace_once("a a", "a", "b")


def test_bootstrap_rows_compare_as_a_multiset_and_fractions_ignore_order():
    appl = load("sections/app_budget_aware/recompute.py")
    rng = np.random.default_rng(0)
    frozen = rng.integers(0, 3, size=(5, 4, 4), dtype=np.int8)
    shuffled = frozen[[3, 0, 4, 1, 2]]
    assert appl.multiset_overlap(frozen, shuffled) == 5
    np.testing.assert_array_equal(appl.winner_fractions(frozen), appl.winner_fractions(shuffled))
    changed = shuffled.copy()
    changed[0, 0, 0] = (changed[0, 0, 0] + 1) % 3
    assert appl.multiset_overlap(frozen, changed) == 4
    assert not np.array_equal(appl.winner_fractions(frozen), appl.winner_fractions(changed))


def test_compare_npz_accepts_a_permutation_and_flags_a_changed_resample():
    appl = load("sections/app_budget_aware/recompute.py")
    rng = np.random.default_rng(1)
    frozen = {"n_grid": np.array(4), "tpw_low": np.array(1.5)}
    for w in appl.WARCS:
        frozen[f"winners_W{w}"] = rng.integers(0, 3, size=(6, 4, 4), dtype=np.int8)
    permuted = {k: (v[::-1] if k.startswith("winners_") else v) for k, v in frozen.items()}
    assert {c.match for c in appl.compare_npz(permuted, frozen)} == {Match.EXACT}
    changed = dict(permuted)
    key = f"winners_W{appl.WARCS[0]}"
    changed[key] = permuted[key].copy()
    changed[key][0, 1, 1] = (changed[key][0, 1, 1] + 1) % 3
    diffs = [c.name for c in appl.compare_npz(changed, frozen) if c.match is Match.DIFF]
    assert diffs == [f"{key}: resamples shared (as a multiset)", f"{key}: winner fractions"]


def test_dump_and_load_parse_round_trip_the_values_and_dtypes(tmp_path):
    appl = load("sections/app_budget_aware/recompute.py")
    csv = tmp_path / "gold.csv"
    csv.write_text("method,warcs,tokens,flops_actual\nhigh_quality,100,7419723776.000001,12131771197176152064\n"
                   "low_quality,500,0.1,1.5e19\n")  # fmt: skip
    parsed = tmp_path / "parsed.json"
    parsed.write_text(json.dumps(appl.dump_parse([csv])))
    frame = appl.load_parse(parsed).read_csv(tmp_path / "elsewhere" / "gold.csv")
    original = pd.read_csv(csv)
    pd.testing.assert_frame_equal(frame, original, check_exact=True)
    assert appl.load_parse(parsed).to_numeric is pd.to_numeric
