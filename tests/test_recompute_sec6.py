# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from generative_curation.metrics.vendored_code import vendored_module

SECTION = Path(__file__).parent.parent / "sections" / "sec6_analyses"


@pytest.fixture(scope="module")
def recompute():
    spec = importlib.util.spec_from_file_location("gencur_test_sec6_recompute", SECTION / "recompute.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def synthetic_cells() -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    shared = "the cat sat on the mat today"
    texts = {f"d{i}": f"{shared} doc {i} " + " ".join(f"w{i}{j}" for j in range(i + 4)) for i in range(6)}
    texts["d6"] = shared + " " + shared
    warc_of = {doc: f"warc{int(doc[1:]) % 3}" for doc in texts}
    cells = {
        "alpha | our spec": texts,
        "trafilatura | our spec": {d: t for d, t in texts.items() if d != "d2"},
        "beta | WRAP easy": {d: t.upper() for d, t in texts.items()},
    }
    return cells, warc_of


def test_chunked_bootstrap_draws_exactly_what_one_pass_draws(recompute):
    cells, warc_of = synthetic_cells()
    one_pass, complete = recompute.advance_bootstrap(cells, warc_of, {}, max_tasks=100)
    assert complete

    state, steps = {}, 0
    while True:
        state, complete = recompute.advance_bootstrap(cells, warc_of, state, max_tasks=1)
        state = json.loads(json.dumps(state))  # the state survives a round trip through the work file
        steps += 1
        if complete:
            break
    assert steps == 4  # three shared-schedule cells, then the fresh schedule for the one C43 cell
    assert state["shared"] == one_pass["shared"]
    assert state["fresh"] == one_pass["fresh"]

    srs_grid = vendored_module("srs_grid")
    rng = np.random.default_rng(srs_grid.BOOT_SEED)
    expected = [srs_grid.srs_bootstrap(texts, warc_of, rng) for texts in cells.values()]
    assert [(e["point"], e["sd"]) for e in one_pass["shared"].values()] == expected
    fresh = srs_grid.srs_bootstrap(cells["trafilatura | our spec"], warc_of, np.random.default_rng(srs_grid.BOOT_SEED))
    assert (one_pass["fresh"]["trafilatura | our spec"]["sd"]) == fresh[1]
    assert fresh[1] != expected[1][1]  # the two schedules draw different resamples for the same cell


def test_url_coverage_counts_distinct_keys_and_skips_nulls(recompute, tmp_path):
    duckdb = pytest.importorskip("duckdb")  # the t1-cpu extra
    rows = {
        "a": [1, 2, 2, 3, None],
        "b": [2, 3, 3, 4, 5],
        "c": [9, None],
    }
    con = duckdb.connect()
    for dataset, keys in rows.items():
        (tmp_path / dataset).mkdir()
        values = ", ".join(f"('{dataset}', {'NULL' if k is None else k}::UBIGINT)" for k in keys)
        con.execute(
            f"COPY (SELECT * FROM (VALUES {values}) t(dataset, url_h)) TO '{tmp_path / dataset / 'keys.parquet'}'"
        )
    con.close()
    sizes, inter = recompute.url_coverage(tmp_path, ("a", "b", "c"), tmp_path)
    assert sizes == {"a": 3, "b": 4, "c": 1}
    assert inter == {("a", "b"): 2, ("b", "a"): 2}
