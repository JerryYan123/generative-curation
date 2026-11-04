# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import math
from pathlib import Path

import pytest

from generative_curation.metrics.srs import SrsCells, cross_counts, documents, load_cells, srs, write_cells

CACHE = Path(__file__).parent.parent / "sections" / "sec6_analyses" / "cache" / "tab3"


def test_cross_counts_count_other_documents_sharing_each_unique_4gram():
    texts = {"a": "w x y z w x y z", "b": "w x y z q", "c": "nothing in common here"}
    # Of a's four unique 4-grams only (w x y z) occurs in another document (b), so each of a and b gets 1.
    assert cross_counts(texts) == {"a": 1, "b": 1, "c": 0}


def test_srs_averages_log1p_over_present_documents_only():
    assert srs([1, None, 0]) == pytest.approx((math.log(2) + 0.0) / 2)
    assert documents([1, None, 0]) == 2


def test_cells_round_trip(tmp_path):
    cells = SrsCells(page_ids=("p", "q"), cells={"c": (3, None)})
    write_cells(tmp_path / "cells.json", cells)
    assert load_cells(tmp_path / "cells.json") == cells


def test_cached_cells_reproduce_the_published_three_place_scores():
    cells = load_cells(CACHE / "srs_cross_counts.json").cells
    published = json.loads((CACHE / "srs_grid.json").read_text())["cells"]
    for name, entry in published.items():
        assert round(srs(cells[name]), 3) == entry["srs"], name
        assert documents(cells[name]) == entry["n"], name
    paired = json.loads((CACHE / "rescraper_srs_gpu.json").read_text())
    assert round(srs(cells["ReScraper (H200) | own output"]), 3) == paired["ReScraper (H200)"]["own_srs"]
    assert round(srs(cells["trafilatura | ReScraper (H200) pages"]), 3) == paired["Trafilatura"]["paired_srs"]
