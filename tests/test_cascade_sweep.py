# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from generative_curation.cascade.sweep import (
    arch_sweep_rows,
    config_sweep_rows,
    fasttext_pages_cell,
    fill_template,
    load_singles,
    throughput_cell,
)

SECTION = Path(__file__).parent.parent / "sections" / "sec4_gc_cascade"
SERIES = SECTION / "cache" / "planner" / "planner_series.json"
METRICS = SECTION / "cache" / "fasttext_metrics"
REFERENCE = SECTION / "cache" / "reference"


@pytest.mark.parametrize(
    ("device", "rate", "cell"),
    [
        ("tpu", 3932.61, "3{,}932.6"),
        ("tpu", 21.5, "21.5"),
        ("cpu", 4875.5, "4{,}876 / core"),  # an exact binary tie, rounded to even
        ("cpu", 364, "364 / core"),
    ],
)
def test_throughput_cells_print_as_the_paper_does(device, rate, cell):
    assert throughput_cell(device, rate) == cell


def test_fasttext_pages_are_training_lines_in_millions_with_the_warc_count():
    metrics = {"split_counts": {"train": {"useful": 879525, "no_useful": 2475214}}, "config": {"train_warcs": 80}}
    assert fasttext_pages_cell(metrics) == "3.35M (80 files)"


def test_fill_template_replaces_the_single_marker_line():
    assert fill_template("a\n%ROWS%\nb\n", ["x", "y"]) == "a\nx\ny\nb\n"
    with pytest.raises(ValueError, match="exactly one"):
        fill_template("a\nb\n", ["x"])


def _paper_rows(block: Path) -> list[str]:
    """The lines between a table's header \\midrule and its \\bottomrule."""
    lines = block.read_text().splitlines()
    return lines[lines.index(r"\midrule") + 1 : lines.index(r"\bottomrule")]


def test_generated_rows_equal_the_paper_rows_byte_for_byte():
    singles = load_singles(SERIES)
    assert arch_sweep_rows(singles) == _paper_rows(REFERENCE / "tab-arch-sweep.tex")
    assert config_sweep_rows(singles, METRICS) == _paper_rows(REFERENCE / "tab-config-sweep.tex")
