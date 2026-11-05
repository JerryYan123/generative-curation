# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import re
from pathlib import Path

import numpy as np

from generative_curation.metrics.extraction import (
    PageScores,
    SystemPages,
    load_page_scores,
    marked_rows,
    marks,
    pages_with,
    system_recall,
    system_rouge,
    write_page_scores,
)
from generative_curation.metrics.rouge import rouge_score

CACHE = Path(__file__).parent.parent / "sections" / "sec6_analyses" / "cache" / "tab2"
RESCRAPER = "ReScraper (Qwen3-0.6B)"

# The body rows of the paper's tab:extraction-main (Nov-3 revision), cells as printed with their marks.
PAPER_ROWS = {
    "Trafilatura": r"0.609 & \underline{0.695} & 0.590 & 0.753 & \underline{0.847} & 0.735 & 0.398 & 0.793 & 0.440 "
    r"& 0.766",
    "Resiliparse": r"0.628 & 0.602 & 0.725 & 0.817 & 0.787 & 0.880 & 0.836 & \underline{0.933} & 0.823 & 0.895",
    "MinerU-HTML": r"\textbf{0.900} & \textbf{0.893} & \textbf{0.945} & 0.815 & 0.812 & 0.845 & 0.362 & 0.908 & 0.823 "
    r"& 0.966",
    "ReScraper": r"0.529 & 0.582 & 0.508 & 0.743 & 0.815 & 0.716 & 0.346 & 0.787 & 0.823 & 0.755",
    "Qwen3-8B": r"0.646 & 0.614 & 0.753 & 0.805 & 0.784 & 0.845 & \underline{0.973} & 0.924 & \underline{0.859} "
    r"& 0.949",
    "GPT-OSS": r"0.658 & 0.642 & 0.726 & 0.755 & 0.753 & 0.783 & 0.908 & 0.845 & 0.855 & 0.864",
    "GLM-5.3": r"\underline{0.708} & 0.693 & 0.769 & \textbf{0.895} & \textbf{0.887} & \textbf{0.917} & \textbf{0.984} "
    r"& \textbf{0.942} & \textbf{0.900} & \textbf{0.988}",
    "Fork": r"0.696 & 0.663 & \underline{0.795} & \underline{0.828} & 0.797 & \underline{0.889} & 0.918 "
    r"& \textbf{0.942} & 0.823 & \underline{0.972}",
}


def test_marks_bold_the_best_and_underline_the_second_distinct_value():
    assert marks({"a": "0.942", "b": "0.942", "c": "0.933", "d": "0.900"}) == {
        "a": "bold",
        "b": "bold",  # a tie shares the mark
        "c": "underline",
    }


def test_the_mark_rule_reproduces_every_mark_of_the_paper_table():
    marked = {row: [c.strip() for c in cells.split("&")] for row, cells in PAPER_ROWS.items()}
    printed = {row: [re.sub(r"\\\w+\{(.*)\}", r"\1", c) for c in cells] for row, cells in marked.items()}
    assert marked_rows(printed, columns=10) == marked


def test_page_scores_round_trip_to_identical_bytes(tmp_path):
    scores = PageScores(
        benchmark="toy",
        ngram=5,
        page_ids=("p0", "p1"),
        gold_ngrams=(10, 0),
        gold_blank=frozenset({1}),
        systems={"s": SystemPages("src", (5, 0), (8, 0), frozenset({1}), {"WHO": (0.5, None)})},
    )
    write_page_scores(tmp_path / "a.json.gz", scores)
    write_page_scores(tmp_path / "b.json.gz", load_page_scores(tmp_path / "a.json.gz"))
    assert (tmp_path / "a.json.gz").read_bytes() == (tmp_path / "b.json.gz").read_bytes()
    assert system_rouge(scores, "s").f1 == (2 * 0.625 * 0.5 / 1.125 + 1.0) / 2  # page 1 is blank on both sides
    assert system_recall(scores, "s", "WHO") == 0.5


def test_cached_pages_reproduce_rescrapers_reported_webmainbench_scores_exactly():
    reported = json.loads((CACHE / "rescraper" / "webmainbench_score_all.json").read_text())
    scores = load_page_scores(CACHE / "webmainbench_page_scores.json.gz")
    score = system_rouge(scores, RESCRAPER)
    assert len(scores.page_ids) == reported["n"] == 7809
    assert len(scores.systems[RESCRAPER].prediction_blank) == reported["empty"]
    assert (score.f1, score.precision, score.recall) == (reported["f1"], reported["prec"], reported["rec"])


def test_cached_pages_reproduce_mineru_htmls_harness_summary_exactly():
    # The MinerU-HTML harness averages its per-page scores with numpy, in WebMainBench file order.
    reported = json.loads((CACHE / "mineru_html" / "webmainbench_mean_eval_result.json").read_text())["all"]
    scores = load_page_scores(CACHE / "webmainbench_page_scores.json.gz")
    pages = [rouge_score(c) for c in scores.counts("MinerU-HTML")]
    assert len(pages) == 7809
    assert float(np.mean([s.precision for s in pages])) == reported["prec"]
    assert float(np.mean([s.recall for s in pages])) == reported["rec"]
    assert float(np.mean([s.f1 for s in pages])) == reported["f1"]


def test_cached_pages_reproduce_the_four_place_devset_table():
    table = (CACHE / "rescraper" / "devset_table_all_rows_goldmd.md").read_text().splitlines()
    rows = {line.split(" | ")[0].lstrip("| "): line.strip(" |").split(" | ")[1:] for line in table[2:]}
    scores = load_page_scores(CACHE / "devset_page_scores.json.gz")
    expected = {
        RESCRAPER: "ReScraper (Qwen3-0.6B, H200, post-filtered)",
        "GLM-5.3": "LLM lpv11 pipeline, glm-5.3",
        "Trafilatura": "trafilatura_txt",
        "Qwen3-8B Distill": "LLM: FINAL (d5)",
    }
    for system, row in expected.items():
        rouge = system_rouge(scores, system)
        recall = [system_recall(scores, system, k) for k in ("WHO", "CODE", "MATH", "TABLE")]
        assert [f"{v:.4f}" for v in (rouge.f1, rouge.precision, rouge.recall, *recall)] == rows[row]
    assert [pages_with(scores, RESCRAPER, k) for k in ("WHO", "CODE", "MATH", "TABLE")] == [47, 41, 10, 14]
