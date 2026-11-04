# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import csv
import gzip
import json
from pathlib import Path

import pytest

from generative_curation.benchmarks import paper_table as pt
from generative_curation.benchmarks import rescore

ENDPOINT_LABEL = "model--hosted-vllm-Qwen-Qwen3-8B--predict--article-extractor--api-base-http-gpu7.example.org-8000-v1"


def _write_csv(path: Path, rows: list[dict]) -> Path:
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_neutral_label_drops_only_the_endpoint_segment():
    assert pt.neutral_label(ENDPOINT_LABEL + "--max-tokens-4096") == (
        "model--hosted-vllm-Qwen-Qwen3-8B--predict--article-extractor--max-tokens-4096"
    )
    assert pt.neutral_label("trafilatura") == "trafilatura"


def test_two_endpoints_of_one_extractor_are_an_error(tmp_path):
    rows = [{"extractor_label": ENDPOINT_LABEL.replace("gpu7", host), "f1": "0.9", "f1_std": "0.01"} for host in "ab"]
    with pytest.raises(ValueError, match="map to"):
        pt.load_article_metrics(_write_csv(tmp_path / "m.csv", rows))


def test_rows_bold_the_first_best_per_section_and_dash_missing_cells():
    article = {"trafilatura": {"f1": 0.9, "f1_std": 0.012}, "resiliparse": {"f1": 0.9, "f1_std": 0.0}}
    custom = {"resiliparse": {"cp": 0.5}}
    lines = pt.tabular_rows(article, custom)
    # Names pad to the longest display name, F1 cells to the longest F1 cell (both as the as-run generator).
    assert r"Trafilatura       & \textbf{0.900} {\tiny $\pm$ 0.01} & --- & --- \\" in lines
    assert r"Resiliparse       & 0.900 {\tiny $\pm$ 0.00}          & \textbf{0.500} & --- \\" in lines
    assert pt.printed_values(article, custom)["resiliparse.cp"] == 0.5


def _judge(*, major_cp: int, major_sa: int, truncated: bool) -> dict:
    return {
        "extraction_metadata": {"context_truncated": truncated},
        "content_preservation": {"num_major": major_cp, "error": False},
        "spec_adherence": {"num_major": major_sa, "error": False},
    }


def test_custom_rescore_runs_the_vendored_analyzer_and_compares_with_the_frozen_csv(tmp_path):
    results = tmp_path / "ctrl_bench"
    outcomes = {"definer": [(0, 0, False), (0, 1, True)], "other": [(1, 0, False), (0, 0, False)]}
    for config, pairs in outcomes.items():
        for doc, (cp, sa, truncated) in enumerate(pairs):
            path = results / config / "trial0" / "basic" / f"doc{doc}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(_judge(major_cp=cp, major_sa=sa, truncated=truncated)))
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "subset_summary.json").write_text(json.dumps({"trial": "trial0", "definer_configs": ["definer"]}))
    regenerated = rescore.rescore_custom(results, tmp_path / "out", frozen)
    rows = {row["extractor_label"]: row for row in csv.DictReader(regenerated.open())}
    assert (rows["definer"]["cp"], rows["other"]["cp"]) == ("1.000000", "0.000000")  # doc1 is truncated: dropped
    assert rescore.custom_differences(regenerated, regenerated) == []
    changed = dict(rows["other"], cp="0.500000")
    assert rescore.custom_differences(regenerated, _write_csv(tmp_path / "f.csv", [rows["definer"], changed]))


def test_article_rescore_runs_the_vendored_analyzer(tmp_path):
    jsonl = tmp_path / "jsonl"
    jsonl.mkdir()
    for label, truncated in (("definer", [False, True]), ("other", [False, False])):
        with gzip.open(jsonl / f"article_extraction_{label}.jsonl.gz", "wt") as fh:
            for i, cut in enumerate(truncated):
                metadata = {
                    "item_id": f"d{i}",
                    "context_truncated": cut,
                    "tp_fp_fn": [0.5, 0.25, 0.25],
                    "accuracy": 0.0,
                }
                fh.write(json.dumps({"extractor": {"label": label}, "text": "x", "metadata": metadata}) + "\n")
    frozen = tmp_path / "frozen"
    frozen.mkdir()
    (frozen / "subset_summary.json").write_text(json.dumps({"subset_definer_labels": ["definer"]}))
    regenerated = rescore.rescore_article(jsonl, tmp_path / "out", frozen)
    rows = {row["extractor_label"]: row for row in csv.DictReader(regenerated.open())}
    assert rows["other"]["docs_in_subset"] == "1"
    assert float(rows["other"]["f1"]) == pytest.approx(2 / 3)
