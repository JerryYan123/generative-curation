# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 for ``tab:hallucination-1k``: merge the raw judge runs into per-page finding counts.

The merge is the as-paper ``merge_full1k.py`` (vendored): for each arm, the dev-100 and rest-900 runs, each
judge error replaced by its retry when the retry succeeded, then the two manual corrections (``MANUAL_CORRECTIONS``,
nine findings over the paper arms). Its command-line entry writes into the run directory, so its loop is
restated here around the vendored ``load`` and ``apply_manual_corrections``.

    python -m generative_curation.metrics.hallucination_merge --runs LPV11_HALLUCINATION_DIR \\
        --sample INTERSECT1K_DIR/input/sample_with_resiliparse.jsonl.gz --out page_findings.json
"""

import argparse
import gzip
import json
import logging
from collections.abc import Mapping
from pathlib import Path

from generative_curation.metrics.hallucination import ArmFindings, Finding, JudgedPages, write_findings
from generative_curation.metrics.vendored_code import vendored_module

logger = logging.getLogger(__name__)

TAG = "v11"
RETRY_SUFFIXES = ("_retry", "_retry2")
SEVERITIES = (Finding.MAJOR, Finding.MEDIUM, Finding.MINOR)
# Table row -> the run key in the judge-run directory names.
ARMS = {
    "Trafilatura": "trafilatura",
    "Resiliparse": "rs_upstream",
    "GC Cascade": "rs_fork",
    "Qwen3-8B Distill": "lpv11",
    "GPT-OSS-120B": "gptoss",
    "GLM-5.3": "glm",
    "ReScraper (0.6B)": "rescraper_gpu",
}


def merged_rows(runs: Path, key: str) -> tuple[list[dict], list[str]]:
    """``merge_full1k.main``'s merge for one arm, and the run directories it read."""
    merge = vendored_module("merge_full1k")
    d100 = runs / f"intersect1k_dev100_{TAG}{'' if key == 'lpv11' else '_' + key}"
    d900 = runs / f"intersect1k_rest900_{TAG}_{key}"
    read = [d100.name, d900.name]
    rows = merge.load(d100 / "results.jsonl") + merge.load(d900 / "results.jsonl")
    for suffix in RETRY_SUFFIXES:
        retry = runs / f"intersect1k_rest900_{TAG}_{key}{suffix}"
        if (retry / "results.jsonl").exists():
            read.append(retry.name)
            fixed = {
                r["warc_record_id"]: r
                for r in merge.load(retry / "results.jsonl")
                if not r.get("judge_error") or r.get("judge_refused")
            }
            rows = [fixed.get(r["warc_record_id"], r) if r.get("judge_error") else r for r in rows]
    corrected = merge.apply_manual_corrections(rows)
    ids = [r["warc_record_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{key}: duplicate pages across the runs")
    logger.info("%-14s %d pages, %d manual corrections, runs %s", key, len(rows), corrected, read)
    return rows, read


def page_counts(rows: list[dict], page_ids: list[str]) -> Mapping[Finding, tuple[int, ...]]:
    """Per page: findings by severity and whitespace issues; every sample page must be judged once."""
    by_page = {r["warc_record_id"]: r for r in rows}
    if set(by_page) != set(page_ids):
        raise ValueError(f"judged pages differ from the sample: {len(set(by_page) ^ set(page_ids))} mismatches")
    counts = {
        kind: tuple(sum(h["severity"] == kind.value for h in by_page[p]["hallucinations"]) for p in page_ids)
        for kind in SEVERITIES
    }
    counts[Finding.WHITESPACE] = tuple(len(by_page[p].get("whitespace_issues", [])) for p in page_ids)
    return counts


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--runs", type=Path, required=True, help="the directory holding the judge runs")
    parser.add_argument("--sample", type=Path, required=True, help="the intersect-1k sample (.jsonl.gz)")
    parser.add_argument("--source-prefix", default="", help="recorded before each run directory name")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with gzip.open(args.sample, "rt") as fh:
        page_ids = [json.loads(line)["warc_record_id"] for line in fh]
    arms = {}
    for row, key in ARMS.items():
        rows, read = merged_rows(args.runs, key)
        source = " + ".join(f"{args.source_prefix}{name}/results.jsonl" for name in read)
        arms[row] = ArmFindings(source=source, counts=page_counts(rows, page_ids))
    write_findings(args.out, JudgedPages(page_ids=tuple(page_ids), arms=arms))
    logger.info("wrote %s (%d arms)", args.out, len(arms))


if __name__ == "__main__":
    main()
