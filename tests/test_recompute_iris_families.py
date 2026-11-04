# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Helpers of the Tier 1 recomputes for C16 (calls per kept doc), C50 (SFT tokens) and ``tab:domain_specific``."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from generative_curation.cache import CacheEntry

REPO = Path(__file__).parent.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sec3 = _load("gencur_test_sec3_recompute", REPO / "sections/sec3_gc_llm/recompute.py")
appk = _load("gencur_test_app_domain_cpt_recompute", REPO / "sections/app_domain_cpt/recompute.py")


def _entry(tool: str) -> CacheEntry:
    return CacheEntry(
        "tab9/x/results.json", 1, "0" * 64, "gs://b/x/results.json", "1", "t", "", "", "", "", "", tool, "", ""
    )


def test_trim_keeps_scalar_metrics_in_ws4_layout():
    full = {
        "results": {"mmlu_x": {"acc,none": 0.5, "alias": "x", "samples": [1, 2], "groups": {"a": 1}}},
        "samples": {"mmlu_x": [{"doc": "big"}]},
        "config": {"model": "m"},
    }
    trimmed = appk.trim_results(json.dumps(full).encode())
    assert trimmed == b'{\n "results": {\n  "mmlu_x": {\n   "acc,none": 0.5,\n   "alias": "x"\n  }\n }\n}\n'


def test_trimmed_rows_carry_the_original_md5():
    tool = (
        "gcs copy trimmed to the scalar metrics of `results` (all the builder reads); the object "
        "(17069597 B, md5 dafd9d1d58ad647b2e3aa35dd56441b7) also holds per-sample outputs"
    )
    assert appk.is_trimmed(_entry(tool))
    assert appk.original_md5(_entry(tool)) == "dafd9d1d58ad647b2e3aa35dd56441b7"
    assert not appk.is_trimmed(_entry("gcs copy (May-era summaries)"))


def test_md5_hex_decodes_the_gcs_base64_digest():
    assert appk.md5_hex("2v2dHVitZHsuOqNd1WRBtw==") == "dafd9d1d58ad647b2e3aa35dd56441b7"


TIMING = {
    "n_docs": 250,
    "kept": 3,
    "dropped": 246,
    "errored": 1,
    "n_chunks": 5,
    "loop_guard": {"flagged": 2, "rerolled": 1, "truncated": 0},
    "summarization_rescued": 1,
}
TOKENS = [
    {"status": "keep", "num_chunks": 1},
    {"status": "keep", "num_chunks": 3},
    {"status": "drop", "num_chunks": 0},
    {"status": "keep", "num_chunks": 1},
    {"status": "error", "num_chunks": 2},
]


def test_batch_counts_reads_both_sidecars():
    b = sec3.batch_counts("w", 7, "us-east5", "2026-07-30T00:00:00.000000", TIMING, TOKENS)
    assert (b.kept, b.n_chunks, b.flagged, b.rerolled, b.errored) == (3, 5, 2, 1, 1)
    assert (b.keep_docs, b.keep_chunks, b.keep_one_chunk, b.keep_two_chunks) == (3, 5, 2, 0)


def test_batch_rerun_in_a_second_region_counts_once():
    first = sec3.batch_counts("w", 7, "us-east5", "2026-07-30T00:00:00.000000", TIMING, TOKENS)
    rerun = sec3.batch_counts("w", 7, "us-west4", "2026-07-31T00:00:00.000000", TIMING, TOKENS)
    other = sec3.batch_counts("w", 8, "us-west4", "2026-07-29T00:00:00.000000", TIMING, TOKENS)
    kept, dropped = sec3.dedupe_batches([rerun, other, first])
    assert dropped == 1
    assert [(b.batch, b.region) for b in kept] == [(7, "us-east5"), (8, "us-west4")]


def test_calls_per_kept_is_a_ratio_of_sums():
    calls = sec3.calls_per_kept(np.array([10, 30]), np.array([10, 50]), np.array([5, 15]))
    assert (calls.filter, calls.chunks, calls.rerolls) == (1.0, 1.5, 0.5)
    assert calls.total == 3.0


def test_warc_bootstrap_is_seeded_and_brackets_the_point():
    per_warc = np.array([[10, 12, 7], [20, 30, 14], [5, 6, 2], [40, 52, 30]], dtype=float)
    a = sec3.warc_bootstrap(per_warc, 500, 0)
    assert np.array_equal(a, sec3.warc_bootstrap(per_warc, 500, 0))
    point = sec3.calls_per_kept(per_warc[:, 0], per_warc[:, 1], per_warc[:, 2]).total
    lo, hi = np.percentile(a, [2.5, 97.5])
    assert lo < point < hi


def test_sample_is_reproducible_and_order_free():
    hashes = [f"{i:012x}" for i in range(100)]
    a = sec3.sample_warcs(hashes, 1, 10)
    assert a == sec3.sample_warcs(list(reversed(hashes)), 1, 10) == sorted(a)
    assert sec3.sample_digest(a) != sec3.sample_digest(sec3.sample_warcs(hashes, 2, 10))


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("<think>\nplan\n\n</think>\n\n[[ ## text ## ]]\nbody", ("plan", "[[ ## text ## ]]\nbody")),
        ("<think>a</think>b", ("a", "b")),
        ("no reasoning", ("", "no reasoning")),
    ],
)
def test_split_assistant_follows_the_sft_chat_template(content, expected):
    assert sec3.split_assistant(content) == expected


def test_extracted_text_is_the_dspy_text_field():
    answer = "[[ ## text ## ]]\nFormula: C8H18O3\n\nPage 1\n\n[[ ## completed ## ]]"
    assert sec3.extracted_text(answer) == "Formula: C8H18O3\n\nPage 1"
    assert sec3.extracted_text("plain") == "plain"
