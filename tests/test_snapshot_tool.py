# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The maintainer snapshot tool's pure rules: the W&B as-of selection, the GCS time filter, patches, gzip, verify."""

import gzip
import json
from datetime import UTC, datetime

import pytest

pytest.importorskip("wandb")
pytest.importorskip("google.cloud.storage")
pytest.importorskip("google_crc32c")

from generative_curation.cache import CacheEntry  # noqa: E402
from generative_curation.recompute.parity import Match  # noqa: E402
from tools.snapshot.families import (  # noqa: E402
    Rebuild,
    Rebuilt,
    apply_patch,
    claims_arm,
    claims_uncheatable,
    gzipfile_csv,
    jsonl_value,
)
from tools.snapshot.gcs_asof import (  # noqa: E402
    GcsObject,
    bundle_time,
    crc32c_b64,
    created_by,
    matches,
    md5_b64,
    parse_time,
)
from tools.snapshot.verify import compare, json_places, sha256  # noqa: E402
from tools.snapshot.wandb_asof import join_tokens, pull_wandb_asof, uncheatable_asof  # noqa: E402

STEM = "curation-dclm_10k_mix_olmixexact_lambda0p01-expFM_natural-1e+17-d512-L6-B8"
OTHER = "curation-lpv11_10k_mix_olmixexact_lambda0p01-expFM_natural-3e+18-d1536-L16-B32"
T = datetime(2026, 9, 25, 8, 23, 5, tzinfo=UTC)


def run(name: str, created: str, value, step: int, timestamp: float) -> dict:
    return {
        "name": name,
        "created_at": created,
        "eval/uncheatable_eval/macro_bpb": value,
        "_step": step,
        "_timestamp": timestamp,
    }


def test_uncheatable_asof_applies_the_pull_wandb_rule():
    before = T.timestamp() - 60
    meta = [
        run(f"{OTHER}-h6f", "2026-09-20T00:00:00Z", 0.80, 900, before),  # rescue run: loses to the unsuffixed run
        run(STEM, "2026-08-27T20:38:28Z", 1.46, 10, before),
        run(OTHER, "2026-09-21T00:00:00Z", 0.84, 100, before),
        run(f"{STEM}-late", "2026-09-26T06:46:00Z", 1.00, 99, before),  # created after T: invisible
        run(f"{STEM}-abc", "2026-09-01T00:00:00Z", 1.20, 50, before),  # suffixed: loses to the unsuffixed run
        run("curation-x_10k-expFM_natural-1e+17-d512-L6-B8", "2026-09-01T00:00:00Z", 1.0, 1, T.timestamp() + 1),
        run("curation-y_10k-expFM_natural-1e+17-d512-L6-B8", "2026-09-01T00:00:00Z", None, 1, before),
    ]
    summaries = {
        STEM: {"tokens": {"tokens_trained": 143491072}},
        OTHER: {"tokens": {"tokens_trained": 5e9}},
        "curation-x_10k-expFM_natural-1e+17-d512-L6-B8": {"tokens": {"tokens_trained": 1}},
    }
    created = {STEM: "2026-08-27T20:54:34"}
    rows = uncheatable_asof(meta, summaries, created, T)
    assert [r["stem"] for r in rows] == [OTHER, STEM]  # first appearance order; x (late summary) and y (no value) gone
    assert rows[0]["wandb_run"] == OTHER and rows[0]["macro_bpb"] == 0.84 and rows[0]["summary_created"] is None
    assert rows[1] == {
        "stem": STEM,
        "method": "dclm_10k_mix_olmixexact_lambda0p01",
        "dim": 512,
        "macro_bpb": 1.46,
        "wandb_run": STEM,
        "wandb_created_at": "2026-08-27T20:38:28Z",
        "tokens": 143491072.0,
        "summary_created": "2026-08-27T20:54:34",
    }


def test_uncheatable_asof_takes_the_furthest_rescue_run_when_no_unsuffixed_run_is_visible():
    before = T.timestamp() - 1
    meta = [
        run(f"{STEM}-a", "2026-09-01T00:00:00Z", 1.3, 10, before),
        run(f"{STEM}-b", "2026-09-01T00:00:00Z", 1.2, 20, before),
    ]
    rows = uncheatable_asof(meta, {STEM: {"tokens": {"tokens_trained": 7}}}, {}, T)
    assert [(r["wandb_run"], r["macro_bpb"]) for r in rows] == [(f"{STEM}-b", 1.2)]


def gcs(name: str, created: str, md5: str | None = "x") -> GcsObject:
    t = parse_time(created)
    return GcsObject("b", name, 1, 1, 1, t, t, "STANDARD", md5, "y")


def test_created_by_keeps_objects_created_at_or_before_the_cutoff():
    objects = [gcs("a", "2026-09-26T10:50:25Z"), gcs("b", "2026-09-26T10:50:25.001Z"), gcs("c", "2026-09-01T00:00:00")]
    assert [o.name for o in created_by(objects, parse_time("2026-09-26T10:50:25Z"))] == ["a", "c"]
    assert parse_time("2026-09-01T00:00:00") == datetime(2026, 9, 1, tzinfo=UTC)
    assert bundle_time(parse_time("2026-05-26T09:35:14.974000+00:00")) == "2026-05-26T09:35:14.974Z"


def test_matches_uses_md5_and_falls_back_to_crc32c_for_composite_objects():
    data = b"hello"
    assert matches(gcs("a", "2026-01-01", md5=md5_b64(data)), data)
    assert not matches(gcs("a", "2026-01-01", md5=md5_b64(b"other")), data)
    composite = GcsObject("b", "a", 5, 1, 1, T, T, "STANDARD", None, crc32c_b64(data))
    assert matches(composite, data) and not matches(composite, b"hellp")


def test_apply_patch_sets_the_nested_field_and_writes_compact_json():
    source = json.dumps({"eval": {"eval/uncheatable_eval/macro_loss": 5.2565, "other": 1}, "tokens": 3}, indent=2)
    patched = apply_patch(source.encode(), "eval.eval/uncheatable_eval/macro_loss", 5.274115085601807)
    assert patched == b'{"eval": {"eval/uncheatable_eval/macro_loss": 5.274115085601807, "other": 1}, "tokens": 3}'


def test_jsonl_value_needs_the_matching_rows_to_agree():
    rows = [{"step": 1, "k": 0.5}, {"step": 2, "k": 0.7}, {"step": 2, "k": 0.7}]
    text = "\n".join(map(json.dumps, rows))
    assert jsonl_value(text, {"step": 2}, "k") == 0.7
    with pytest.raises(ValueError):
        jsonl_value(text + "\n" + json.dumps({"step": 2, "k": 0.8}), {"step": 2}, "k")
    with pytest.raises(ValueError):
        jsonl_value(text, {"step": 3}, "k")


def test_gzipfile_csv_is_platform_independent():
    data = gzipfile_csv([["run", "clp"], ["a,b", "-1.5"]])
    assert data[4:8] == b"\0\0\0\0" and data[9] == 255  # mtime 0, OS byte "unknown"
    assert gzip.decompress(data) == b'run,clp\n"a,b",-1.5\n'


def test_json_places_names_keys_and_positions():
    a = {"cells": [{"v": 1}, {"v": 2}], "n": 2, "only_a": 0}
    b = {"cells": [{"v": 1}, {"v": 3}], "n": 2}
    assert json_places(a, b) == ["only_a", "cells[1].v"]
    assert json_places([1, 2], [1]) == ["[len 2 vs 1]"]


def entry(path: str, data: bytes) -> CacheEntry:
    return CacheEntry(path, len(data), sha256(data), "", "", "", "", "", "", "", "", "", "", "fig:x; C01")


def test_compare_reports_equal_different_missing_and_extra_files(tmp_path):
    base = "sections/s/cache"
    (tmp_path / base).mkdir(parents=True)
    (tmp_path / base / "b.json").write_text('{"v": 1}')
    index = {
        f"{base}/a.json": entry("a.json", b"A"),
        f"{base}/b.json": entry("b.json", b'{"v": 1}'),
        f"{base}/c.json": entry("c.json", b"C"),
        "sections/s/cache/elsewhere": entry("elsewhere", b"E"),
    }
    rebuild = Rebuild(
        "fam",
        [Rebuilt(f"{base}/a.json", b"A"), Rebuilt(f"{base}/b.json", b'{"v": 2}'), Rebuilt(f"{base}/d.json", b"D")],
        lambda p: p.endswith(".json"),
    )
    result = compare(rebuild, index, repo=tmp_path)
    got = {c.name.rsplit("/", 1)[-1]: (c.match, c.reason) for c in result.checks}
    assert got == {
        "a.json": (Match.EXACT, ""),
        "b.json": (Match.DIFF, "differs at v"),
        "c.json": (Match.DIFF, ""),
        "d.json": (Match.DIFF, ""),
    }
    assert result.labels == ["C01", "fig:x"]


def test_pull_wandb_asof_keeps_listed_methods_and_join_tokens_drops_cells_without_tokens():
    before = T.timestamp() - 1
    meta = [
        run(STEM, "2026-08-27T20:38:28Z", 1.46, 10, before),
        run(OTHER, "2026-09-21T00:00:00Z", True, 5, before),
        run(f"{OTHER}-h6f", "2026-09-20T00:00:00Z", 0.80, 900, before),
    ]
    rows = pull_wandb_asof(meta, {"dclm_10k_mix_olmixexact_lambda0p01", "lpv11_10k_mix_olmixexact_lambda0p01"}, T)
    assert rows == [
        {"stem": STEM, "method": "dclm_10k_mix_olmixexact_lambda0p01", "dim": 512, "macro_bpb": 1.46},
        {"stem": OTHER, "method": "lpv11_10k_mix_olmixexact_lambda0p01", "dim": 1536, "macro_bpb": 0.8},
    ]
    assert pull_wandb_asof(meta, {"dclm_10k_mix_olmixexact_lambda0p01"}, T) == rows[:1]
    joined = join_tokens(rows, {STEM: {"tokens": {"tokens_trained": 9}}, OTHER: {"tokens": {}}})
    assert joined == [{**rows[0], "tokens": 9.0}]


def test_claims_arm_keeps_the_eight_mix_arms_at_three_sizes_up_to_9e20():
    assert claims_arm(STEM) == "dclm"
    assert claims_arm(STEM.replace("1e+17", "2e+21")) is None
    assert claims_arm(STEM.replace("d512-L6", "d1024-L11")) is None
    assert claims_arm(STEM.replace("dclm_10k", "lpv11_fastpipe_v1_10k")) is None
    assert (
        claims_arm("curation-lpv11_fastpipe_v2_10k_mix_olmixexact_lambda0p01-expFM_natural-2e+19-d512-L6-B128") is None
    )


def test_claims_uncheatable_uses_histories_for_runs_in_the_window():
    t = datetime(2026, 9, 25, 9, 7, 7, tzinfo=UTC)
    early, late = t.timestamp() - 100, t.timestamp() + 100
    created = [
        {"name": STEM, "created_at": "2026-08-27T20:38:28Z", "heartbeat_at": "2026-08-27T20:54:33Z"},
        {"name": OTHER, "created_at": "2026-09-24T00:00:00Z", "heartbeat_at": "2026-09-25T09:00:00Z"},
        {"name": f"{OTHER}-h6f", "created_at": "2026-09-24T00:00:00Z", "heartbeat_at": "2026-09-26T00:00:00Z"},
    ]
    hist = {
        OTHER: {"history": [[10, early - 50, 0.9], [20, early, 0.85]]},  # finished before t
        f"{OTHER}-h6f": {"history": [[10, early, 0.88], [30, late, 0.80]]},  # still training at t: dropped
    }
    cells = claims_uncheatable(created, hist, [{"stem": STEM, "macro_bpb": 1.46}], t)
    assert [(c["stem"], c["value"], c["source"].split(" (")[0]) for c in cells] == [
        (STEM, 1.46, f"wandb run {STEM}"),
        (OTHER, 0.85, f"wandb run {OTHER}"),
    ]
