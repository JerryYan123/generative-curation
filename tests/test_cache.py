# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from generative_curation.cache import MANIFEST_NAME, describe_file, read_manifest, verify_inputs, write_manifest

SOURCE = "gs://marin-us-central1/metadata/example.json"


@pytest.fixture
def cache(tmp_path):
    """A cache directory with two files and its manifest."""
    root = tmp_path / "cache"
    (root / "runs").mkdir(parents=True)
    (root / "series.json").write_text('{"f1": 0.871}')
    (root / "runs" / "a.json").write_text("[1]")
    entries = [
        describe_file(
            root,
            root / name,
            source_uri=SOURCE,
            gcs_generation="1788846386252473",
            gcs_time_created="2026-09-08T05:46:26.258Z",
            asof="2026-09-25T09:07:31Z",
            tool="gcs_asof",
        )
        for name in ("series.json", "runs/a.json")
    ]
    write_manifest(root / MANIFEST_NAME, entries)
    return root


def test_manifest_round_trips(cache):
    entries = read_manifest(cache / MANIFEST_NAME)
    assert [(e.path, e.bytes, e.source_uri, e.gcs_generation, e.wandb_run_id) for e in entries] == [
        ("runs/a.json", 3, SOURCE, "1788846386252473", ""),
        ("series.json", 13, SOURCE, "1788846386252473", ""),
    ]


def test_rejects_unknown_provenance_fields(tmp_path):
    (tmp_path / "a.json").write_text("{}")
    with pytest.raises(ValueError, match="unknown provenance"):
        describe_file(tmp_path, tmp_path / "a.json", source="gs://x")


def test_inputs_matching_their_manifest_have_no_problems(cache):
    assert verify_inputs(cache.parent, ["cache/series.json", "cache/runs"]) == []


def test_reports_changed_unlisted_and_missing_files(cache):
    (cache / "series.json").write_text('{"f1": 0.872}')
    (cache / "runs" / "b.json").write_text("[2]")
    (cache / "runs" / "a.json").unlink()
    problems = {(p.path, p.message) for p in verify_inputs(cache.parent, ["cache/series.json", "cache/runs"])}
    assert problems == {
        ("series.json", "size or sha256 differs from its manifest row"),
        ("runs/b.json", "not listed in its manifest"),
        ("runs/a.json", "listed in the manifest but missing"),
    }


def test_an_input_needs_a_manifest(tmp_path):
    (tmp_path / "loose.json").write_text("{}")
    problems = verify_inputs(tmp_path, ["loose.json", "absent.json"])
    assert [(p.path, p.message) for p in problems] == [
        ("loose.json", f"not covered by any {MANIFEST_NAME}"),
        ("absent.json", "missing"),
    ]


def test_rejects_a_manifest_with_another_header(tmp_path):
    manifest = tmp_path / MANIFEST_NAME
    manifest.write_text("file\tmd5\nseries.json\tabc\n")
    with pytest.raises(ValueError, match="header"):
        read_manifest(manifest)
