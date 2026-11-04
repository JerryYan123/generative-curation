# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import pytest

from generative_curation.metrics.hallucination import (
    ArmFindings,
    Finding,
    JudgedPages,
    load_findings,
    share_percent,
    write_findings,
)

CACHE = Path(__file__).parent.parent / "sections" / "sec6_analyses" / "cache" / "tab4"


def _arm(**counts: tuple[int, ...]) -> ArmFindings:
    return ArmFindings(source="toy", counts={kind: counts.get(kind.value, (0, 0, 0, 0)) for kind in Finding})


def test_share_counts_pages_with_a_finding_not_findings():
    arm = _arm(major=(3, 0, 1, 0))  # four major findings on two of four pages
    assert share_percent(arm, Finding.MAJOR) == 50.0


def test_findings_round_trip_and_reject_missing_kinds(tmp_path):
    judged = JudgedPages(page_ids=("a", "b", "c", "d"), arms={"x": _arm(whitespace=(0, 2, 0, 0))})
    write_findings(tmp_path / "f.json", judged)
    assert load_findings(tmp_path / "f.json") == judged
    (tmp_path / "bad.json").write_text('{"page_ids": ["a"], "arms": {"x": {"source": "", "counts": {"major": [0]}}}}')
    with pytest.raises(ValueError, match="needs all of"):
        load_findings(tmp_path / "bad.json")


def test_cached_findings_hold_every_sample_page_for_every_arm():
    judged = load_findings(CACHE / "page_findings.json")
    assert len(judged.page_ids) == len(set(judged.page_ids)) == 1000
    assert all(len(v) == 1000 for arm in judged.arms.values() for v in arm.counts.values())
