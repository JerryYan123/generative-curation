# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Hallucination and spacing shares (``tab:hallucination-1k``) from cached per-page judge findings.

Each arm's cache entry gives, for every page of the 1,000-page sample, the judge's finding counts by severity
(major, medium, minor) after the merge and the manual corrections, and its count of whitespace issues. A table
cell is the share of pages with at least one finding of that kind; a page without output text has none, so it
counts as clean. Tier 1 (``hallucination_merge``) builds the cache from the raw judge runs.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path


class Finding(StrEnum):
    MAJOR = "major"
    MEDIUM = "medium"
    MINOR = "minor"
    WHITESPACE = "whitespace"


@dataclass(frozen=True)
class ArmFindings:
    source: str
    counts: Mapping[Finding, tuple[int, ...]]  # per page, aligned with JudgedPages.page_ids


@dataclass(frozen=True)
class JudgedPages:
    page_ids: tuple[str, ...]
    arms: Mapping[str, ArmFindings]


def share_percent(findings: ArmFindings, kind: Finding) -> float:
    """Percent of pages with at least one finding of ``kind``."""
    per_page = findings.counts[kind]
    return 100 * sum(c > 0 for c in per_page) / len(per_page)


def load_findings(path: Path) -> JudgedPages:
    raw = json.loads(path.read_text())
    n = len(raw["page_ids"])
    arms = {}
    for name, entry in raw["arms"].items():
        counts = {Finding(kind): tuple(values) for kind, values in entry["counts"].items()}
        if set(counts) != set(Finding) or any(len(v) != n for v in counts.values()):
            raise ValueError(f"{path}: arm {name!r} needs all of {[f.value for f in Finding]} for {n} pages")
        arms[name] = ArmFindings(source=entry["source"], counts=counts)
    return JudgedPages(page_ids=tuple(raw["page_ids"]), arms=arms)


def write_findings(path: Path, judged: JudgedPages) -> None:
    raw = {
        "page_ids": list(judged.page_ids),
        "arms": {
            name: {"source": arm.source, "counts": {kind.value: list(arm.counts[kind]) for kind in Finding}}
            for name, arm in judged.arms.items()
        },
    }
    path.write_text(json.dumps(raw, separators=(",", ":")) + "\n")
