# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Parity records for Tier 1 recomputes.

A family's recompute rebuilds cached values from intermediates and compares each one with the Tier 0 cache. A check
is ``exact`` (equal values or byte-equal files), ``tolerance`` (within a stated bound, with the reason the bound
exists) or ``diff``. A family's result is its worst check; ``write_result`` stores it as JSON next to the outputs.
"""

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path


class Match(StrEnum):
    EXACT = "exact"
    TOLERANCE = "tolerance"
    DIFF = "diff"


_RANK = {Match.EXACT: 0, Match.TOLERANCE: 1, Match.DIFF: 2}


@dataclass(frozen=True)
class Check:
    """One recomputed value (or file) against its cached counterpart."""

    name: str
    computed: object
    cached: object
    match: Match
    tolerance: float | None = None
    reason: str = ""


@dataclass
class FamilyResult:
    """Every check of one Tier 1 family, with the inputs it read."""

    family: str
    labels: list[str]
    inputs: dict[str, str]
    checks: list[Check] = field(default_factory=list)
    notes: str = ""

    @property
    def match(self) -> Match:
        if not self.checks:
            raise ValueError(f"{self.family}: no checks")
        return max((c.match for c in self.checks), key=_RANK.__getitem__)

    def counts(self) -> dict[str, int]:
        return {m.value: sum(c.match is m for c in self.checks) for m in Match}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def exact(name: str, computed: object, cached: object) -> Check:
    """Equal values (any JSON-able type; floats compared bit for bit)."""
    return Check(name, computed, cached, Match.EXACT if computed == cached else Match.DIFF)


def close(name: str, computed: float, cached: float, tolerance: float, reason: str) -> Check:
    """``|computed - cached| <= tolerance``; equal values are ``exact``."""
    if not reason:
        raise ValueError(f"{name}: a tolerance needs its reason")
    if computed == cached:
        return Check(name, computed, cached, Match.EXACT)
    within = math.isfinite(computed) and abs(computed - cached) <= tolerance
    return Check(name, computed, cached, Match.TOLERANCE if within else Match.DIFF, tolerance, reason)


def same_file(name: str, computed: Path, cached: Path) -> Check:
    """Byte equality of two files, recorded by sha256."""
    a, b = sha256_file(computed), sha256_file(cached)
    return Check(name, a, b, Match.EXACT if a == b else Match.DIFF)


def write_result(result: FamilyResult, out_dir: Path) -> Path:
    """Write ``<out_dir>/<family>.json`` (sorted keys) and return its path."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.family}.json"
    data = asdict(result) | {"match": result.match.value, "counts": result.counts()}
    path.write_text(json.dumps(data, indent=1, sort_keys=True, default=str) + "\n")
    return path
