# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Byte identity: md5 against the pinned hash, and where two files first diverge when they do not match."""

import hashlib
from dataclasses import dataclass
from pathlib import Path

_CHUNK = 1 << 20


def md5_file(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        while chunk := fh.read(_CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True)
class ByteDiff:
    size: int
    reference_size: int
    first_offset: int | None  # first differing byte, None when the files are equal
    differing: int  # differing bytes over the common length

    def describe(self) -> str:
        if self.first_offset is None:
            return f"identical ({self.size} B)"
        return (
            f"{self.size} B vs {self.reference_size} B; first difference at byte {self.first_offset}, "
            f"{self.differing} differing bytes over the common length"
        )


def byte_diff(candidate: bytes, reference: bytes) -> ByteDiff:
    common = min(len(candidate), len(reference))
    differing = sum(1 for a, b in zip(candidate[:common], reference[:common], strict=True) if a != b)
    first = next((i for i in range(common) if candidate[i] != reference[i]), None)
    if first is None and len(candidate) != len(reference):
        first = common
    return ByteDiff(size=len(candidate), reference_size=len(reference), first_offset=first, differing=differing)
