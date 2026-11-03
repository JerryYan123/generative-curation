# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Decoded PDF streams: the drawing-level comparison that ignores /Info, /ID and wrapper bytes.

matplotlib writes each page, font program, glyph procedure and image as a stream. Two PDFs that draw the
same thing decode to the same streams even when their dates, IDs or compressed bytes differ, and pdfTeX
(pdfcrop, the paper build) copies an included figure's streams into its own file. So ``stream`` exactness is
containment: every decoded stream of the rendered file occurs in the reference file.
"""

import bisect
import hashlib
import re
import zlib
from collections import Counter
from dataclasses import dataclass

_OBJ_RE = re.compile(rb"\d+\s+\d+\s+obj\b")
_STREAM_RE = re.compile(rb">>\s*stream(?:\r\n|\n)")
_INFO_KEYS = ("Creator", "Producer", "CreationDate", "ModDate")
_ID_RE = re.compile(rb"/ID\s*\[\s*<([0-9A-Fa-f]*)>\s*<([0-9A-Fa-f]*)>\s*\]")


def decoded_streams(pdf: bytes) -> list[bytes]:
    """Every stream in file order, Flate-decoded where its dictionary says /FlateDecode."""
    obj_ends = [m.end() for m in _OBJ_RE.finditer(pdf)]
    streams = []
    for match in _STREAM_RE.finditer(pdf):
        start = match.end()
        end = pdf.find(b"endstream", start)
        if end < 0:
            raise ValueError(f"stream at byte {start} has no endstream")
        raw = pdf[start:end]
        owner = bisect.bisect_right(obj_ends, match.start()) - 1
        header = pdf[obj_ends[owner] if owner >= 0 else 0 : match.start()]
        if b"/FlateDecode" in header:
            streams.append(zlib.decompressobj().decompress(raw))
        else:
            streams.append(raw.removesuffix(b"\r\n") if raw.endswith(b"\r\n") else raw.removesuffix(b"\n"))
    return streams


def info_values(pdf: bytes) -> dict[str, list[str]]:
    """Every /Creator, /Producer, /CreationDate and /ModDate string, in file order.

    A pdfcrop wrapper carries its own entries and, under /PTEX.InfoDict, those of the figure it wraps.
    Object streams are searched too, since pdfTeX may compress the Info dictionary into one.
    """
    haystacks = [pdf, *(s for s in decoded_streams(pdf) if b"/Producer" in s or b"/CreationDate" in s)]
    found: dict[str, list[str]] = {}
    for key in _INFO_KEYS:
        pattern = re.compile(rb"/" + key.encode() + rb"\s*\(((?:\\.|[^\\)])*)\)")
        values = [m.group(1).decode("latin-1") for hay in haystacks for m in pattern.finditer(hay)]
        if values:
            found[key] = values
    return found


def trailer_id(pdf: bytes) -> tuple[str, str] | None:
    match = _ID_RE.search(pdf)
    return None if match is None else (match.group(1).decode(), match.group(2).decode())


@dataclass(frozen=True)
class StreamComparison:
    candidate: int  # decoded streams in the rendered file
    reference: int  # decoded streams in the reference file
    missing: tuple[int, ...]  # indices of rendered streams that do not occur in the reference

    @property
    def contained(self) -> bool:
        return not self.missing

    def describe(self) -> str:
        found = self.candidate - len(self.missing)
        text = f"{found}/{self.candidate} decoded streams occur in the reference ({self.reference} streams there)"
        return text + (f"; missing stream indices {list(self.missing)}" if self.missing else "")


def compare_streams(candidate: bytes, reference: bytes) -> StreamComparison:
    """Multiset containment of the candidate's decoded streams in the reference's."""
    reference_streams = decoded_streams(reference)
    available = Counter(_digest(s) for s in reference_streams)
    candidate_streams = decoded_streams(candidate)
    missing = []
    for index, stream in enumerate(candidate_streams):
        digest = _digest(stream)
        if available[digest] > 0:
            available[digest] -= 1
        else:
            missing.append(index)
    return StreamComparison(candidate=len(candidate_streams), reference=len(reference_streams), missing=tuple(missing))


def equal_except_compression(candidate: bytes, reference: bytes) -> bool:
    """Same decoded streams (as a multiset), Info strings and /ID: two encodings of one file."""
    comparison = compare_streams(candidate, reference)
    return (
        comparison.contained
        and comparison.candidate == comparison.reference
        and info_values(candidate) == info_values(reference)
        and trailer_id(candidate) == trailer_id(reference)
    )


def describe_difference(candidate: bytes, reference: bytes) -> list[str]:
    """Where two PDFs differ: decoded streams, Info strings and the trailer /ID."""
    notes = [compare_streams(candidate, reference).describe()]
    ours, theirs = info_values(candidate), info_values(reference)
    for key in _INFO_KEYS:
        if ours.get(key) != theirs.get(key):
            notes.append(f"/{key} {ours.get(key)} vs {theirs.get(key)}")
    if trailer_id(candidate) != trailer_id(reference):
        notes.append(f"/ID {trailer_id(candidate)} vs {trailer_id(reference)}")
    return notes


def _digest(stream: bytes) -> str:
    return hashlib.sha256(stream).hexdigest()
