# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Self-repetition score (``tab:srs-grid``) from cached per-document cross counts.

SRS (Salkar et al. 2022, in the implementation of Shaib et al.) is, per document, log(1 + the number of other
documents' occurrences of its unique word 4-grams), averaged over the cell's non-empty documents. A document's
cross count depends on every other document in its cell, so the cache stores one count per (cell, page), with
``None`` for pages whose text is empty in that cell. Tier 1 (``srs_counts``) builds the counts from the texts.

The paper's table prints srs_grid.py's cells, which round the score to 3 places in ``srs_grid.json`` and then
print 2 (``f"{round(srs, 3):.2f}"``).
"""

import json
import math
import statistics
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

NGRAM = 4


@dataclass(frozen=True)
class SrsCells:
    page_ids: tuple[str, ...]
    cells: Mapping[str, tuple[int | None, ...]]  # cell -> per-page cross count, aligned with page_ids


def srs(cross: Iterable[int | None]) -> float:
    """Mean of log(1 + cross count) over the documents present in the cell."""
    return statistics.fmean(math.log(c + 1) for c in cross if c is not None)


def documents(cross: Iterable[int | None]) -> int:
    return sum(c is not None for c in cross)


def cross_counts(texts: Mapping[str, str]) -> dict[str, int]:
    """Per document: occurrences of its unique word 4-grams in the other documents (whitespace-split words)."""
    grams = {doc: _grams(text.split()) for doc, text in texts.items()}
    frequency = Counter(g for doc_grams in grams.values() for g in doc_grams)
    return {doc: sum(frequency[g] for g in doc_grams) - len(doc_grams) for doc, doc_grams in grams.items()}


def _grams(words: list[str]) -> set[tuple[str, ...]]:
    return set(zip(*[words[k:] for k in range(NGRAM)], strict=False))


def load_cells(path: Path) -> SrsCells:
    raw = json.loads(path.read_text())
    n = len(raw["page_ids"])
    cells = {name: tuple(cross) for name, cross in raw["cells"].items()}
    for name, cross in cells.items():
        if len(cross) != n:
            raise ValueError(f"{path}: cell {name!r} has {len(cross)} pages, not {n}")
    return SrsCells(page_ids=tuple(raw["page_ids"]), cells=cells)


def write_cells(path: Path, cells: SrsCells) -> None:
    raw = {"ngram": NGRAM, "page_ids": list(cells.page_ids), "cells": {k: list(v) for k, v in cells.cells.items()}}
    path.write_text(json.dumps(raw, separators=(",", ":")) + "\n")
