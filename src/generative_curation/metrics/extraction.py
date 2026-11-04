# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Extraction quality (``tab:extraction-main``) from cached per-page scores.

The cache holds, per benchmark, every page's ROUGE-5 n-gram counts against the gold (shared gold counts, then
per-system overlap and prediction counts) and, on the devset, each system's per-page recall of the gold's target
content (attributions, code, math, tables; ``None`` where the gold has none). A table cell is the mean over
pages: ROUGE-5 F1/P/R over every page, a recall column over the pages whose gold has that content (47 / 41 /
10 / 14 of the 412). Tier 1 (``extraction_scoring``) rebuilds the cache from the predictions.

The paper's devset cells are rounded twice: its assembler read a 4-place markdown table and printed 3 places, so
0.858485 prints 0.859 where single rounding gives 0.858. Bold marks the best distinct 3-place value of a column and
underline the second, over every row.
"""

import gzip
import json
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from generative_curation.metrics.rouge import RougeCounts, RougeScore, mean_score, rouge_score

FIDELITY_CATEGORIES = ("WHO", "CODE", "MATH", "TABLE")


@dataclass(frozen=True)
class SystemPages:
    """One system's per-page statistics, aligned with ``PageScores.page_ids``."""

    source: str
    overlap: tuple[int, ...]
    prediction_ngrams: tuple[int, ...]
    prediction_blank: frozenset[int]  # page indices whose prediction is empty after str.strip()
    fidelity: Mapping[str, tuple[float | None, ...]]  # devset only: category -> per-page recall


@dataclass(frozen=True)
class PageScores:
    benchmark: str
    ngram: int
    page_ids: tuple[str, ...]
    gold_ngrams: tuple[int, ...]
    gold_blank: frozenset[int]
    systems: Mapping[str, SystemPages]

    def counts(self, system: str) -> list[RougeCounts]:
        pages = self.systems[system]
        return [
            RougeCounts(
                overlap=pages.overlap[i],
                gold=self.gold_ngrams[i],
                prediction=pages.prediction_ngrams[i],
                both_blank=i in self.gold_blank and i in pages.prediction_blank,
            )
            for i in range(len(self.page_ids))
        ]


def system_rouge(scores: PageScores, system: str) -> RougeScore:
    """Mean ROUGE precision, recall and F1 of ``system`` over every page."""
    return mean_score([rouge_score(c) for c in scores.counts(system)])


def system_recall(scores: PageScores, system: str, category: str) -> float:
    """Mean recall of one target-content category over the pages whose gold has that content."""
    return statistics.mean(r for r in scores.systems[system].fidelity[category] if r is not None)


def pages_with(scores: PageScores, system: str, category: str) -> int:
    return sum(r is not None for r in scores.systems[system].fidelity[category])


def load_page_scores(path: Path) -> PageScores:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    n = len(raw["page_ids"])
    systems = {}
    for name, entry in raw["systems"].items():
        if len(entry["overlap"]) != n or len(entry["prediction_ngrams"]) != n:
            raise ValueError(f"{path}: {name} does not cover the {n} pages")
        systems[name] = SystemPages(
            source=entry["source"],
            overlap=tuple(entry["overlap"]),
            prediction_ngrams=tuple(entry["prediction_ngrams"]),
            prediction_blank=frozenset(entry["prediction_blank"]),
            fidelity={k: tuple(v) for k, v in entry.get("fidelity", {}).items()},
        )
    return PageScores(
        benchmark=raw["benchmark"],
        ngram=raw["ngram"],
        page_ids=tuple(raw["page_ids"]),
        gold_ngrams=tuple(raw["gold_ngrams"]),
        gold_blank=frozenset(raw["gold_blank"]),
        systems=systems,
    )


def write_page_scores(path: Path, scores: PageScores) -> None:
    """Gzipped JSON with a zero header timestamp, so the same scores give the same bytes."""
    raw = {
        "benchmark": scores.benchmark,
        "ngram": scores.ngram,
        "page_ids": list(scores.page_ids),
        "gold_ngrams": list(scores.gold_ngrams),
        "gold_blank": sorted(scores.gold_blank),
        "systems": {
            name: {
                "source": pages.source,
                "overlap": list(pages.overlap),
                "prediction_ngrams": list(pages.prediction_ngrams),
                "prediction_blank": sorted(pages.prediction_blank),
                **({"fidelity": {k: list(v) for k, v in pages.fidelity.items()}} if pages.fidelity else {}),
            }
            for name, pages in scores.systems.items()
        },
    }
    payload = (json.dumps(raw, separators=(",", ":")) + "\n").encode()
    with path.open("wb") as fh, gzip.GzipFile(filename="", mode="wb", fileobj=fh, mtime=0) as gz:
        gz.write(payload)


def marks(column: Mapping[str, str]) -> dict[str, str]:
    """``bold`` for the rows holding a column's best distinct printed value, ``underline`` for the second."""
    ranked = sorted({float(v) for v in column.values()}, reverse=True)
    style = {ranked[0]: "bold", **({ranked[1]: "underline"} if len(ranked) > 1 else {})}
    return {row: style[float(v)] for row, v in column.items() if float(v) in style}


def latex_cell(text: str, mark: str | None) -> str:
    return {None: text, "bold": rf"\textbf{{{text}}}", "underline": rf"\underline{{{text}}}"}[mark]


def marked_rows(printed: Mapping[str, Sequence[str]], columns: int) -> dict[str, list[str]]:
    """Each row's printed cells with the paper's bold/underline marks, columns ranked over all rows."""
    rows = {row: list(cells) for row, cells in printed.items()}
    for col in range(columns):
        column_marks = marks({row: cells[col] for row, cells in printed.items()})
        for row in rows:
            rows[row][col] = latex_cell(printed[row][col], column_marks.get(row))
    return rows


def blank_indices(texts: Iterable[str]) -> list[int]:
    return [i for i, text in enumerate(texts) if not text.strip()]
