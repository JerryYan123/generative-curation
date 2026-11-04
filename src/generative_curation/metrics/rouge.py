# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""ROUGE-N from per-page n-gram counts, with the arithmetic of rouge_score 0.1.2 (the Dripper/MinerU-HTML harness).

A page's score is determined by three counts: the clipped n-gram overlap, the gold's n-grams and the prediction's
n-grams. The harness scores a page whose gold and prediction are both blank (empty after ``str.strip``) as 1.0
everywhere. The Tier 0 cache keeps these counts; Tier 1 (``extraction_scoring``) computes them from jieba tokens
and checks, page by page, that this module turns them back into the harness's floats exactly.
"""

import statistics
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RougeCounts:
    overlap: int  # sum over gold n-grams of min(gold count, prediction count)
    gold: int  # n-grams in the gold
    prediction: int  # n-grams in the prediction
    both_blank: bool  # gold and prediction are both empty after str.strip()


@dataclass(frozen=True)
class RougeScore:
    precision: float
    recall: float
    f1: float


def rouge_score(counts: RougeCounts) -> RougeScore:
    """The harness's per-page score: rouge_score's ``_score_ngrams`` and ``scoring.fmeasure``."""
    if counts.both_blank:
        return RougeScore(precision=1.0, recall=1.0, f1=1.0)
    precision = counts.overlap / max(counts.prediction, 1)
    recall = counts.overlap / max(counts.gold, 1)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return RougeScore(precision=precision, recall=recall, f1=f1)


def mean_score(scores: Sequence[RougeScore]) -> RougeScore:
    """Mean over pages, with ``statistics.mean`` (exact summation) as the paper's scorers use."""
    return RougeScore(
        precision=statistics.mean(s.precision for s in scores),
        recall=statistics.mean(s.recall for s in scores),
        f1=statistics.mean(s.f1 for s in scores),
    )
