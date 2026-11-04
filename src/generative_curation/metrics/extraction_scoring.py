# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 for ``tab:extraction-main``: score extraction predictions page by page into the Tier 0 cache.

ROUGE-5 is the Dripper/MinerU-HTML harness metric (``vendored/rouge5.py``: jieba tokens, rouge_score n-grams);
target-content recall is ``vendored/content_fidelity.py``'s ``score_doc``. The cache keeps each page's n-gram
counts, so every page is checked here: the counts must give back the harness's own floats exactly.

    python -m generative_curation.metrics.extraction_scoring devset --set412 SET412.json --gold-md GOLD_MD_DIR \\
        --run "Trafilatura=preds/trafilatura_txt.json" ... --out devset_page_scores.json.gz
    python -m generative_curation.metrics.extraction_scoring webmainbench --gold webmainbench.jsonl \\
        --run "GLM-5.3=html_dir_7809_twostage_1.jsonl.gz" ... --out webmainbench_page_scores.json.gz

``--alias small-rephraser=CHECKOUT`` records sources as ``small-rephraser:<path>``. A ``--run`` path is a
``{page id: text}`` JSON file, a run directory with ``records/*.json``, or a JSONL(.gz) of
``{"text", "metadata": {"track_id"}}`` rows; a page without a prediction scores as empty text. Needs jieba 0.42.1
(its dictionary decides the tokens) and rouge-score 0.1.2.
"""

import argparse
import json
import logging
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from generative_curation.metrics.extraction import (
    FIDELITY_CATEGORIES,
    PageScores,
    SystemPages,
    blank_indices,
    write_page_scores,
)
from generative_curation.metrics.rouge import RougeCounts, rouge_score
from generative_curation.metrics.vendored_code import vendored_module

logger = logging.getLogger(__name__)

NGRAM = 5
# Pages also scored end to end by the harness function, as a check on the tokenization path.
FULL_CHECK_EVERY = 25


@dataclass(frozen=True)
class Run:
    label: str
    path: Path


@dataclass(frozen=True)
class Alias:
    """A source repository's name, recorded in place of its local checkout path."""

    name: str
    root: Path

    def describe(self, path: Path) -> str | None:
        if not path.resolve().is_relative_to(self.root.resolve()):
            return None
        return f"{self.name}:{path.resolve().relative_to(self.root.resolve()).as_posix()}"


def _pair(text: str, flag: str) -> tuple[str, str]:
    name, _, value = text.partition("=")
    if not name or not value:
        raise argparse.ArgumentTypeError(f"{flag} takes NAME=PATH, got {text!r}")
    return name, value


def parse_run(text: str) -> Run:
    label, path = _pair(text, "--run")
    return Run(label, Path(path))


def parse_alias(text: str) -> Alias:
    name, root = _pair(text, "--alias")
    return Alias(name, Path(root))


def describe_source(path: Path, aliases: Sequence[Alias]) -> str:
    """``repo:relative/path`` under the first alias that covers ``path``, else the path as given."""
    return next((d for a in aliases if (d := a.describe(path)) is not None), str(path))


def load_predictions(path: Path) -> dict[str, str]:
    """``{page id: text}`` from any of the three prediction formats the paper's runs used."""
    if path.is_dir():
        return vendored_module("content_fidelity").load_run(path)
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    return vendored_module("score_wmb_rouge5").load_preds(str(path))


class NgramScorer:
    """ROUGE-N counts for one gold text against many predictions, checked against the harness floats."""

    def __init__(self) -> None:
        rouge5 = vendored_module("rouge5")
        self._jieba = rouge5.jieba
        self._create_ngrams = rouge5._create_ngrams
        self._score_ngrams = rouge5._score_ngrams
        self._harness = rouge5.calc_rouge_n_score

    def ngrams(self, text: str) -> Counter:
        return self._create_ngrams(self._jieba.lcut(text), NGRAM)

    def counts(self, gold: str, gold_ngrams: Counter, prediction: str, *, full_check: bool) -> RougeCounts:
        predicted = self.ngrams(prediction)
        counts = RougeCounts(
            overlap=sum(min(c, predicted[g]) for g, c in gold_ngrams.items()),
            gold=sum(gold_ngrams.values()),
            prediction=sum(predicted.values()),
            both_blank=not gold.strip() and not prediction.strip(),
        )
        mine = rouge_score(counts)
        expected = self._score_ngrams(gold_ngrams, predicted)
        if not counts.both_blank and (mine.precision, mine.recall, mine.f1) != tuple(expected):
            raise AssertionError(f"counts {counts} give {mine}, the harness {expected}")
        if full_check:
            harness = self._harness(gold, prediction, NGRAM)
            if (harness["prec"], harness["rec"], harness["f1"]) != (mine.precision, mine.recall, mine.f1):
                raise AssertionError(f"counts {counts} give {mine}, calc_rouge_n_score {harness}")
        return counts


def score_pages(
    benchmark: str,
    pages: Sequence[tuple[str, str]],
    runs: Sequence[Run],
    predictions: Mapping[str, Mapping[str, str]],
    *,
    fidelity: bool,
    aliases: Sequence[Alias] = (),
) -> PageScores:
    """Per-page statistics for every run over ``pages`` (``(page id, gold)`` pairs, in table order)."""
    scorer = NgramScorer()
    score_doc = vendored_module("content_fidelity").score_doc if fidelity else None
    gold_counts: list[int] = []
    per_run: dict[str, list[RougeCounts]] = {run.label: [] for run in runs}
    recall: dict[str, dict[str, list[float | None]]] = {run.label: {k: [] for k in FIDELITY_CATEGORIES} for run in runs}
    for index, (page_id, gold) in enumerate(pages):
        gold_ngrams = scorer.ngrams(gold)
        gold_counts.append(sum(gold_ngrams.values()))
        for run in runs:
            prediction = predictions[run.label].get(page_id, "")
            check = index % FULL_CHECK_EVERY == 0
            per_run[run.label].append(scorer.counts(gold, gold_ngrams, prediction, full_check=check))
            if score_doc is not None:
                doc = score_doc(gold, prediction)
                for category in FIDELITY_CATEGORIES:
                    recall[run.label][category].append(doc[category])
        if (index + 1) % 500 == 0:
            logger.info("%s: %d pages", benchmark, index + 1)
    systems = {}
    for run in runs:
        counts = per_run[run.label]
        texts = [predictions[run.label].get(page_id, "") for page_id, _ in pages]
        systems[run.label] = SystemPages(
            source=describe_source(run.path, aliases),
            overlap=tuple(c.overlap for c in counts),
            prediction_ngrams=tuple(c.prediction for c in counts),
            prediction_blank=frozenset(blank_indices(texts)),
            fidelity={k: tuple(v) for k, v in recall[run.label].items()} if fidelity else {},
        )
    return PageScores(
        benchmark=benchmark,
        ngram=NGRAM,
        page_ids=tuple(page_id for page_id, _ in pages),
        gold_ngrams=tuple(gold_counts),
        gold_blank=frozenset(blank_indices(gold for _, gold in pages)),
        systems=systems,
    )


def devset_pages(set412: Path, gold_md: Path) -> list[tuple[str, str]]:
    """The 412 scored devset pages in ``set412.json`` order, with their markdown gold."""
    return [(hid, (gold_md / f"{hid}.md").read_text(encoding="utf-8")) for hid in json.loads(set412.read_text())]


def webmainbench_pages(gold: Path) -> Iterator[tuple[str, str]]:
    """Every WebMainBench page in file order with its ``convert_main_content`` gold, streamed."""
    with gold.open(encoding="utf-8") as fh:
        for line in fh:
            row = json.loads(line)
            yield row["track_id"], row["convert_main_content"] or ""


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="benchmark", required=True)
    devset = sub.add_parser("devset")
    devset.add_argument("--set412", type=Path, required=True)
    devset.add_argument("--gold-md", type=Path, required=True)
    wmb = sub.add_parser("webmainbench")
    wmb.add_argument("--gold", type=Path, required=True)
    for p in (devset, wmb):
        p.add_argument("--run", type=parse_run, action="append", required=True, dest="runs")
        p.add_argument("--alias", type=parse_alias, action="append", default=[], dest="aliases")
        p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    predictions = {run.label: load_predictions(run.path) for run in args.runs}
    if args.benchmark == "devset":
        pages = devset_pages(args.set412, args.gold_md)
        scores = score_pages("devset", pages, args.runs, predictions, fidelity=True, aliases=args.aliases)
    else:
        pages = list(webmainbench_pages(args.gold))
        scores = score_pages("webmainbench", pages, args.runs, predictions, fidelity=False, aliases=args.aliases)
    write_page_scores(args.out, scores)
    logger.info("wrote %s (%d pages, %d runs)", args.out, len(scores.page_ids), len(args.runs))


if __name__ == "__main__":
    main()
