#!/usr/bin/env python3
"""
Run extractor benchmarks on article-extraction-benchmark dataset and write outputs.

This script uses the article-extraction-benchmark dataset from:
https://github.com/scrapinghub/article-extraction-benchmark

It evaluates article body extraction using 4-gram shingle matching,
computing F1 exactly the same way as the benchmark's evaluate.py.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import re
import statistics
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from dev.extractors import EXTRACTORS, get_extractor
from dev.extractors.dspy_model import DspyModelExtractor, PromptTemplate
from dev.extractors.extractor import ExtractionResult
from dev.inference.preprocessing import preprocess_html_for_extraction
from tqdm import tqdm


# -----------------------------------------------------------------------------
# F1 Evaluation Logic (directly from article-extraction-benchmark/evaluate.py)
# -----------------------------------------------------------------------------

_TOKEN_RE = re.compile(
    r"\w+", re.UNICODE | re.MULTILINE | re.IGNORECASE | re.DOTALL
)

TP_FP_FN = Tuple[float, float, float]


def _tokenize(text: str) -> List[str]:
    """Tokenize text into words using Unicode word matching."""
    return _TOKEN_RE.findall(text or "")


def _ngrams(text: str, n: int) -> List[Tuple[str, ...]]:
    """Generate n-grams (shingles) from tokenized text."""
    tokens = _tokenize(text)
    result = []
    for i in range(0, max(1, len(tokens) - n + 1)):
        shingle = tuple(tokens[i : i + n])
        if shingle:
            result.append(shingle)
    return result


def _all_shingles(text: str, ngram_n: int) -> Dict[Tuple[str, ...], int]:
    """Get all shingles with their counts."""
    return dict(Counter(_ngrams(text, ngram_n)))


def string_shingle_matching(true: str, pred: str, ngram_n: int = 4) -> TP_FP_FN:
    """
    Compute TP/FP/FN across shingles (joined ngrams).

    This is the exact same algorithm from article-extraction-benchmark/evaluate.py.
    Intended to be used for articleBody comparison, similar to the one used here
    (with shingles instead of tokens):
    https://moz.com/devblog/benchmarking-python-content-extraction-algorithms-dragnet-readability-goose-and-eatiht/
    """
    true_shingles = _all_shingles(true, ngram_n)
    pred_shingles = _all_shingles(pred, ngram_n)
    tp = fp = fn = 0.0
    for key in set(true_shingles) | set(pred_shingles):
        true_count = true_shingles.get(key, 0)
        pred_count = pred_shingles.get(key, 0)
        tp += min(true_count, pred_count)
        fp += max(0, pred_count - true_count)
        fn += max(0, true_count - pred_count)
    tp_fp_fn = [tp, fp, fn]
    s = sum(tp_fp_fn)
    # Normalize metrics so that longer texts do not have more weight.
    if s > 0:
        tp_fp_fn = [x / s for x in tp_fp_fn]
    return tuple(tp_fp_fn)  # type: ignore


def precision_score(tp: float, fp: float, fn: float) -> float:
    """Compute precision from TP/FP/FN."""
    if fp == fn == 0:
        return 1.0
    if tp == fp == 0:
        return 0.0
    return tp / (tp + fp)


def recall_score(tp: float, fp: float, fn: float) -> float:
    """Compute recall from TP/FP/FN."""
    if fp == fn == 0:
        return 1.0
    if tp == fn == 0:
        return 0.0
    return tp / (tp + fn)


def get_accuracy(true: str, pred: str) -> float:
    """Exact match accuracy (tokenized)."""
    return float(_tokenize(true) == _tokenize(pred))


def metrics_from_tp_fp_fns(tp_fp_fns: List[TP_FP_FN]) -> Dict[str, float]:
    """
    Compute aggregate metrics from per-document TP/FP/FN tuples.

    This matches the article-extraction-benchmark evaluation methodology:
    - Precision and recall are computed as means of per-document scores
    - F1 is computed as harmonic mean of those means
    """
    # Filter out documents with no positive predictions for precision
    precision = statistics.mean(
        [precision_score(tp, fp, fn) for tp, fp, fn in tp_fp_fns if tp + fp > 0]
    ) if any(tp + fp > 0 for tp, fp, fn in tp_fp_fns) else 0.0

    # Filter out documents with no ground truth positives for recall
    recall = statistics.mean(
        [recall_score(tp, fp, fn) for tp, fp, fn in tp_fp_fns if tp + fn > 0]
    ) if any(tp + fn > 0 for tp, fp, fn in tp_fp_fns) else 0.0

    # F1 as harmonic mean
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "f1": f1,
        "precision": precision,
        "recall": recall,
    }


def compute_bootstrap_metrics(
    tp_fp_fns: List[TP_FP_FN],
    accuracies: List[float],
    n_bootstrap: int = 1000,
    seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    Compute metrics with bootstrap confidence intervals.

    This matches the exact methodology from article-extraction-benchmark/evaluate.py.
    """
    if seed is not None:
        random.seed(seed)

    metrics: Dict[str, Any] = metrics_from_tp_fp_fns(tp_fp_fns)
    metrics["tp_fp_fns"] = tp_fp_fns
    metrics["accuracy"] = statistics.mean(accuracies) if accuracies else 0.0

    # Bootstrap estimates of confidence intervals
    b_values: Dict[str, List[float]] = {}
    for _ in range(n_bootstrap):
        n = len(tp_fp_fns)
        indices = [random.randint(0, n - 1) for _ in range(n)]
        b_metrics = metrics_from_tp_fp_fns([tp_fp_fns[i] for i in indices])
        for key in b_metrics:
            b_values.setdefault(key, []).append(b_metrics[key])
        b_values.setdefault("accuracy", []).append(
            statistics.mean([accuracies[i] for i in indices])
        )

    for key, values in sorted(b_values.items()):
        metrics[f"{key}_std"] = statistics.stdev(values) if len(values) > 1 else 0.0

    return metrics


# -----------------------------------------------------------------------------
# Extractor Runner
# -----------------------------------------------------------------------------


@dataclass
class ExtractorRunner:
    """Tracks state for a single extractor during benchmark run."""
    name: str
    label: str
    extractor_key: str
    extractor: Optional[object]
    extractor_kwargs: dict
    output_template: str
    file_index: int = 1
    lines: list[str] = field(default_factory=list)
    tp_fp_fns: list[TP_FP_FN] = field(default_factory=list)
    accuracies: list[float] = field(default_factory=list)
    stats: dict = field(
        default_factory=lambda: {
            "time": 0.0,
            "documents": 0,
            "workers": 1,
            "parallel": False,
            "context_truncated_count": 0,
            "extraction_failed_count": 0,
            "truncation_limits": {},  # {limit_chars: count}
        }
    )


WORKER_EXTRACTOR = None


def init_worker(extractor_name: str, extractor_kwargs: dict) -> None:
    """Initialize extractor in worker process."""
    global WORKER_EXTRACTOR
    WORKER_EXTRACTOR = get_extractor(extractor_name, **extractor_kwargs)


def extract_payload(text: str) -> ExtractionResult:
    """Extract text using the worker's extractor, with truncation metadata."""
    if WORKER_EXTRACTOR is None:
        return ExtractionResult(text=None)
    return WORKER_EXTRACTOR.extract_with_metadata(text)


# -----------------------------------------------------------------------------
# CLI and Main
# -----------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark extractors using article-extraction-benchmark dataset."
    )
    parser.add_argument(
        "--benchmark_dir",
        default=os.path.join("submodules", "article-extraction-benchmark"),
        help="Path to article-extraction-benchmark repo (default: submodules/article-extraction-benchmark).",
    )
    parser.add_argument(
        "--output_dir",
        default=os.path.join("static", "article_extraction_jsonl"),
        help="Directory to write JSONL.GZ outputs.",
    )
    parser.add_argument(
        "--csv_dir",
        default=None,
        help="Directory to append per-extractor CSV metrics (default: <output_dir>/csv).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of worker processes per extractor.",
    )
    parser.add_argument(
        "--documents_per_jsonl",
        type=int,
        default=None,
        help="Number of documents per JSONL file.",
    )
    parser.add_argument(
        "--extractors",
        default="raw_html,resiliparse,trafilatura",
        help="Comma-separated extractors to run (e.g. raw_html,resiliparse).",
    )
    parser.add_argument(
        "--model_name",
        action="append",
        default=[],
        help="DSPy model name (repeatable for multiple models).",
    )
    parser.add_argument(
        "--model_module",
        choices=["predict", "cot"],
        default="predict",
        help="DSPy module type for extractor=dspy.",
    )
    parser.add_argument(
        "--model_prompt",
        choices=[prompt.name.lower() for prompt in PromptTemplate],
        default=PromptTemplate.BASIC.name.lower(),
        help="Prompt template for extractor=dspy.",
    )
    parser.add_argument(
        "--model_kw",
        action="append",
        default=[],
        help="DSPy LM kwarg as key=value (repeatable).",
    )
    parser.add_argument(
        "--preprocess_body",
        action="store_true",
        help=(
            "Preprocess HTML for extraction: strip <script> tags and keep only "
            "<body> contents (mirrors run_ctrl_bench.py --preprocess_body)."
        ),
    )
    parser.add_argument(
        "--spec_as_input",
        action="store_true",
        help=(
            "Pass the prompt as a DSPy input field (extraction_spec) instead of "
            "baking it into the signature docstring (mirrors run_ctrl_bench.py "
            "--spec_as_input). Only affects --extractors dspy."
        ),
    )
    parser.add_argument(
        "--exclude_gold",
        action="store_true",
        help="Do not write the gold-standard output.",
    )
    parser.add_argument(
        "--skip_records",
        type=int,
        default=0,
        help="Skip this many records before processing.",
    )
    parser.add_argument(
        "--max_records",
        type=int,
        default=None,
        help="Stop after this many records.",
    )
    parser.add_argument(
        "--n_bootstrap",
        type=int,
        default=1000,
        help="Number of bootstrap samples for confidence intervals.",
    )
    parser.add_argument(
        "--bootstrap_seed",
        type=int,
        default=42,
        help="Seed for bootstrap sampling (for reproducibility).",
    )
    return parser.parse_args()


def parse_model_kwargs(values: list[str]) -> dict:
    """Parse model kwargs from command line arguments."""
    model_kwargs: dict = {}
    for item in values:
        if "=" not in item:
            raise SystemExit(f"Invalid model kwarg (expected key=value): {item}")
        key, raw_value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"Invalid model kwarg (empty key): {item}")
        raw_value = raw_value.strip()
        try:
            value = json.loads(raw_value)
        except json.JSONDecodeError:
            value = raw_value
        model_kwargs[key] = value
    return model_kwargs


def _slugify(value: str) -> str:
    """Create a filesystem-safe slug from a string."""
    cleaned = "".join(ch if ch.isalnum() or ch in {"-", "."} else "-" for ch in value)
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return cleaned.strip("-")


def append_metrics_csv(csv_dir: str, label: str, row: dict) -> None:
    """Append metrics to a CSV file for the given extractor."""
    os.makedirs(csv_dir, exist_ok=True)
    filename = f"{_slugify(label) or 'extractor'}.csv"
    path = os.path.join(csv_dir, filename)
    write_header = not os.path.exists(path)
    fieldnames = list(row.keys())
    with open(path, "a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def build_extractor_label(
    extractor_name: str,
    extractor: object,
    preprocess_body: bool = False,
    spec_as_input: bool = False,
) -> str:
    """Build a descriptive label for an extractor."""
    if extractor_name != "model":
        # Even for baselines, record preprocessing in the label so CSVs are
        # disambiguated when comparing preprocessed vs raw runs.
        parts = [extractor_name]
        if preprocess_body:
            parts.append("preproc-body")
        return "--".join(parts)
    metadata = extractor.metadata() if hasattr(extractor, "metadata") else {}
    model = _slugify(str(metadata.get("model") or "model"))
    module = _slugify(str(metadata.get("module") or "module"))
    prompt = _slugify(str(metadata.get("prompt") or "prompt"))
    lm_kwargs = metadata.get("lm_kwargs") or {}
    parts = [extractor_name, model, module, prompt]
    if isinstance(lm_kwargs, dict):
        reasoning_effort = lm_kwargs.get("reasoning_effort")
        if reasoning_effort:
            parts.append(f"reasoning-effort-{_slugify(str(reasoning_effort))}")
        else:
            for key in sorted(lm_kwargs.keys()):
                value = _slugify(str(lm_kwargs[key]))
                parts.append(f"{_slugify(str(key))}-{value}")
    if preprocess_body:
        parts.append("preproc-body")
    if spec_as_input:
        parts.append("spec-as-input")
    return "--".join(part for part in parts if part)


def build_output_template(
    output_dir: str,
    chunked: bool,
    extractor_label: str,
) -> str:
    """Build the output file path template for an extractor."""
    suffix = f"article_extraction_{extractor_label}"
    if chunked:
        return os.path.join(output_dir, f"{suffix}_{{}}.jsonl.gz")
    return os.path.join(output_dir, f"{suffix}.jsonl.gz")


def write_output(output_path: str, lines: list[str]) -> None:
    """Write lines to a gzipped JSONL file."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with gzip.open(output_path, "wt", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


def load_ground_truth(benchmark_dir: str) -> dict:
    """Load ground truth from article-extraction-benchmark."""
    path = os.path.join(benchmark_dir, "ground-truth.json")
    if not os.path.isfile(path):
        raise SystemExit(f"Ground truth not found: {path}")
    with open(path, "r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise SystemExit("ground-truth.json must be a JSON object.")
    return data


def load_html_file(html_dir: str, item_id: str) -> Optional[str]:
    """Load HTML content from a gzipped file."""
    path = os.path.join(html_dir, f"{item_id}.html.gz")
    if not os.path.isfile(path):
        return None
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return handle.read()


def iter_benchmark_items(
    ground_truth: dict,
) -> Iterable[Tuple[str, str, str]]:
    """
    Iterate over benchmark items.

    Yields (item_id, article_body, url) tuples.
    """
    for item_id in sorted(ground_truth.keys()):
        item = ground_truth[item_id]
        article_body = item.get("articleBody", "")
        url = item.get("url", "")
        yield item_id, article_body, url


def main() -> int:
    args = parse_args()

    # Validate benchmark directory
    html_dir = os.path.join(args.benchmark_dir, "html")
    if not os.path.isdir(html_dir):
        raise SystemExit(f"HTML directory not found: {html_dir}")

    ground_truth = load_ground_truth(args.benchmark_dir)
    include_gold = not args.exclude_gold
    csv_dir = args.csv_dir or os.path.join(args.output_dir, "csv")

    # Parse extractors
    extractor_names = [
        name.strip() for name in args.extractors.split(",") if name.strip()
    ]
    extractor_names = list(dict.fromkeys(extractor_names))
    if args.model_name and "dspy" not in extractor_names:
        extractor_names.append("dspy")

    # Build extractor runners
    extractors: list[ExtractorRunner] = []
    if include_gold:
        gold_label = "gold"
        output_template = build_output_template(
            args.output_dir, args.documents_per_jsonl is not None, gold_label
        )
        extractors.append(
            ExtractorRunner(
                name="gold",
                label=gold_label,
                extractor_key="gold",
                extractor=None,
                extractor_kwargs={},
                output_template=output_template,
            )
        )

    for name in extractor_names:
        if name not in EXTRACTORS:
            raise SystemExit(f"Unknown extractor: {name}")
        if name == "dspy":
            if not args.model_name:
                raise SystemExit("--model_name is required when using extractor=dspy")
            for model_name in args.model_name:
                prompt_enum = PromptTemplate[args.model_prompt.upper()]
                if args.spec_as_input:
                    # Spec passed as input field; signature docstring stays fixed.
                    # We still record the prompt name in metadata via the extractor.
                    extractor_kwargs = {
                        "model_name": model_name,
                        "module": args.model_module,
                        "prompt": prompt_enum,  # for metadata reporting only
                        "lm_kwargs": parse_model_kwargs(args.model_kw),
                        "spec_as_input": prompt_enum.value,
                    }
                else:
                    extractor_kwargs = {
                        "model_name": model_name,
                        "module": args.model_module,
                        "prompt": prompt_enum,
                        "lm_kwargs": parse_model_kwargs(args.model_kw),
                    }
                extractor = get_extractor(name, **extractor_kwargs)
                base_name = "model"
                label = build_extractor_label(
                    base_name,
                    extractor,
                    preprocess_body=args.preprocess_body,
                    spec_as_input=args.spec_as_input,
                )
                output_template = build_output_template(
                    args.output_dir,
                    args.documents_per_jsonl is not None,
                    label,
                )
                extractors.append(
                    ExtractorRunner(
                        name=base_name,
                        label=label,
                        extractor_key=name,
                        extractor=extractor,
                        extractor_kwargs=extractor_kwargs,
                        output_template=output_template,
                    )
                )
        else:
            extractor = get_extractor(name)
            label = build_extractor_label(
                name,
                extractor,
                preprocess_body=args.preprocess_body,
                spec_as_input=False,
            )
            output_template = build_output_template(
                args.output_dir,
                args.documents_per_jsonl is not None,
                label,
            )
            extractors.append(
                ExtractorRunner(
                    name=name,
                    label=label,
                    extractor_key=name,
                    extractor=extractor,
                    extractor_kwargs={},
                    output_template=output_template,
                )
            )

    # Load records
    start_time = time.time()
    run_id = f"{int(start_time)}-article-extraction"
    run_timestamp = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(start_time))
    skipped = 0
    missing_html: list[str] = []
    records: list[Tuple[str, str, str, str]] = []  # (item_id, gold_text, url, html)

    print("Loading benchmark records...")
    for item_id, article_body, url in tqdm(
        iter_benchmark_items(ground_truth),
        total=len(ground_truth),
        desc="Loading records",
        unit="page",
    ):
        if skipped < max(args.skip_records, 0):
            skipped += 1
            continue
        if args.max_records is not None and len(records) >= max(args.max_records, 0):
            break

        html_text = load_html_file(html_dir, item_id)
        if html_text is None:
            missing_html.append(item_id)
            continue

        if args.preprocess_body:
            html_text = preprocess_html_for_extraction(html_text)

        records.append((item_id, article_body, url, html_text))

    processed = len(records)
    workers = max(args.workers, 1)
    if args.preprocess_body:
        print(
            "Preprocess: stripped <script> tags and kept <body> content for extraction"
        )

    # Run each extractor
    for runner in extractors:
        extract_start = time.time()
        runner.stats["workers"] = workers
        runner.stats["parallel"] = workers > 1
        if runner.name == "gold":
            # Gold extractor just returns the ground truth
            results = [
                ExtractionResult(text=gold_text) for _, gold_text, _, _ in records
            ]
            runner.stats["workers"] = 1
            runner.stats["parallel"] = False
        elif workers == 1:
            results = []
            for _, _, _, html_text in tqdm(
                records,
                total=processed,
                desc=f"Extracting ({runner.label})",
                unit="page",
            ):
                if runner.extractor:
                    results.append(runner.extractor.extract_with_metadata(html_text))
                else:
                    results.append(ExtractionResult(text=None))
        else:
            with ProcessPoolExecutor(
                max_workers=workers,
                initializer=init_worker,
                initargs=(runner.extractor_key, runner.extractor_kwargs),
            ) as executor:
                results = list(
                    tqdm(
                        executor.map(extract_payload, [r[3] for r in records]),
                        total=processed,
                        desc=f"Extracting ({runner.label})",
                        unit="page",
                    )
                )
        runner.stats["time"] += time.time() - extract_start

        # Score results using shingle matching
        for (item_id, gold_text, url, _), result in tqdm(
            zip(records, results),
            total=processed,
            desc=f"Scoring ({runner.label})",
            unit="page",
        ):
            # Tally truncation stats (gold extractor wraps strings in ExtractionResult
            # with no truncation, so this is a no-op for gold).
            if result.context_truncated:
                runner.stats["context_truncated_count"] += 1
                limit_key = str(result.truncation_limit)
                runner.stats["truncation_limits"][limit_key] = (
                    runner.stats["truncation_limits"].get(limit_key, 0) + 1
                )
            if runner.name != "gold" and result.text is None:
                runner.stats["extraction_failed_count"] += 1

            pred_text = result.text if result.text is not None else ""
            gold_text = gold_text or ""

            # Compute TP/FP/FN using shingle matching
            tp_fp_fn = string_shingle_matching(true=gold_text, pred=pred_text)
            runner.tp_fp_fns.append(tp_fp_fn)

            # Compute accuracy (exact match)
            accuracy = get_accuracy(true=gold_text, pred=pred_text)
            runner.accuracies.append(accuracy)

            runner.stats["documents"] += 1

            # Build JSONL record
            metadata = {
                "item_id": item_id,
                "url": url,
                "tp_fp_fn": list(tp_fp_fn),
                "accuracy": accuracy,
                "context_truncated": bool(result.context_truncated),
                "truncation_limit": result.truncation_limit,
                "original_input_length": result.original_input_length,
                "actual_input_length": result.actual_input_length,
            }
            data = {
                "text": pred_text,
                "gold_text": gold_text,
                "metadata": metadata,
            }
            if runner.name == "gold":
                data["extractor"] = {"name": "gold", "label": "gold"}
            elif runner.extractor:
                extractor_metadata = runner.extractor.metadata()
                data["extractor"] = {
                    "name": runner.name,
                    "label": runner.label,
                    **(extractor_metadata or {}),
                }
            runner.lines.append(json.dumps(data))

            # Write chunked output if needed
            if (
                args.documents_per_jsonl is not None
                and len(runner.lines) >= args.documents_per_jsonl
            ):
                output_path = runner.output_template.format(runner.file_index)
                write_output(output_path, runner.lines)
                runner.file_index += 1
                runner.lines = []

    # Write remaining output
    for runner in extractors:
        if runner.lines:
            output_path = (
                runner.output_template.format(runner.file_index)
                if args.documents_per_jsonl
                else runner.output_template
            )
            write_output(output_path, runner.lines)

    # Compute final metrics and write outputs
    any_parallel = any(r.stats.get("parallel", False) for r in extractors)
    summary = {
        "documents": processed,
        "skipped": skipped,
        "missing_html": missing_html,
        "n_bootstrap": args.n_bootstrap,
        "workers": workers,
        "any_parallel": any_parallel,
        "extractors": [],
    }

    for runner in extractors:
        # Compute metrics with bootstrap confidence intervals
        metrics = compute_bootstrap_metrics(
            runner.tp_fp_fns,
            runner.accuracies,
            n_bootstrap=args.n_bootstrap,
            seed=args.bootstrap_seed,
        )

        # Don't include the raw tp_fp_fns in summary (too large)
        metrics_summary = {k: v for k, v in metrics.items() if k != "tp_fp_fns"}

        summary["extractors"].append(
            {
                "label": runner.label,
                "name": runner.name,
                "stats": runner.stats,
                **metrics_summary,
            }
        )

        # Build CSV row
        extractor_meta = {}
        if runner.extractor and hasattr(runner.extractor, "metadata"):
            extractor_meta = runner.extractor.metadata() or {}

        # Calculate timing metrics
        extraction_time = runner.stats["time"]
        docs = runner.stats["documents"]
        time_per_doc = extraction_time / docs if docs > 0 else 0.0
        was_parallel = runner.stats.get("parallel", False)
        num_workers = runner.stats.get("workers", 1)
        
        # Estimate sequential time if run in parallel
        # Note: This is an approximation - actual sequential time may differ
        # due to overhead, caching, and other factors
        estimated_sequential_time = extraction_time * num_workers if was_parallel else extraction_time

        csv_row = {
            "run_id": run_id,
            "timestamp": run_timestamp,
            "benchmark_dir": args.benchmark_dir,
            "output_dir": args.output_dir,
            "extractor_label": runner.label,
            "extractor_name": runner.name,
            "documents": runner.stats["documents"],
            "f1": metrics["f1"],
            "f1_std": metrics.get("f1_std", 0.0),
            "precision": metrics["precision"],
            "precision_std": metrics.get("precision_std", 0.0),
            "recall": metrics["recall"],
            "recall_std": metrics.get("recall_std", 0.0),
            "accuracy": metrics["accuracy"],
            "accuracy_std": metrics.get("accuracy_std", 0.0),
            "time_seconds": extraction_time,
            "time_per_doc_seconds": time_per_doc,
            "estimated_sequential_time_seconds": estimated_sequential_time,
            "workers": num_workers,
            "parallel": was_parallel,
            "n_bootstrap": args.n_bootstrap,
            "model": extractor_meta.get("model", ""),
            "module": extractor_meta.get("module", ""),
            "prompt": extractor_meta.get("prompt", ""),
            "lm_kwargs": json.dumps(extractor_meta.get("lm_kwargs", {})),
            "preprocess_body": args.preprocess_body,
            "spec_as_input": args.spec_as_input,
            "context_truncated_count": runner.stats.get("context_truncated_count", 0),
            "extraction_failed_count": runner.stats.get("extraction_failed_count", 0),
            "truncation_limits": json.dumps(runner.stats.get("truncation_limits", {})),
        }
        append_metrics_csv(csv_dir, runner.label, csv_row)

    # Write summary
    summary_path = os.path.join(args.output_dir, "article_extraction_summary.json")
    os.makedirs(args.output_dir, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)

    # Print results in the same format as article-extraction-benchmark
    duration = time.time() - start_time
    print(f"\nProcessed documents: {processed} (skipped {skipped})")
    if missing_html:
        print(f"Missing HTML files: {len(missing_html)}")
    print(f"Summary written to: {summary_path}")
    print(f"Total wall-clock time: {duration:.2f}s")
    
    # Print timing warning if parallel execution was used
    if any_parallel:
        print(f"\n[!] WARNING: Parallel execution was used (workers={workers}).")
        print("    Wall-clock times below reflect parallel execution.")
        print("    'Est. Seq.' column shows estimated sequential time (wall × workers).")
        print("    Actual sequential time may differ due to overhead, caching, etc.\n")
    else:
        print()

    # Print results table with timing
    if any_parallel:
        print(f"{'Extractor':<20} {'F1':<13}  {'precision':<13}  {'recall':<13}  {'Time (s)':<10}  {'ms/doc':<8}  {'Est. Seq.':<10}  {'Workers':<7}")
    else:
        print(f"{'Extractor':<20} {'F1':<13}  {'precision':<13}  {'recall':<13}  {'Time (s)':<10}  {'ms/doc':<8}")
    
    for entry in summary["extractors"]:
        f1 = entry["f1"]
        f1_std = entry.get("f1_std", 0.0)
        precision = entry["precision"]
        precision_std = entry.get("precision_std", 0.0)
        recall = entry["recall"]
        recall_std = entry.get("recall_std", 0.0)
        
        # Timing info
        ext_time = entry["stats"]["time"]
        docs = entry["stats"]["documents"]
        was_parallel = entry["stats"].get("parallel", False)
        num_workers = entry["stats"].get("workers", 1)
        ms_per_doc = (ext_time / docs * 1000) if docs > 0 else 0.0
        est_seq_time = ext_time * num_workers if was_parallel else ext_time
        
        if any_parallel:
            worker_str = f"{num_workers}" + ("*" if was_parallel else "")
            print(
                f"{entry['label']:<20} "
                f"{f1:.3f} ± {f1_std:.3f}  "
                f"{precision:.3f} ± {precision_std:.3f}  "
                f"{recall:.3f} ± {recall_std:.3f}  "
                f"{ext_time:<10.2f}  "
                f"{ms_per_doc:<8.1f}  "
                f"{est_seq_time:<10.2f}  "
                f"{worker_str:<7}"
            )
        else:
            print(
                f"{entry['label']:<20} "
                f"{f1:.3f} ± {f1_std:.3f}  "
                f"{precision:.3f} ± {precision_std:.3f}  "
                f"{recall:.3f} ± {recall_std:.3f}  "
                f"{ext_time:<10.2f}  "
                f"{ms_per_doc:<8.1f}"
            )
    
    # Print timing notes
    print("\nTiming Notes:")
    print("  - 'Time (s)' = wall-clock extraction time (excludes scoring/bootstrap)")
    print("  - 'ms/doc' = milliseconds per document (wall-clock / num_docs)")
    if any_parallel:
        print("  - 'Est. Seq.' = estimated sequential time (wall-clock × workers)")
        print("  - Workers marked with '*' indicate parallel execution was used")

    # Print context-window truncation summary
    print("\nContext-window truncation:")
    for runner in extractors:
        if runner.name == "gold":
            continue
        truncated = runner.stats.get("context_truncated_count", 0)
        failed = runner.stats.get("extraction_failed_count", 0)
        limits = runner.stats.get("truncation_limits", {})
        if truncated == 0 and failed == 0:
            print(
                f"  {runner.label}: clean "
                f"(0 truncated, 0 failed / {processed} docs)"
            )
        else:
            limit_str = ", ".join(
                f"{k} chars: {v}" for k, v in sorted(limits.items())
            )
            print(
                f"  {runner.label}: {truncated}/{processed} truncated "
                f"({limit_str}), {failed} extraction failures"
            )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
