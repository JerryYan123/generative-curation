#!/usr/bin/env python3
"""
Re-score the article-extraction benchmark on a subset of documents,
defined by removing all docs that triggered the truncation ladder for one or
more selected extractors.

This enables fair comparisons across extractors with different context windows:
pick the smallest-context extractor (e.g. qwen3-8b at 32k tokens), mark all of
its truncated docs as out-of-subset, then re-score every extractor on what
remains. The "qwen-set" is the same fixed subset for every extractor in the
table.

Failure semantics:
- Truncation removes a doc from the subset entirely (cannot fairly compare).
- Extraction failures (text="" but no truncation flag) STAY in the subset and
  contribute zero TP. These reflect real model failure modes that should not
  be swept under the rug.

The script reads the gzipped JSONL outputs already written by
benchmark_article_extraction.py and recomputes precision/recall/F1 with
bootstrap CIs over the subset. No re-extraction is performed.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

# Project root on path so we can import scoring helpers from the benchmark script.
sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.benchmark_article_extraction import (  # noqa: E402
    compute_bootstrap_metrics,
)


def latex_escape(value: str) -> str:
    """Escape a string for safe inclusion in a LaTeX table cell."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    for key, repl in replacements.items():
        value = value.replace(key, repl)
    return value


def write_latex_table(path: Path, results: list[dict], subset_size: int) -> None:
    """
    Write a LaTeX table sorted ascending by F1 (matches existing convention
    used by article_extraction_table.tex).

    Format: lcccc — Method, Precision, Recall, F1, Fails
    F1 includes ± std for visibility into bootstrap uncertainty.
    """
    sorted_results = sorted(results, key=lambda r: r.get("f1", 0.0))

    lines = [
        r"% Subset size: " + str(subset_size) + " docs",
        r"\begin{tabular}{lcccc}",
        r"\toprule",
        r"Method & Precision & Recall & F1 & Fails \\",
        r"\midrule",
    ]
    for r in sorted_results:
        label = r["label"]
        precision = r.get("precision", 0.0)
        precision_std = r.get("precision_std", 0.0)
        recall = r.get("recall", 0.0)
        recall_std = r.get("recall_std", 0.0)
        f1 = r.get("f1", 0.0)
        f1_std = r.get("f1_std", 0.0)
        fails = r.get("failures_within_subset", 0)
        lines.append(
            f"{latex_escape(label)} & "
            f"{precision:.3f} $\\pm$ {precision_std:.3f} & "
            f"{recall:.3f} $\\pm$ {recall_std:.3f} & "
            f"{f1:.3f} $\\pm$ {f1_std:.3f} & "
            f"{fails} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    output = "\n".join(lines) + "\n"
    with path.open("w", encoding="utf-8") as fh:
        fh.write(output)


def load_jsonl_records(path: Path) -> list[dict]:
    """Load all records from a gzipped JSONL file."""
    records: list[dict] = []
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def discover_extractors(jsonl_dir: Path) -> dict[str, list[dict]]:
    """
    Find all article_extraction_*.jsonl.gz files in jsonl_dir and load them.

    Returns a dict mapping extractor label -> list of records. The label comes
    from the first record's `extractor.label` field.
    """
    extractors: dict[str, list[dict]] = {}
    for path in sorted(jsonl_dir.glob("article_extraction_*.jsonl.gz")):
        records = load_jsonl_records(path)
        if not records:
            continue
        label = records[0].get("extractor", {}).get("label")
        if not label:
            print(
                f"WARN: skipping {path.name}: no extractor label in records",
                file=sys.stderr,
            )
            continue
        if label in extractors:
            print(
                f"WARN: duplicate extractor label '{label}' from {path.name}; "
                f"keeping the first occurrence.",
                file=sys.stderr,
            )
            continue
        extractors[label] = records
    return extractors


def build_subset(
    define_from: list[str],
    extractors: dict[str, list[dict]],
) -> tuple[set[str], dict[str, dict]]:
    """
    Build the truncation-safe subset.

    Returns:
        - subset_ids: set of item_ids that remain after removal
        - diagnostics: per-defining-extractor breakdown of what was removed
    """
    missing = [label for label in define_from if label not in extractors]
    if missing:
        available = "\n  ".join(sorted(extractors.keys()))
        raise SystemExit(
            "ERROR: --define_subset_from labels not found.\n"
            f"  missing: {missing}\n"
            f"  available:\n  {available}"
        )

    # Verify each definer has truncation metadata.
    for label in define_from:
        records = extractors[label]
        if not records:
            raise SystemExit(f"ERROR: extractor '{label}' has no records.")
        sample_md = records[0].get("metadata", {})
        if "context_truncated" not in sample_md:
            raise SystemExit(
                f"ERROR: extractor '{label}' has records without "
                "context_truncated metadata. Re-run the benchmark with the "
                "current scripts to populate truncation flags before using it "
                "as a subset definer."
            )

    # Universe of doc ids = union across all extractors that have item_ids.
    all_ids: set[str] = set()
    for records in extractors.values():
        for rec in records:
            item_id = rec.get("metadata", {}).get("item_id")
            if item_id:
                all_ids.add(item_id)

    # Docs truncated by ANY definer get removed.
    truncated_ids: set[str] = set()
    diagnostics: dict[str, dict] = {}
    for label in define_from:
        records = extractors[label]
        label_truncated: list[str] = []
        limit_breakdown: dict[str, int] = {}
        for rec in records:
            md = rec.get("metadata", {})
            item_id = md.get("item_id")
            if not item_id:
                continue
            if md.get("context_truncated"):
                truncated_ids.add(item_id)
                label_truncated.append(item_id)
                lim = str(md.get("truncation_limit"))
                limit_breakdown[lim] = limit_breakdown.get(lim, 0) + 1
        diagnostics[label] = {
            "truncated_count": len(label_truncated),
            "truncated_ids": sorted(label_truncated),
            "truncation_limit_breakdown": limit_breakdown,
        }

    subset_ids = all_ids - truncated_ids
    return subset_ids, diagnostics


def score_extractor_on_subset(
    label: str,
    records: list[dict],
    subset_ids: set[str],
    n_bootstrap: int,
    seed: int,
) -> dict:
    """Recompute metrics for one extractor over the subset."""
    tp_fp_fns: list[tuple[float, float, float]] = []
    accuracies: list[float] = []
    failures_within_subset = 0
    truncated_within_subset = 0  # should always be 0 by construction; sanity check
    docs_in_subset = 0
    docs_total = 0

    for rec in records:
        md = rec.get("metadata", {})
        item_id = md.get("item_id")
        if not item_id:
            continue
        docs_total += 1
        if item_id not in subset_ids:
            continue
        docs_in_subset += 1

        tp_fp_fn_raw = md.get("tp_fp_fn", [0, 0, 0])
        if not isinstance(tp_fp_fn_raw, (list, tuple)) or len(tp_fp_fn_raw) != 3:
            raise SystemExit(
                f"ERROR: extractor '{label}' record {item_id} missing/malformed "
                f"tp_fp_fn: {tp_fp_fn_raw!r}"
            )
        tp_fp_fns.append(tuple(float(x) for x in tp_fp_fn_raw))
        accuracies.append(float(md.get("accuracy", 0.0)))

        text = rec.get("text", "") or ""
        is_truncated = bool(md.get("context_truncated"))
        if is_truncated:
            truncated_within_subset += 1
        if not text.strip() and not is_truncated:
            failures_within_subset += 1

    if not tp_fp_fns:
        return {
            "label": label,
            "docs_in_subset": 0,
            "docs_total": docs_total,
            "failures_within_subset": 0,
            "truncated_within_subset": 0,
            "f1": 0.0,
            "precision": 0.0,
            "recall": 0.0,
            "accuracy": 0.0,
        }

    metrics = compute_bootstrap_metrics(
        tp_fp_fns, accuracies, n_bootstrap=n_bootstrap, seed=seed
    )
    metrics.pop("tp_fp_fns", None)  # too large for summary

    return {
        "label": label,
        "docs_in_subset": docs_in_subset,
        "docs_total": docs_total,
        "failures_within_subset": failures_within_subset,
        "truncated_within_subset": truncated_within_subset,
        **metrics,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-score the article-extraction benchmark on a truncation-safe "
            "subset of documents."
        ),
    )
    parser.add_argument(
        "--jsonl_dir",
        default=os.path.join("static", "article_extraction_jsonl"),
        help="Directory containing article_extraction_*.jsonl.gz files.",
    )
    parser.add_argument(
        "--define_subset_from",
        action="append",
        default=[],
        help=(
            "Extractor label whose truncated docs define what gets REMOVED "
            "from the subset. Repeatable; the union of truncated docs from "
            "all listed extractors is removed. REQUIRED — no default to avoid "
            "silent surprises. Tip: use the qwen3 (32k context) extractor "
            "label as the canonical subset definer."
        ),
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help=(
            "Where to write subset summary JSON + CSV. Defaults to "
            "<jsonl_dir>/subsets/<subset_id>/."
        ),
    )
    parser.add_argument(
        "--n_bootstrap",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--bootstrap_seed",
        type=int,
        default=42,
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.define_subset_from:
        raise SystemExit(
            "ERROR: --define_subset_from is required (repeatable). Pass one "
            "or more extractor labels whose truncated docs define what gets "
            "REMOVED from the subset.\n\n"
            "Tip: pass the qwen3 (32k context) extractor label as the "
            "canonical subset definer for fair cross-context comparisons."
        )

    jsonl_dir = Path(args.jsonl_dir)
    if not jsonl_dir.is_dir():
        raise SystemExit(f"jsonl_dir not found: {jsonl_dir}")

    print(f"Loading extractors from {jsonl_dir}/")
    extractors = discover_extractors(jsonl_dir)
    if not extractors:
        raise SystemExit(f"No JSONL files found in {jsonl_dir}")
    print(f"Found {len(extractors)} extractors:")
    for label in sorted(extractors.keys()):
        print(f"  - {label}")

    print("\nBuilding subset...")
    subset_ids, diagnostics = build_subset(args.define_subset_from, extractors)
    total_docs = max(len(records) for records in extractors.values())
    removed_count = total_docs - len(subset_ids)

    subset_key = "+".join(sorted(args.define_subset_from))
    subset_hash = hashlib.md5(subset_key.encode("utf-8")).hexdigest()[:8]
    subset_id = f"truncation_safe_{subset_hash}"

    output_dir = (
        Path(args.output_dir) if args.output_dir
        else jsonl_dir / "subsets" / subset_id
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Subset id: {subset_id}")
    print(
        f"Subset size: {len(subset_ids)} / {total_docs} docs "
        f"({removed_count} removed)"
    )
    for label, diag in diagnostics.items():
        breakdown_pairs = sorted(diag["truncation_limit_breakdown"].items())
        breakdown = ", ".join(f"{k} chars: {v}" for k, v in breakdown_pairs)
        print(f"  Defined by: {label}")
        print(
            f"    Removed {diag['truncated_count']} truncated docs"
            + (f" ({breakdown})" if breakdown else "")
        )

    print("\nScoring extractors on subset...")
    results = []
    for label in sorted(extractors.keys()):
        result = score_extractor_on_subset(
            label,
            extractors[label],
            subset_ids,
            n_bootstrap=args.n_bootstrap,
            seed=args.bootstrap_seed,
        )
        results.append(result)

    summary = {
        "subset_id": subset_id,
        "subset_key": subset_key,
        "subset_definer_labels": args.define_subset_from,
        "subset_size": len(subset_ids),
        "total_docs": total_docs,
        "removed_count": removed_count,
        "subset_diagnostics": diagnostics,
        "extractors": results,
        "n_bootstrap": args.n_bootstrap,
    }
    summary_path = output_dir / "subset_summary.json"
    with summary_path.open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nWrote summary: {summary_path}")

    csv_path = output_dir / "subset_metrics.csv"
    fieldnames = [
        "subset_id",
        "subset_size",
        "extractor_label",
        "docs_in_subset",
        "failures_within_subset",
        "f1",
        "f1_std",
        "precision",
        "precision_std",
        "recall",
        "recall_std",
        "accuracy",
        "accuracy_std",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            writer.writerow(
                {
                    "subset_id": subset_id,
                    "subset_size": len(subset_ids),
                    "extractor_label": r["label"],
                    "docs_in_subset": r["docs_in_subset"],
                    "failures_within_subset": r["failures_within_subset"],
                    "f1": r["f1"],
                    "f1_std": r.get("f1_std", 0.0),
                    "precision": r["precision"],
                    "precision_std": r.get("precision_std", 0.0),
                    "recall": r["recall"],
                    "recall_std": r.get("recall_std", 0.0),
                    "accuracy": r["accuracy"],
                    "accuracy_std": r.get("accuracy_std", 0.0),
                }
            )
    print(f"Wrote CSV: {csv_path}")

    latex_path = output_dir / "subset_metrics.tex"
    write_latex_table(latex_path, results, len(subset_ids))
    print(f"Wrote LaTeX: {latex_path}")

    # Comparison table.
    print(f"\nSubset scores ({len(subset_ids)} docs):")
    header = (
        f"{'Extractor':<70}  {'F1':<13}  {'precision':<13}  "
        f"{'recall':<13}  {'fails':<6}"
    )
    print(header)
    for r in results:
        print(
            f"{r['label']:<70}  "
            f"{r['f1']:.3f} ± {r.get('f1_std', 0.0):.3f}  "
            f"{r['precision']:.3f} ± {r.get('precision_std', 0.0):.3f}  "
            f"{r['recall']:.3f} ± {r.get('recall_std', 0.0):.3f}  "
            f"{r['failures_within_subset']:<6}"
        )
    print(
        "\nNote: 'fails' = docs in subset where text='' WITHOUT a truncation flag "
        "(real extraction failures, not context limits). These docs are kept in "
        "the subset and contribute zero TP."
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
