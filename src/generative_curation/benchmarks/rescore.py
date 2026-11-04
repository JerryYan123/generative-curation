# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 for ``tab:extraction-benchmark``: re-score both subsets from the stored per-page results.

The vendored as-paper analyzers (small-rephraser@53d3f11) run unmodified, on the per-page Zyte article JSONLs
(``article_extraction_*.jsonl.gz``) and on the custom-benchmark judge results (``<config>/trial0/<spec>/<page>.json``).
Neither is in the repo; both are Tier 1 inputs. The subset definers come from the frozen subset summaries, so a
re-run scores the paper's subsets. The analyzers import the benchmark's extractor stack, which scoring never
calls, so stand-ins replace it. Token F1 and the CP and SA means reproduce exactly. The CP and SA bootstrap
standard deviations depend on Python's hash seed, because the analyzer iterates a set of (spec, page) pairs;
they agree with the frozen CSV to within ``STD_TOLERANCE``.

    python -m generative_curation.benchmarks.rescore article --jsonl-dir DIR --out DIR
    python -m generative_curation.benchmarks.rescore custom --results-dir DIR --out DIR
"""

import argparse
import csv
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from generative_curation.provenance import run_script, stub_module

VENDORED = Path(__file__).parent / "vendored" / "scripts"
ARTICLE_ANALYZER = VENDORED / "analyze_truncation_subset_article.py"
CUSTOM_ANALYZER = VENDORED / "analyze_truncation_subset_ctrl_bench.py"
# The frozen subsets (summary and metrics CSV), relative to the repository root.
FROZEN_ARTICLE = Path("sections/sec3_gc_llm/cache/tab1/article_extraction/truncation_safe_1ea77f0a")
FROZEN_CUSTOM = Path("sections/sec3_gc_llm/cache/tab1/ctrl_bench/truncation_safe_5817acaf")
SUMMARY_JSON = "subset_summary.json"
METRICS_CSV = "subset_metrics.csv"
# The heuristic extractors were judged once per page under this pseudo-spec (content preservation only).
FALLBACK_PSEUDO_SPEC = "baseline"
STD_TOLERANCE = 0.004
SCRIPTS_PACKAGE = "scripts"
# Modules the article benchmark imports for extraction; scoring uses none of them.
EXTRACTION_STACK = {
    "dev.extractors": {"EXTRACTORS": {}, "get_extractor": None},
    "dev.extractors.dspy_model": {"DspyModelExtractor": None, "PromptTemplate": None},
    "dev.extractors.extractor": {"ExtractionResult": None},
    "dev.inference.preprocessing": {"preprocess_html_for_extraction": None},
    "tqdm": {"tqdm": None},
}


def rescore_article(jsonl_dir: Path, out_dir: Path, frozen: Path) -> Path:
    """Re-score the Zyte subset defined in ``frozen``; returns the regenerated ``subset_metrics.csv``."""
    definers = json.loads((frozen / SUMMARY_JSON).read_text())["subset_definer_labels"]
    argv = ["--jsonl_dir", str(jsonl_dir), "--output_dir", str(out_dir)]
    for label in definers:
        argv += ["--define_subset_from", label]
    stubs = {name: stub_module(name, **attributes) for name, attributes in EXTRACTION_STACK.items()}
    # The analyzer imports its sibling as ``scripts.benchmark_article_extraction``; another installed ``scripts``
    # package must not shadow the vendored one.
    stubs[SCRIPTS_PACKAGE] = stub_module(SCRIPTS_PACKAGE, __path__=[str(VENDORED)])
    try:
        _run(ARTICLE_ANALYZER, argv, stubs)
    finally:
        for name, module in list(sys.modules.items()):
            ours = Path(getattr(module, "__file__", "") or "").parent == VENDORED
            if name.startswith(f"{SCRIPTS_PACKAGE}.") and ours:
                del sys.modules[name]
    return out_dir / METRICS_CSV


def rescore_custom(results_dir: Path, out_dir: Path, frozen: Path) -> Path:
    """Re-score the custom-benchmark subset defined in ``frozen``; returns the regenerated ``subset_metrics.csv``."""
    summary = json.loads((frozen / SUMMARY_JSON).read_text())
    argv = ["--results_dir", str(results_dir), "--trial", summary["trial"], "--output_dir", str(out_dir)]
    argv += ["--fallback_pseudo_spec", FALLBACK_PSEUDO_SPEC]
    for config in summary["definer_configs"]:
        argv += ["--define_subset_from", config]
    _run(CUSTOM_ANALYZER, argv, {})
    return out_dir / METRICS_CSV


def custom_differences(regenerated: Path, frozen: Path) -> list[str]:
    """Frozen rows whose CP or SA mean differs at all, or standard deviation by more than ``STD_TOLERANCE``."""
    new, old = _rows(regenerated), _rows(frozen)
    problems = [f"{label}: missing from the re-score" for label in sorted(old.keys() - new.keys())]
    for label in sorted(old.keys() & new.keys()):
        for column in ("cp", "sa"):
            if new[label][column] != old[label][column]:
                problems.append(f"{label}: {column} {new[label][column]} != {old[label][column]}")
            std = f"{column}_std"
            if old[label][std] and abs(float(new[label][std]) - float(old[label][std])) > STD_TOLERANCE:
                problems.append(f"{label}: {std} {new[label][std]} vs {old[label][std]}")
    return problems


def _run(script: Path, argv: list[str], stubs: dict) -> None:
    """Run an analyzer as ``python script ARGV``; it ends with ``raise SystemExit(main())``."""
    try:
        run_script(script, argv, stubs=stubs)
    except SystemExit as done:
        if done.code not in (None, 0):
            raise RuntimeError(f"{script.name} exited with status {done.code}") from done


def _rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="") as fh:
        return {row["extractor_label"]: row for row in csv.DictReader(fh)}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m generative_curation.benchmarks.rescore", description=__doc__)
    commands = parser.add_subparsers(dest="benchmark", required=True)
    article = commands.add_parser("article", help="the Zyte article-extraction subset (Token F1)")
    article.add_argument("--jsonl-dir", type=Path, required=True)
    article.add_argument("--out", type=Path, required=True)
    article.add_argument("--frozen", type=Path, default=FROZEN_ARTICLE, help="the frozen subset (repo-relative)")
    custom = commands.add_parser("custom", help="the custom-benchmark subset (content preservation, spec adherence)")
    custom.add_argument("--results-dir", type=Path, required=True)
    custom.add_argument("--out", type=Path, required=True)
    custom.add_argument("--frozen", type=Path, default=FROZEN_CUSTOM, help="the frozen subset (repo-relative)")
    args = parser.parse_args(argv)
    if args.benchmark == "article":
        regenerated = rescore_article(args.jsonl_dir, args.out, args.frozen)
        same = regenerated.read_bytes() == (args.frozen / METRICS_CSV).read_bytes()
        print(f"{regenerated}: {'byte-identical to' if same else 'DIFFERS from'} the frozen subset CSV")
        return 0 if same else 1
    problems = custom_differences(rescore_custom(args.results_dir, args.out, args.frozen), args.frozen / METRICS_CSV)
    print("\n".join(problems) or f"means exact, standard deviations within {STD_TOLERANCE} of the frozen CSV")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
