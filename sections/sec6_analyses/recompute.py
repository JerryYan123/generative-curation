# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 parity for Section 6: the SRS bootstrap SDs, the extractor ROUGE-5 numbers and the URL coverage.

Each family rebuilds cached numbers from their intermediates and writes ``<out>/<family>.json`` (see
``generative_curation.recompute.parity``); the command exits 1 if any check is a ``diff``. Long steps keep their
progress in ``--work`` and stop after a bounded amount of work, so each invocation stays short; rerun the same command
until it reports completion.

    # tab:srs-grid SDs and the in-text SDs of claim C43 (vendored srs_grid.srs_bootstrap, its own RNG schedule)
    python sections/sec6_analyses/recompute.py tab3-bootstrap --intersect1k INTERSECT1K_DIR
    # claim C22: re-extract lpv11 dev/test, then ROUGE-5 (the extraction step runs in the resiliparse 1.0.9 env)
    RESILIPARSE_PYTHON sections/sec6_analyses/recompute.py claim22-extract --benchmark CR_BENCHMARK_DIR
    python sections/sec6_analyses/recompute.py claim22-score --benchmark CR_BENCHMARK_DIR --split dev
    python sections/sec6_analyses/recompute.py claim22 --benchmark CR_BENCHMARK_DIR
    # claim C41: URL containment over the 300-WARC key sets
    python sections/sec6_analyses/recompute.py claim41 --keys KEYS_SMALL_DIR
"""

import argparse
import gzip
import json
import logging
import statistics
import sys
import time
from pathlib import Path

import numpy as np

from generative_curation.metrics.vendored_code import vendored_module
from generative_curation.recompute.parity import Check, FamilyResult, Match, close, exact, sha256_file, write_result

logger = logging.getLogger(__name__)

SECTION = Path(__file__).resolve().parent
CACHE = SECTION / "cache"
DEFAULT_OUT = Path(".cache/recompute/results")
DEFAULT_WORK = Path(".cache/recompute/sec6")

# --------------------------------------------------------------------------------------------- tab3-bootstrap
SRS_GRID_JSON = CACHE / "tab3" / "srs_grid.json"
SHARED, FRESH = "shared", "fresh"
# Claim C43 prints these three cells' points and SDs ("2.43 ± 0.19", "3.07 ± 0.18", "2.78 ± 0.19").
C43_PRINTED = {
    "trafilatura | our spec": ("2.43", 0.19),
    "upstream resiliparse | our spec": ("3.07", 0.18),
    "resiliparse fork 0177 (ours) | our spec": ("2.78", 0.19),
}
C43_TOLERANCE = 0.01
C43_REASON = (
    "the print rounds to 2 dp (half-width 0.005), and a 2,000-resample bootstrap SD carries Monte-Carlo noise of "
    "about 0.003 (SD / sqrt(2B)), allowed up to 0.005; the lost srs_bootstrap.py used another RNG schedule"
)
DEFAULT_MAX_TASKS = 6


def srs_cells(intersect1k: Path) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """``srs_grid.build_cells`` over the intersect-1k sample (cells keyed ``"<row> | <column>"``, in its order)."""
    srs_grid = vendored_module("srs_grid")
    srs_grid.EXTRACT_ROOT = intersect1k / "extract"
    srs_grid.WRAP_ROOT = intersect1k / "wrap"
    with gzip.open(intersect1k / "input" / "sample_with_resiliparse.jsonl.gz", "rt") as fh:
        rows = [json.loads(line) for line in fh]
    warc_of = {r["warc_record_id"]: r["warc_hash"] for r in rows}
    cells = {f"{row} | {col}": texts for (row, col), texts in srs_grid.build_cells(rows).items()}
    return cells, warc_of


def bootstrap_tasks(cells: list[str]) -> list[tuple[str, str]]:
    """srs_grid.py's schedule (one generator across all cells, in order), then a fresh generator per C43 cell."""
    return [(SHARED, c) for c in cells] + [(FRESH, c) for c in cells if c in C43_PRINTED]


def advance_bootstrap(
    cells: dict[str, dict[str, str]], warc_of: dict[str, str], state: dict, max_tasks: int
) -> tuple[dict, bool]:
    """Run up to ``max_tasks`` pending bootstrap tasks; ``state`` carries the shared generator between calls.

    Returns the new state and whether every task is done. The shared generator's state is saved after each cell,
    so a schedule split over several calls draws exactly what one pass would.
    """
    srs_grid = vendored_module("srs_grid")
    done = {SHARED: dict(state.get(SHARED, {})), FRESH: dict(state.get(FRESH, {}))}
    rng = np.random.default_rng(srs_grid.BOOT_SEED)
    if state.get("rng") is not None:
        rng.bit_generator.state = state["rng"]
    pending = [(s, c) for s, c in bootstrap_tasks(list(cells)) if c not in done[s]]
    for schedule, cell in pending[:max_tasks]:
        start = time.monotonic()
        gen = rng if schedule == SHARED else np.random.default_rng(srs_grid.BOOT_SEED)
        point, sd = srs_grid.srs_bootstrap(cells[cell], warc_of, gen)
        done[schedule][cell] = {"n": len(cells[cell]), "point": point, "sd": sd}
        logger.info(
            "%-6s %-44s n=%4d srs=%.6f sd=%.6f (%.0f s)",
            schedule,
            cell,
            len(cells[cell]),
            point,
            sd,
            time.monotonic() - start,
        )
    new_state = {"rng": rng.bit_generator.state, SHARED: done[SHARED], FRESH: done[FRESH]}
    return new_state, len(pending) <= max_tasks


def tab3_checks(state: dict, published: dict) -> list[Check]:
    checks = []
    for cell, entry in published["cells"].items():
        got = state[SHARED][cell]
        checks.append(exact(f"{cell}: n", got["n"], entry["n"]))
        checks.append(exact(f"{cell}: srs (3 dp)", round(got["point"], 3), entry["srs"]))
        checks.append(exact(f"{cell}: sd (3 dp)", round(got["sd"], 3), entry["sd"]))
    for cell, (point_text, sd_printed) in C43_PRINTED.items():
        checks.append(exact(f"C43 {cell}: point (2 dp)", f"{state[SHARED][cell]['point']:.2f}", point_text))
        for schedule in (SHARED, FRESH):
            checks.append(
                close(
                    f"C43 {cell}: sd, {schedule} RNG schedule",
                    state[schedule][cell]["sd"],
                    sd_printed,
                    C43_TOLERANCE,
                    C43_REASON,
                )
            )
    return checks


def run_tab3(args: argparse.Namespace) -> int:
    state_path = args.work / "tab3_bootstrap_state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {}
    cells, warc_of = srs_cells(args.intersect1k)
    args.work.mkdir(parents=True, exist_ok=True)
    for _ in range(args.max_tasks):  # one task at a time, so an interrupted run keeps every finished cell
        state, complete = advance_bootstrap(cells, warc_of, state, max_tasks=1)
        state_path.write_text(json.dumps(state, indent=1) + "\n")
        if complete:
            break
    if not complete:
        left = len(bootstrap_tasks(list(cells))) - len(state[SHARED]) - len(state[FRESH])
        logger.info("%d tasks left; rerun the same command", left)
        return 0
    result = FamilyResult(
        family="tab3-bootstrap",
        labels=["tab:srs-grid", "C43"],
        inputs={
            "intersect1k sample": sha256_file(args.intersect1k / "input" / "sample_with_resiliparse.jsonl.gz"),
            "srs_grid.json (cache)": sha256_file(SRS_GRID_JSON),
        },
        checks=tab3_checks(state, json.loads(SRS_GRID_JSON.read_text())),
        notes="srs_grid.srs_bootstrap (vendored, unmodified): 2,000 WARC-cluster resamples; shared schedule = one "
        "default_rng(0) across the 18 cells in build_cells order (srs_grid.py's main); fresh = default_rng(0) "
        "per cell.",
    )
    return finish(result, args.out)


# --------------------------------------------------------------------------------------------- claim22
CLAIM22_JSON = CACHE / "claim22" / "rouge5.json"
SPLITS = ("dev", "test")
SCORE_SPLITS = ("dev", "dev_golden", "test")
# Regenerated runs: (implementation, extract_plain_text keyword arguments, cached run they must equal).
EXTRACTORS = {
    "cython_baseline": ("cython", {"main_content": True, "preserve_formatting": True}, "v1.0.9-cacde72"),
    "rust_final": ("rust", {"main_content": True, "preserve_formatting": "markdown"}, "0177-w1"),
}
# The claim's printed baseline: the Cython extractor on the held-out test split.
C22_PRINTED_BASELINE = ("cython_baseline | test", "0.625")


def gold_path(benchmark: Path, split: str) -> Path:
    return benchmark / "datasets_rawhtml" / "lpv11" / f"{split}.jsonl.gz"


def cached_run_path(benchmark: Path, tag: str, split: str) -> Path:
    return benchmark / "runs" / tag / "lpv11" / f"{split}.predictions.jsonl"


def regenerated_path(work: Path, name: str, split: str) -> Path:
    return work / "claim22_preds" / f"{name}.{split}.predictions.jsonl"


def extract_predictions(benchmark: Path, name: str, split: str, out: Path) -> tuple[int, int]:
    """Re-extract one split as the fork benchmark's ``run_eval._extract`` does (one process); returns (docs, errors)."""
    impl, kwargs, _ = EXTRACTORS[name]
    if impl == "cython":  # optional dependency: the resiliparse 1.0.9 build, present only in its own environment
        from resiliparse.extract.html2text import extract_plain_text  # noqa: PLC0415
    else:
        from resiliparse._extract_rs import extract_plain_text  # noqa: PLC0415
    rows, errors = [], 0
    with gzip.open(gold_path(benchmark, split), "rt", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            try:
                pred = extract_plain_text(r["html"], **kwargs)
            except BaseException:  # as run_eval: one bad document scores as empty, it does not stop the run
                pred, errors = "", errors + 1
            rows.append({"warc_record_id": r["warc_record_id"], "prediction": pred})
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(rows), errors


def load_gold(benchmark: Path, split: str) -> dict[str, str]:
    with gzip.open(gold_path(benchmark, split), "rt", encoding="utf-8") as fh:
        return {r["warc_record_id"]: r["final_output"] or "" for r in map(json.loads, fh)}


def load_predictions(path: Path) -> dict[str, str]:
    with open(path, encoding="utf-8") as fh:
        return {r["warc_record_id"]: r.get("prediction") or "" for r in map(json.loads, fh)}


def rouge5_means(gold: dict[str, str], preds: dict[str, str]) -> dict:
    """Mean ROUGE-5 F1/P/R over the gold pages (Dripper-harness scorer; a missing page scores as empty)."""
    rouge5 = vendored_module("rouge5")
    scores = [rouge5.calc_rouge_n_score(g, preds.get(rid, "")) for rid, g in gold.items()]
    means = {k: statistics.mean(s[k] for s in scores) for k in ("f1", "prec", "rec")}
    return {"n": len(scores), "missing": sum(rid not in preds for rid in gold), **means}


def claim22_runs(benchmark: Path, work: Path) -> dict[str, Path]:
    """Every scored run, keyed ``"<run> | <split>"``: the cached runs of rouge5.json, then the regenerated ones."""
    runs = {}
    for key in json.loads(CLAIM22_JSON.read_text()):
        tag, split = key.split(" | ")
        runs[key] = cached_run_path(benchmark, tag, split)
    for name in EXTRACTORS:
        for split in SPLITS:
            runs[f"{name} | {split}"] = regenerated_path(work, name, split)
    return runs


def run_claim22_extract(args: argparse.Namespace) -> int:
    for name in args.extractor or list(EXTRACTORS):
        for split in args.split or list(SPLITS):
            start = time.monotonic()
            n, errors = extract_predictions(args.benchmark, name, split, regenerated_path(args.work, name, split))
            logger.info("%s %s: %d docs, %d errors (%.0f s)", name, split, n, errors, time.monotonic() - start)
    return 0


def run_claim22_score(args: argparse.Namespace) -> int:
    scores_path = args.work / "claim22_scores.json"
    scores = json.loads(scores_path.read_text()) if scores_path.exists() else {}
    pending = [
        (k, p)
        for k, p in claim22_runs(args.benchmark, args.work).items()
        if k.endswith(f" | {args.split}") and k not in scores
    ]
    gold = load_gold(args.benchmark, args.split)
    for key, path in pending[: args.max_runs]:
        start = time.monotonic()
        scores[key] = rouge5_means(gold, load_predictions(path))
        scores_path.write_text(json.dumps(scores, indent=1, sort_keys=True) + "\n")
        logger.info(
            "%-32s F1=%.6f P=%.6f R=%.6f (%.0f s)",
            key,
            scores[key]["f1"],
            scores[key]["prec"],
            scores[key]["rec"],
            time.monotonic() - start,
        )
    logger.info("%s: %d runs left", args.split, max(0, len(pending) - args.max_runs))
    return 0


def prediction_parity(benchmark: Path, work: Path) -> list[Check]:
    """Regenerated predictions against the cached run of the same build (page by page), where that run exists."""
    checks = []
    for name, (_, _, tag) in EXTRACTORS.items():
        for split in SPLITS:
            cached = cached_run_path(benchmark, tag, split)
            if not cached.exists():
                continue
            ours, theirs = load_predictions(regenerated_path(work, name, split)), load_predictions(cached)
            same = sum(theirs.get(rid) == pred for rid, pred in ours.items())
            checks.append(
                exact(
                    f"{name} {split}: pages equal to cached run {tag}",
                    f"{same}/{len(ours)}",
                    f"{len(theirs)}/{len(theirs)}",
                )
            )
    return checks


def claim22_checks(benchmark: Path, work: Path, previous: Path | None) -> list[Check]:
    scores = json.loads((work / "claim22_scores.json").read_text())
    cached = json.loads(CLAIM22_JSON.read_text())
    checks = prediction_parity(benchmark, work)
    for key, entry in cached.items():
        for field in ("n", "missing", "f1", "prec", "rec"):
            checks.append(exact(f"{key}: {field}", scores[key][field], entry[field]))
    for name, (_, _, tag) in EXTRACTORS.items():
        if f"{tag} | dev" in cached:
            for field in ("f1", "prec", "rec"):
                checks.append(
                    exact(
                        f"{name} | dev (regenerated): {field}",
                        scores[f"{name} | dev"][field],
                        cached[f"{tag} | dev"][field],
                    )
                )
    key, printed = C22_PRINTED_BASELINE
    checks.append(exact(f"C22 printed baseline: {key} F1 (3 dp)", f"{scores[key]['f1']:.3f}", printed))
    if previous is not None:
        prior = json.loads((previous / "claim22_regenerated_rouge5.json").read_text())
        for prior_key, entry in prior.items():
            for field in ("f1", "prec", "rec"):
                checks.append(
                    exact(f"{prior_key} vs the earlier regeneration: {field}", scores[prior_key][field], entry[field])
                )
        for name in EXTRACTORS:
            ours = regenerated_path(work, name, "test")
            checks.append(
                exact(
                    f"{name} test: predictions file vs the earlier regeneration",
                    sha256_file(ours),
                    sha256_file(previous / "claim22_preds" / ours.name),
                )
            )
    return checks


def run_claim22(args: argparse.Namespace) -> int:
    inputs = {f"gold {s}": sha256_file(gold_path(args.benchmark, s)) for s in SPLITS}
    inputs["rouge5.json (cache)"] = sha256_file(CLAIM22_JSON)
    result = FamilyResult(
        family="claim22",
        labels=["C22"],
        inputs=inputs,
        checks=claim22_checks(args.benchmark, args.work, args.previous),
        notes="Regenerated: Cython resiliparse 1.0.9 (main_content, preserve_formatting=True) and the final Rust build "
        "(preserve_formatting='markdown') on lpv11 dev/test; ROUGE-5 = the Dripper harness scorer (jieba tokens), "
        "gold = Qwen3-8B final_output. Every cached run of rouge5.json is re-scored from its predictions.",
    )
    return finish(result, args.out)


# --------------------------------------------------------------------------------------------- claim41
CLAIM41_JSON = CACHE / "claim41" / "coverage.json"
COVERAGE_DATASETS = (
    "dclm",
    "fineweb_edu",
    "llm_pipeline_v1_1",
    "lpv11_fastpipe_v2",
    "fineweb_cc",
    "nemotron_full",
    "high_quality",
)
OURS = ("llm_pipeline_v1_1", "lpv11_fastpipe_v2")
BASES = ("dclm", "fineweb_edu", "fineweb_cc", "nemotron_full", "high_quality")
# The claim prints the GC-LLM containment of DCLM and FineWeb-Edu at one decimal.
C41_PRINTED = {"dclm in llm_pipeline_v1_1": "88.3", "fineweb_edu in llm_pipeline_v1_1": "89.8"}
MAX_KEYS_BYTES = 512 << 20
DUCKDB_SETTINGS = ("SET threads=2", "SET memory_limit='1GB'")


def url_coverage(keys: Path, datasets: tuple[str, ...], temp_dir: Path) -> tuple[dict[str, int], dict]:
    """Distinct ``(dataset, url_h)`` sizes and pairwise intersections (``url_index.coverage.compute`` semantics)."""
    import duckdb  # noqa: PLC0415  (optional dependency: only this family needs it)

    paths = [keys / d / "keys.parquet" for d in datasets]
    total = sum(p.stat().st_size for p in paths)
    if total > MAX_KEYS_BYTES:
        raise ValueError(f"{total:,} B of key files is more than this laptop step allows ({MAX_KEYS_BYTES:,} B)")
    con = duckdb.connect()
    for setting in DUCKDB_SETTINGS:
        con.execute(setting)
    con.execute(f"SET temp_directory='{temp_dir}'")
    globs = ", ".join(f"'{p}'" for p in paths)
    con.execute(
        f"CREATE TABLE d AS SELECT DISTINCT dataset, url_h AS k FROM read_parquet([{globs}]) WHERE url_h IS NOT NULL"
    )
    sizes = dict(con.execute("SELECT dataset, count(*) FROM d GROUP BY dataset").fetchall())
    inter = con.execute(
        "SELECT a.dataset, b.dataset, count(*) FROM d a JOIN d b USING (k) WHERE a.dataset <> b.dataset "
        "GROUP BY a.dataset, b.dataset"
    ).fetchall()
    con.close()
    return sizes, {(a, b): c for a, b, c in inter}


def claim41_checks(sizes: dict[str, int], inter: dict, keys: Path, cached: dict) -> list[Check]:
    checks = [exact(f"distinct url_h: {d}", sizes[d], n) for d, n in cached["sizes"].items()]
    for ours in OURS:
        for base in BASES:
            name = f"{base} in {ours}"
            i = inter.get((base, ours), 0)
            entry = cached["containment"][name]
            checks.append(exact(f"{name}: intersection", i, entry["intersection"]))
            checks.append(exact(f"{name}: base size", sizes[base], entry["base_size"]))
            checks.append(exact(f"{name}: pct", 100 * i / sizes[base], entry["pct"]))
    for name, printed in C41_PRINTED.items():
        checks.append(exact(f"C41 printed: {name} (1 dp)", f"{cached['containment'][name]['pct']:.1f}", printed))
    for d, stats in cached["stats"].items():
        checks.append(exact(f"stats.json: {d}", json.loads((keys / d / "stats.json").read_text()), stats))
    return checks


def run_claim41(args: argparse.Namespace) -> int:
    args.work.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    sizes, inter = url_coverage(args.keys, COVERAGE_DATASETS, args.work)
    logger.info("coverage over %d datasets in %.0f s", len(sizes), time.monotonic() - start)
    result = FamilyResult(
        family="claim41",
        labels=["C41"],
        inputs={f"keys {d}": sha256_file(args.keys / d / "keys.parquet") for d in COVERAGE_DATASETS}
        | {"coverage.json (cache)": sha256_file(CLAIM41_JSON)},
        checks=claim41_checks(sizes, inter, args.keys, json.loads(CLAIM41_JSON.read_text())),
        notes="DuckDB: DISTINCT (dataset, url_h) over the 300-WARC key sets, |A n B| / |A| from one self-join "
        "(experiments/url_index/coverage.compute at marin 591f7b8c96).",
    )
    return finish(result, args.out)


# --------------------------------------------------------------------------------------------- CLI
def finish(result: FamilyResult, out: Path) -> int:
    path = write_result(result, out)
    for c in result.checks:
        if c.match is not Match.EXACT:
            logger.info("%s %s: computed %r, cached %r", c.match.value.upper(), c.name, c.computed, c.cached)
    logger.info("%s: %s %s -> %s", result.family, result.match.value, result.counts(), path)
    return 1 if result.match is Match.DIFF else 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="family", required=True)

    def add(name: str, run, **paths: str) -> argparse.ArgumentParser:
        p = sub.add_parser(name)
        for flag, help_text in paths.items():
            p.add_argument(f"--{flag}", type=Path, required=True, help=help_text)
        p.add_argument("--work", type=Path, default=DEFAULT_WORK, help="progress and intermediate files")
        p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="where <family>.json goes")
        p.set_defaults(run=run)
        return p

    p = add("tab3-bootstrap", run_tab3, intersect1k="small-rephraser outputs/lpv11_hallucination/intersect1k")
    p.add_argument("--max-tasks", type=int, default=DEFAULT_MAX_TASKS, help="bootstrap cells per invocation")
    benchmark = "chatnoir-resiliparse benchmark/ (datasets_rawhtml/lpv11 and runs/)"
    p = add("claim22-extract", run_claim22_extract, benchmark=benchmark)
    p.add_argument("--extractor", choices=list(EXTRACTORS), action="append")
    p.add_argument("--split", choices=SPLITS, action="append")
    p = add("claim22-score", run_claim22_score, benchmark=benchmark)
    p.add_argument("--split", choices=SCORE_SPLITS, required=True)
    p.add_argument("--max-runs", type=int, default=8, help="runs scored per invocation")
    p = add("claim22", run_claim22, benchmark=benchmark)
    p.add_argument("--previous", type=Path, help="an earlier regeneration's output folder to compare with")
    add("claim41", run_claim41, keys="Spec Explorer key cache keys/small/ (one <dataset>/keys.parquet each)")
    return parser.parse_args(argv)


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args(argv)
    return args.run(args)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
