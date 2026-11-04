# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""``tab:domain_specific``: continued pretraining of Qwen3 base models on GC-LLM (G) and Resiliparse (R) data.

The table's cells come from two eras of runs, and this module follows each cell to its own results:

* **May cells** (Code and Math at 8B; Medical at every size) are what the as-run table builder
  (``vendored/build_domain_specific_table.py``) computes: per (domain, size, branch) the run with the best
  validation score, its test score, and its gain over the base model. The builder runs unmodified on the frozen
  run summaries and results, with two additions that cover the 0.6B medical runs: their training summaries live
  in a second prefix, and their size is read from the run name.
* **Ray-era cells** (Code and Math at 0.6B and 14B) come from earlier evaluations, one pinned run directory per
  cell (``RAY_ERA_RUNS``), read with the builder's own result readers. Math scores there are the mean of the seven
  Minerva subtasks under ``math_verify``.

A gain is the raw difference of the two scores, except for the 14B Ray-era cells, which print the difference of
the scores rounded to one decimal. Token counts are those of the winning May runs. The 14B Math GC-LLM gain is
carried as data in the registry. Besides the printed values the entry writes ``domain_specific_cells.csv``: every
cell with its raw scores, runs and source files.
"""

import csv
import importlib.util
import sys
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from generative_curation.provenance import stub_module, stub_modules

HERE = Path(__file__).parent
CACHE = HERE / "cache" / "tab9"
BUILDER = HERE / "vendored" / "build_domain_specific_table.py"
BUILDER_MODULE = "gencur_domain_specific_builder"
# Where each GCS prefix the builder reads is frozen in the cache.
FROZEN_PREFIXES = {
    "marin-us-central1/metadata/": CACHE / "may_summaries",
    "marin-us-central1/evaluation/lm_evaluation_harness/": CACHE / "ray_era",
    "marin-us-east5/": CACHE / "may_results" / "marin-us-east5",
}
GCS = "gs://"
RAY_ERA_ROOT = "gs://marin-us-central1/evaluation/lm_evaluation_harness"
MEDICAL_TRAINING_PREFIX = "gs://marin-us-central1/metadata/medical_sft_base_results/"
SIZES = ("0.6b", "8b", "14b")
DOMAINS = ("code", "math", "medical")
RAY_ERA_MATH_METRIC = "math_verify"
CELLS_CSV = "domain_specific_cells.csv"


class Branch(StrEnum):
    G = "extraction"  # GC-LLM
    R = "resiliparse"


class Delta(StrEnum):
    RAW = "raw"  # test - base
    ROUNDED = "rounded"  # round(test, 1) - round(base, 1)


@dataclass(frozen=True)
class RayEraRuns:
    """The evaluation directories behind one (domain, size) of Ray-era cells."""

    base: str
    g: str
    r: str
    delta: Delta


RAY_ERA_RUNS = {
    ("code", "0.6b"): RayEraRuns(
        "code-qwen3-0.6b-base-baseline-74bcb3",
        "code-v3-p2c-wd0p001_wu0p0-qwen3-0.6b-base-b54328",
        "code-resili-p2-wd0p1_wu0p03-qwen3-0.6b-base-d49138",
        Delta.RAW,
    ),
    ("code", "14b"): RayEraRuns(
        "code-qwen3-14b-base-baseline-a8aa72",
        "code-v3-14b-p2-wd0p05_wu0p0-qwen3-14b-base-baa690",
        "code-resili-14b-p2-wd0p05_wu0p03-qwen3-14b-base-ee9dc7",
        Delta.ROUNDED,
    ),
    ("math", "0.6b"): RayEraRuns(
        "math-top3-baseline-qwen3-0.6b-base-direct",
        "math-top3-extract-lr5e-7_bs64_wd05-qwen3-0.6b-base-792c1e",
        "math-top3-resili-lr5e-7_bs64_wd05-qwen3-0.6b-base-e713e8",
        Delta.RAW,
    ),
    ("math", "14b"): RayEraRuns(
        "math-14b-baseline-qwen3-14b-base-2601f5",
        "math-14b-top3-extract-default-qwen3-14b-base-1ee499",
        "math-14b-top3-resili-best-resili-qwen3-14b-base-b1860a",
        Delta.ROUNDED,
    ),
}
# Printed token cells, in millions except Medical R (billions). The Code cells print the one-decimal counts of
# the sweep report (260.8M, 792.5M) truncated and rounded half up; the registry pins each cell's rule.
TOKEN_UNITS = {("medical", Branch.R): 1e9}
ONE_DECIMAL_TOKENS = {"code"}


@dataclass(frozen=True)
class CellRow:
    """One printed score or gain, with the runs and files it comes from."""

    key: str
    era: str
    run: str
    base_run: str
    test: float | None
    base: float
    delta: Delta | None
    value: float
    sources: str


def domain_specific(out_dir: Path) -> dict[str, float]:
    """Write the per-cell CSV and return every printed value, keyed ``<domain>.<size>.<base|dG|dR>`` and
    ``tokens.<domain>.<g|r>``."""
    builder = load_builder()
    cells = builder_cells(builder)
    rows = may_cells(cells) + ray_era_cells(builder)
    tokens = token_values(builder, cells)
    with (out_dir / CELLS_CSV).open("w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(("key", "era", "run", "base_run", "test", "base", "delta", "value", "sources"))
        for row in sorted(rows, key=lambda r: r.key):
            writer.writerow(
                (row.key, row.era, row.run, row.base_run, row.test, row.base, row.delta, row.value, row.sources)
            )
    return {row.key: row.value for row in rows} | tokens


def load_builder():
    """The vendored builder, reading GCS paths from the frozen cache instead of the network."""
    if BUILDER_MODULE in sys.modules:
        return sys.modules[BUILDER_MODULE]
    core = stub_module("fsspec.core", url_to_fs=lambda url: (FrozenGCS(), url))
    fsspec = stub_module("fsspec", core=core, open=lambda path, mode="r": frozen_path(path).open(mode))
    spec = importlib.util.spec_from_file_location(BUILDER_MODULE, BUILDER)
    builder = importlib.util.module_from_spec(spec)
    sys.modules[BUILDER_MODULE] = builder
    with stub_modules({"fsspec": fsspec, "fsspec.core": core}):
        spec.loader.exec_module(builder)
    return builder


class FrozenGCS:
    """The slice of the gcsfs interface the builder uses, answered from the frozen cache."""

    def exists(self, path: str) -> bool:
        return frozen_path(path).exists()

    def ls(self, path: str, detail: bool = False) -> list[str]:
        directory = frozen_path(path)
        key = path.removeprefix(GCS).rstrip("/")
        return [f"{key}/{child.name}" for child in sorted(directory.iterdir())]

    def unstrip_protocol(self, path: str) -> str:
        return path if path.startswith(GCS) else GCS + path


def frozen_path(path: str) -> Path:
    """The cache file or directory holding the GCS object or prefix ``path``."""
    key = path.removeprefix(GCS)
    for prefix, local in FROZEN_PREFIXES.items():
        if key.startswith(prefix):
            return local / key[len(prefix) :]
    raise FileNotFoundError(f"{path} is outside the frozen cache")


def training_summaries(builder) -> dict[str, dict]:
    """Every training summary by run name; the medical-prefix summaries lack ``model_size``."""
    by_run = {}
    for prefix in (builder.TRAINING_PREFIX, MEDICAL_TRAINING_PREFIX):
        for path in builder._list_jsons(prefix):
            summary = builder._read_json(path)
            summary.setdefault("model_size", builder._parse_size(summary["run_name"]))
            by_run[summary["run_name"]] = summary
    return by_run


def builder_cells(builder) -> dict[tuple[str, str, str], object]:
    """The builder's cells, keyed (domain, size, branch)."""
    by_run = training_summaries(builder)
    cells = [cell for spec in builder.DOMAIN_SPECS for cell in builder._build_cells(spec, by_run)]
    return {(c.domain, c.size, c.branch): c for c in cells}


def may_cells(cells: dict[tuple[str, str, str], object]) -> list[CellRow]:
    """The cells the builder computes: every (domain, size) that has no Ray-era runs."""
    rows = []
    for domain in DOMAINS:
        for size in SIZES:
            if (domain, size) in RAY_ERA_RUNS:
                continue
            g, r = cells[(domain, size, Branch.G)], cells[(domain, size, Branch.R)]
            prefix = f"{domain}.{size}"
            rows.append(CellRow(f"{prefix}.base", "May", "", "", None, g.base_test, None, g.base_test, "builder"))
            for name, cell in (("dG", g), ("dR", r)):
                rows.append(
                    CellRow(
                        f"{prefix}.{name}",
                        "May",
                        cell.winner_run,
                        "",
                        cell.best_test,
                        cell.base_test,
                        Delta.RAW,
                        cell.delta,
                        f"builder ({cell.n_candidates} candidates)",
                    )
                )
    return rows


def ray_era_cells(builder) -> list[CellRow]:
    """The 0.6B and 14B Code and Math cells, from their pinned evaluation directories."""
    specs = {spec.key: spec for spec in builder.DOMAIN_SPECS}
    rows = []
    for (domain, size), runs in RAY_ERA_RUNS.items():
        spec = specs[domain]
        metric = RAY_ERA_MATH_METRIC if domain == "math" else spec.test_metric

        def score(run: str, spec=spec, metric=metric) -> float:
            return builder._mean_score(f"{RAY_ERA_ROOT}/{run}", spec.test_tasks, metric) * 100

        base = score(runs.base)
        prefix = f"{domain}.{size}"
        rows.append(
            CellRow(f"{prefix}.base", "Ray", runs.base, "", None, base, None, base, f"{RAY_ERA_ROOT}/{runs.base}")
        )
        for name, run in (("dG", runs.g), ("dR", runs.r)):
            test = score(run)
            rows.append(
                CellRow(
                    f"{prefix}.{name}",
                    "Ray",
                    run,
                    runs.base,
                    test,
                    base,
                    runs.delta,
                    gain(test, base, runs.delta),
                    f"{RAY_ERA_ROOT}/{run}",
                )
            )
    return rows


def gain(test: float, base: float, delta: Delta) -> float:
    if delta == Delta.ROUNDED:
        return round(test, 1) - round(base, 1)
    return test - base


def token_values(builder, cells: dict[tuple[str, str, str], object]) -> dict[str, float]:
    """Token counts of each domain's G and R corpora, in the unit the table prints."""
    values = {}
    for domain in DOMAINS:
        for branch in Branch:
            tokens = builder._branch_tokens(cells, domain, branch)
            value = tokens / TOKEN_UNITS.get((domain, branch), 1e6)
            values[f"tokens.{domain}.{branch.name.lower()}"] = (
                round(value, 1) if domain in ONE_DECIMAL_TOKENS else value
            )
    return values
