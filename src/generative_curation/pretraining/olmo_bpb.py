# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Olmix 51-task BPB records: the as-run loader, ported from cloud storage to a frozen, time-filtered snapshot.

Marin's ``plot_olmo_bpb_by_size_10k._load_records`` (lpv11-8m-as-run) scans every region's
``metadata/olmo_bpb_results/<stem>/results.json``, keeps runs whose eval scored the final checkpoint and
covers the complete task set, and joins each run's tokens and parameters from its training summary. The
port below applies the same rules to objects mirrored into the cache, keeping only those that existed at
the figure's render time (``gcs_time_created`` in the cache manifest). It computes the Olmix 51-task mean,
the only category the paper plots, over the task list the as-run code builds.
"""

import functools
import json
import re
import types
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from generative_curation.cache import read_manifest
from generative_curation.pretraining.asrun import (
    CORE_V2,
    SWEEPS,
    TAG,
    compiled_pattern,
    constant,
    marin_modules,
    no_network,
)
from generative_curation.provenance import stub_module

LOADER = TAG / "plot_olmo_bpb_by_size_10k.py"
OLMIX51 = "olmix51_bpb"
RESULTS_DIR = "olmo_bpb_results"
SUMMARIES_DIR = "run_summaries"
# Training summaries live in one bucket (DEFAULT_TOKENS_PREFIX of the as-run loader).
SUMMARY_BUCKET = "marin-us-central1"
_FINAL_STEP_RE = re.compile(r"step-(\d+)$")


@dataclass(frozen=True)
class BpbRecord:
    """One trained run, with the fields of the as-run loader's ``BpbRecord``."""

    run_stem: str
    method: str
    hidden_dim: int
    budget: str
    tokens: float
    total_params: int
    bpb: dict[str, float]


def load_records(path: Path) -> list[BpbRecord]:
    """Records dumped by the as-run loader (``dataclasses.asdict`` rows, as in ``olmix51_records_*.json``)."""
    return [BpbRecord(**row) for row in json.loads(path.read_text())]


@functools.cache
def olmix51_tasks() -> tuple[str, ...]:
    """The 51 ``task/variant`` keys, in order, from the as-run ``build_olmix_exact_tasks(include_mmlu=True)``."""
    fsspec = stub_module("fsspec", filesystem=no_network)
    vendored = [
        (f"{SWEEPS}.olmo_bpb.olmo_bpb_tasks_set", TAG / "olmo_bpb_tasks_set.py"),
        ("experiments.data_mixing.olmix_tasks", TAG / "olmix_tasks.py"),
    ]
    with marin_modules([fsspec], vendored) as modules:
        return modules["experiments.data_mixing.olmix_tasks"].build_olmix_exact_tasks(include_mmlu=True)


def olmix51_bpb(results: dict) -> float | None:
    """The mean BPB over the 51 tasks, or None when any task is missing (a partial eval is never averaged)."""
    tasks = results.get("tasks") or {}
    keys = olmix51_tasks()
    values = [tasks[k]["bpb"] for k in keys if k in tasks and tasks[k].get("bpb") is not None]
    return sum(values) / len(values) if len(values) == len(keys) else None


def snapshot_records(
    cache: Path,
    snapshot: str,
    cutoff: str,
    methods: Iterable[str],
    summary_runs: Mapping[str, str] = types.MappingProxyType({}),
) -> list[BpbRecord]:
    """The records the as-run loader returned at ``cutoff`` for ``methods``, from a frozen GCS mirror.

    Args:
        cache: a cache directory with a ``MANIFEST.tsv`` that lists each mirrored object's ``gcs_time_created``.
        snapshot: the mirror's directory under ``cache``, holding ``olmo_bpb_results/<bucket>/<stem>/results.json``
            and ``run_summaries/<bucket>/<stem>.json``.
        cutoff: ISO 8601 time; objects created later did not exist when the figure was drawn.
        methods: the curation methods to load (the loader's ``include_methods``).
        summary_runs: stem -> the run whose training summary stands in for the stem's own, for a summary that
            was overwritten after ``cutoff`` (the caller states the evidence).
    """
    when = datetime.fromisoformat(cutoff)
    mirrored = (f"{snapshot}/{RESULTS_DIR}/", f"{snapshot}/{SUMMARIES_DIR}/")
    existing = {
        entry.path
        for entry in read_manifest(cache / "MANIFEST.tsv")
        if entry.path.startswith(mirrored) and datetime.fromisoformat(entry.gcs_time_created) <= when
    }
    wanted = set(methods)
    stem_re = compiled_pattern(CORE_V2, "_STEM_RE")
    excluded = constant(LOADER, "EXCLUDED_RUN_STEMS")
    records: dict[str, BpbRecord] = {}
    for path in sorted(existing):
        parts = path.split("/")
        if parts[1] != RESULTS_DIR or parts[-1] != "results.json":
            continue
        stem = parts[-2]
        match = stem_re.match(stem)
        if stem in excluded or match is None or match["method"] not in wanted:
            continue
        summary = f"{snapshot}/{SUMMARIES_DIR}/{SUMMARY_BUCKET}/{summary_runs.get(stem, stem)}.json"
        if summary not in existing:
            continue
        record = _record(stem, match, json.loads((cache / path).read_text()), json.loads((cache / summary).read_text()))
        if record is None:
            continue
        if stem in records:
            raise ValueError(f"{stem} has results in two regions; the as-run loader's pick would be arbitrary")
        records[stem] = record
    return list(records.values())


def _record(stem: str, match: re.Match, results: dict, summary: dict) -> BpbRecord | None:
    bpb = olmix51_bpb(results)
    if bpb is None:
        return None
    # The eval must have scored the final checkpoint (the as-run loader allows the last step or the one before).
    step = _FINAL_STEP_RE.search(results.get("checkpoint", ""))
    want = (summary.get("plan") or {}).get("train_steps")
    if step and want and int(step.group(1)) not in (int(want), int(want) - 1):
        return None
    tokens = (summary.get("tokens") or {}).get("tokens_trained")
    total_params = (summary.get("model") or {}).get("total_trainable_params")
    if tokens is None or total_params is None:
        return None
    return BpbRecord(
        run_stem=stem,
        method=match["method"],
        hidden_dim=int(match["hidden"]),
        budget=match["budget"],
        tokens=float(tokens),
        total_params=int(total_params),
        bpb={OLMIX51: bpb},
    )


def loader_stand_in(records: Sequence[BpbRecord]) -> types.ModuleType:
    """``plot_olmo_bpb_by_size_10k`` with its cloud scan replaced by ``records``."""

    def _load_records(include_methods):
        return [r for r in records if include_methods is None or r.method in include_methods]

    return stub_module(
        f"{SWEEPS}.plot_olmo_bpb_by_size_10k",
        BpbRecord=BpbRecord,
        EXCLUDED_RUN_STEMS=constant(LOADER, "EXCLUDED_RUN_STEMS"),
        DEFAULT_TOKENS_PREFIX=constant(LOADER, "DEFAULT_TOKENS_PREFIX"),
        _load_records=_load_records,
        _open_gcs=no_network,
    )
