# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The §5 pretraining grid as the paper's BPB figures plot it, and the comparisons the text draws from it.

A run is one (corpus, model size, compute budget) cell. The Dec-1 paper trains the reproduced baselines and the
c075-deduplicated corpora of the rerun. Olmix-51 runs come from the as-run loader's records (the input of
``fig:main-results``) or from the rerun's point snapshots (``method,hidden_dim,budget,tokens,bpb,run_name`` rows);
Uncheatable Eval runs from training completion records (``stem,method,dim,macro_bpb,tokens`` rows, the input of
``fig:main-results-uncheatable``). The text compares corpora by their *best observed* BPB, the minimum over the
budgets a corpus was trained at.
"""

import csv
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

from generative_curation.pretraining.olmo_bpb import OLMIX51, load_records

ARM_SUFFIX = "_10k_mix_olmixexact_lambda0p01"
SIZES = {512: "157M", 1536: "998M", 2432: "2.9B"}
_BUDGET_RE = re.compile(r"-expFM_natural-(?P<budget>[0-9.e+-]+)-d\d+-")


class Arm(StrEnum):
    """A corpus of §5 and App H/J/L, by its Marin method prefix (``<prefix>_10k_mix_olmixexact_lambda0p01``)."""

    DCLM = "dclm_repro"
    NEMOTRON = "nemotron_repro_full"
    NEMOTRON_ORG = "nemotron_repro_org"
    FINEWEB = "fineweb_repro"
    RESILIPARSE = "resiliparse_c075"
    GC_LLM = "gc_llm_c075"
    GC_CASCADE = "gc_cascade_c075"
    SINGLE_SPEC = "high_quality"

    @property
    def method(self) -> str:
        return f"{self.value}{ARM_SUFFIX}"


# The six arms of Figures 4 and 11, and the five baseline datasets with Olmix mixtures (FineWeb-Edu has none).
FIGURE_ARMS = (Arm.DCLM, Arm.NEMOTRON, Arm.NEMOTRON_ORG, Arm.RESILIPARSE, Arm.GC_LLM, Arm.GC_CASCADE)
FIGURE_BASELINES = (Arm.DCLM, Arm.NEMOTRON, Arm.NEMOTRON_ORG, Arm.RESILIPARSE)
BASELINES = (Arm.DCLM, Arm.NEMOTRON, Arm.NEMOTRON_ORG, Arm.FINEWEB, Arm.RESILIPARSE)
_ARMS = {arm.method: arm for arm in Arm}


@dataclass(frozen=True)
class Run:
    arm: Arm
    dim: int
    budget: float  # the run name's FLOP budget
    tokens: float  # tokens trained
    bpb: float


def olmix_runs(records: Path) -> tuple[Run, ...]:
    """Olmix 51-task BPB of every arm's run at the paper's three sizes, from as-run loader records."""
    return tuple(
        Run(_ARMS[r.method], r.hidden_dim, float(r.budget), r.tokens, r.bpb[OLMIX51])
        for r in load_records(records)
        if r.method in _ARMS and r.hidden_dim in SIZES
    )


def snapshot_olmix_runs(points: Path) -> dict[str, Run]:
    """Run name -> Olmix-51 run, from a rerun point snapshot (``natural_mix_rerun.olmix_rows`` rows)."""
    return {
        row["run_name"]: Run(
            _ARMS[row["method"]], int(row["hidden_dim"]), float(row["budget"]), float(row["tokens"]), float(row["bpb"])
        )
        for row in csv.DictReader(points.open())
        if row["method"] in _ARMS and int(row["hidden_dim"]) in SIZES
    }


def uncheatable_runs(records: Path) -> tuple[Run, ...]:
    """Uncheatable Eval macro BPB of every arm's run at the paper's three sizes, from completion records."""
    return tuple(
        Run(
            _ARMS[row["method"]],
            row["dim"],
            float(_BUDGET_RE.search(row["stem"])["budget"]),
            row["tokens"],
            row["macro_bpb"],
        )
        for row in json.loads(records.read_text())
        if row["method"] in _ARMS and row["dim"] in SIZES
    )


def snapshot_uncheatable_runs(values: Path, points: Path) -> tuple[Run, ...]:
    """Uncheatable macro BPB of ``values`` (``stem,macro_bpb`` rows), placed by the run names of a point snapshot."""
    olmix = snapshot_olmix_runs(points)
    return tuple(
        replace(olmix[row["stem"]], bpb=row["macro_bpb"])
        for row in json.loads(values.read_text())
        if row["stem"] in olmix
    )


def best(runs: Iterable[Run], arm: Arm, dim: int | None = None) -> Run:
    """``arm``'s run with the lowest BPB, at model size ``dim`` or over every size."""
    return min((r for r in runs if r.arm == arm and dim in (None, r.dim)), key=lambda r: r.bpb)


def reduction_percent(base: float, ours: float) -> float:
    """How much lower ``ours`` is than ``base``, in percent of ``base``."""
    return (base - ours) / base * 100


def best_reductions(runs: Sequence[Run], ours: Arm, bases: Iterable[Arm], dims: Iterable[int | None]) -> list[float]:
    """Best-observed BPB reduction of ``ours`` against each base, at each size (``None`` = over all sizes)."""
    return [reduction_percent(best(runs, base, dim).bpb, best(runs, ours, dim).bpb) for dim in dims for base in bases]


def cells(runs: Iterable[Run], arms: Iterable[Arm]) -> dict[tuple[int, float], dict[Arm, float]]:
    """(size, budget) -> {arm: BPB} for ``arms``."""
    wanted = set(arms)
    grid: dict[tuple[int, float], dict[Arm, float]] = defaultdict(dict)
    for run in runs:
        if run.arm in wanted:
            grid[(run.dim, run.budget)][run.arm] = run.bpb
    return dict(grid)


def lowest_by_cell(runs: Iterable[Run], arms: Iterable[Arm]) -> dict[tuple[int, float], Arm]:
    """(size, budget) -> the arm with the lowest BPB, over the cells where at least two of ``arms`` ran."""
    return {cell: min(bpbs, key=bpbs.get) for cell, bpbs in cells(runs, arms).items() if len(bpbs) > 1}


def lowest_count(runs: Iterable[Run], arm: Arm, arms: Iterable[Arm]) -> tuple[int, int]:
    """In how many (size, budget) cells where ``arm`` and at least one rival ran ``arm`` has the lowest BPB.

    Returns (cells where ``arm`` is lowest, cells compared).
    """
    compared = [c for c in cells(runs, arms).values() if arm in c and len(c) > 1]
    return sum(min(c, key=c.get) == arm for c in compared), len(compared)
