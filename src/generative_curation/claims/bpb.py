# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The §5 pretraining grid as the paper's BPB figures plot it, and the comparisons the text draws from it.

A run is one (corpus, model size, compute budget) cell. Olmix-51 runs come from the as-run loader's records
(the input of ``fig:main-results``); Uncheatable Eval runs from the frozen W&B cache of
``fig:main-results-uncheatable``, without the stems the as-run plots exclude. The text compares corpora by
their *best observed* BPB, the minimum over the budgets a corpus was trained at.
"""

import json
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

from generative_curation.pretraining.asrun import CORE_V2, compiled_pattern, constant
from generative_curation.pretraining.olmo_bpb import LOADER, OLMIX51, load_records

ARM_SUFFIX = "_10k_mix_olmixexact_lambda0p01"
SIZES = {512: "157M", 1536: "998M", 2432: "2.9B"}


class Arm(StrEnum):
    """A corpus of §5, App I and App J, by its Marin method prefix (``<prefix>_10k_mix_olmixexact_lambda0p01``)."""

    DCLM = "dclm"
    NEMOTRON = "nemotron_full"
    FINEWEB = "fineweb_cc"
    FINEWEB_EDU = "fineweb_edu"
    RESILIPARSE = "resiliparse"
    GC_LLM = "lpv11"
    GC_CASCADE = "lpv11_fastpipe_v2"
    SINGLE_SPEC = "high_quality"
    LLM_FILTER_FORK = "lpv11_forkrs"
    CASCADE_FILTER_UPSTREAM = "lpv11_fastpipe_v2_upstreamrs"

    @property
    def method(self) -> str:
        return f"{self.value}{ARM_SUFFIX}"


# The five baseline datasets of §5.1.1 and the five arms of Figures 4 and 7.
BASELINES = (Arm.DCLM, Arm.NEMOTRON, Arm.FINEWEB, Arm.FINEWEB_EDU, Arm.RESILIPARSE)
FIGURE_ARMS = (Arm.DCLM, Arm.NEMOTRON, Arm.RESILIPARSE, Arm.GC_LLM, Arm.GC_CASCADE)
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


def uncheatable_runs(wandb_cache: Path) -> tuple[Run, ...]:
    """Uncheatable Eval macro BPB of every arm's run at the paper's three sizes, from a frozen W&B cache."""
    stem_re = compiled_pattern(CORE_V2, "_STEM_RE")
    excluded = constant(LOADER, "EXCLUDED_RUN_STEMS")
    runs = []
    for row in json.loads(wandb_cache.read_text()):
        if row["stem"] in excluded or row["method"] not in _ARMS or row["dim"] not in SIZES:
            continue
        budget = float(stem_re.match(row["stem"])["budget"])
        runs.append(Run(_ARMS[row["method"]], row["dim"], budget, row["tokens"], row["macro_bpb"]))
    return tuple(runs)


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


def lowest_count(runs: Iterable[Run], arm: Arm, arms: Iterable[Arm]) -> tuple[int, int]:
    """In how many (size, budget) cells where ``arm`` and at least one rival ran ``arm`` has the lowest BPB.

    Returns (cells where ``arm`` is lowest, cells compared).
    """
    compared = [c for c in cells(runs, arms).values() if arm in c and len(c) > 1]
    return sum(min(c, key=c.get) == arm for c in compared), len(compared)
