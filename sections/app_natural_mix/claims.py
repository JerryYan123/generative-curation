# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of App H (the impact of data mixing): natural-distribution runs against each other and against Olmix.

The comparisons are ``natural_mix_stats.py``'s (Marin 54891ca34f), over the matched (model size, budget) cells of
the natural-mix snapshot ``fig:natural-mix`` plots and the Olmix-mix snapshot it was compared with: a natural gap is
the mean of ``(other - ref) / other`` per cell, and Olmix's gain the mean of ``(natural - mix) / natural``.
"""

import csv
import functools
from pathlib import Path

from generative_curation.pretraining.asrun import pool_tokens
from generative_curation.pretraining.by_size import RERUN_CURATION_PLAN

HERE = Path(__file__).parent
SNAPSHOTS = HERE / "cache" / "natural_mix_rerun"
NATURAL = SNAPSHOTS / "natural_olmix51_points_rerun.csv"
MIX = SNAPSHOTS / "mix_olmix51_points_rerun.csv"
MIX_SUFFIX = "_mix_olmixexact_lambda0p01"
DCLM = "dclm_repro_10k"
RESILIPARSE = "resiliparse_c075_10k"
NEMOTRON = "nemotron_repro_full_10k"
NEMOTRON_ORG = "nemotron_repro_org_10k"
FINEWEB = "fineweb_repro_10k"
FINEWEB_EDU = "fineweb_edu_repro_10k"
GC_LLM = "gc_llm_c075_10k_natural"  # GC-LLM's grid sampled at its natural shares
GC_CASCADE = "gc_cascade_c075_10k"
# Each natural arm's Olmix-mixed counterpart (natural_mix_stats.MIX); FineWeb-Edu has none.
MIXED = {arm: arm for arm in (DCLM, RESILIPARSE, NEMOTRON, NEMOTRON_ORG, FINEWEB, GC_CASCADE)} | {
    GC_LLM: "gc_llm_c075_10k"
}
BILLION = 1e9
PERCENT = 100

Cell = tuple[str, int, str]  # (method, hidden size, budget)


def _load(path: Path) -> dict[Cell, float]:
    return {(r["method"], int(r["hidden_dim"]), r["budget"]): float(r["bpb"]) for r in csv.DictReader(path.open())}


@functools.cache
def _natural() -> dict[Cell, float]:
    return _load(NATURAL)


@functools.cache
def _mix() -> dict[Cell, float]:
    return _load(MIX)


def _cells() -> list[tuple[int, str]]:
    return sorted({(d, b) for _, d, b in _natural()})


def gap(ref: str, other: str) -> tuple[int, int, float, float]:
    """(matched cells, cells where ``ref`` is lower, mean BPB difference other - ref, mean relative gap in %)."""
    nat = _natural()
    both = [(d, b) for d, b in _cells() if (ref, d, b) in nat and (other, d, b) in nat]
    diffs = [nat[(other, d, b)] - nat[(ref, d, b)] for d, b in both]
    rel = [PERCENT * (nat[(other, d, b)] - nat[(ref, d, b)]) / nat[(other, d, b)] for d, b in both]
    return len(both), sum(x > 0 for x in diffs), sum(diffs) / len(diffs), sum(rel) / len(rel)


def olmix_gain(arm: str) -> tuple[int, float]:
    """(matched cells, mean (natural - mix) / natural in %) for a natural arm and its Olmix mixture."""
    nat, mix = _natural(), _mix()
    mixed = f"{MIXED[arm]}{MIX_SUFFIX}"
    both = [(d, b) for d, b in _cells() if (arm, d, b) in nat and (mixed, d, b) in mix]
    gains = [PERCENT * (nat[(arm, d, b)] - mix[(mixed, d, b)]) / nat[(arm, d, b)] for d, b in both]
    return len(both), sum(gains) / len(gains)


def _beats_everywhere(ref: str, others: tuple[str, ...]) -> int:
    return sum(n == wins for n, wins, _, _ in (gap(ref, other) for other in others))


def c78() -> dict[str, float]:
    tokens = pool_tokens(RERUN_CURATION_PLAN)
    cells, cascade_wins, dclm_lead, dclm_lead_pct = gap(GC_CASCADE, DCLM)
    _, _, _, llm_trail_pct = gap(GC_LLM, DCLM)
    gains = {arm: olmix_gain(arm)[1] for arm in MIXED}
    return {
        "dclm_lead_bpb": -dclm_lead,
        "dclm_lead_pct": -dclm_lead_pct,
        "matched_pairs": cells,
        "cascade_wins_vs_dclm": cascade_wins,
        "token_ratio": tokens[GC_CASCADE] / tokens[DCLM],
        "cascade_tokens_b": tokens[GC_CASCADE] / BILLION,
        "dclm_tokens_b": tokens[DCLM] / BILLION,
        "cascade_beats_everywhere": _beats_everywhere(
            GC_CASCADE, (NEMOTRON, NEMOTRON_ORG, RESILIPARSE, FINEWEB, FINEWEB_EDU)
        ),
        "llm_beats_everywhere": _beats_everywhere(GC_LLM, (FINEWEB, FINEWEB_EDU, NEMOTRON_ORG)),
        "llm_trails_dclm_pct": -llm_trail_pct,
        "mixing_helps_on_average": sum(g > 0 for g in gains.values()),
        "gain_cascade_pct": gains[GC_CASCADE],
        "gain_llm_pct": gains[GC_LLM],
        "gain_nemotron_pct": gains[NEMOTRON],
        "gain_resiliparse_pct": gains[RESILIPARSE],
        "gain_dclm_pct": gains[DCLM],
        "gain_fineweb_pct": gains[FINEWEB],
        "gain_nemotron_org_pct": gains[NEMOTRON_ORG],
    }


def c79() -> dict[str, float]:
    tokens = pool_tokens(RERUN_CURATION_PLAN)
    _, _, _, dclm_lead_pct = gap(GC_CASCADE, DCLM)
    return {
        "within_pct_of_dclm": -dclm_lead_pct,
        "token_ratio": tokens[GC_CASCADE] / tokens[DCLM],
        "cascade_beats_everywhere": _beats_everywhere(GC_CASCADE, (NEMOTRON, RESILIPARSE, FINEWEB, FINEWEB_EDU)),
    }
