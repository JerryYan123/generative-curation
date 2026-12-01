# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of App L (alternative baseline reproduction): the released baselines, filtered to the pool, against the
reproductions and the c075 corpora.

The text's comparisons are those ``alt_baselines.py`` prints (Marin 54891ca34f, ``report``), recomputed on the
snapshots it read: the released arms' natural and Olmix points and Uncheatable values (``cache/alt_baselines/``)
and the current arms' (App H's snapshots). The figure captions count per-cell winners on the inputs the figures
plot (``cache/olmix_records/``, ``cache/olmo_bpb_10k_paper/``). Pool sizes come from the rerun curation plan.
"""

import csv
import functools
import json
from pathlib import Path

from generative_curation.pretraining.asrun import pool_tokens
from generative_curation.pretraining.by_size import RERUN_CURATION_PLAN
from generative_curation.pretraining.olmo_bpb import OLMIX51, load_records

HERE = Path(__file__).parent
CACHE = HERE / "cache"
RELEASED_NATURAL = CACHE / "alt_baselines" / "released_natural_olmix51.csv"
RELEASED_MIX = CACHE / "alt_baselines" / "released_mix_olmix51.csv"
RELEASED_MIX_UNCHEATABLE = CACHE / "alt_baselines" / "released_mix_uncheatable.json"
CURRENT = HERE.parent / "app_natural_mix" / "cache" / "natural_mix_rerun"
CURRENT_NATURAL = CURRENT / "natural_olmix51_points_rerun.csv"
CURRENT_MIX = CURRENT / "mix_olmix51_points_rerun.csv"
CURRENT_MIX_UNCHEATABLE = CURRENT / "mix_uncheatable_rerun.json"
FIGURE_OLMIX = CACHE / "olmix_records" / "alt_olmix51_records_asof_2026-11-30T155445Z.json"
FIGURE_UNCHEATABLE = CACHE / "olmo_bpb_10k_paper" / "uncheatable_gcs_records_rerun_released_baselines.json"
SFX = "_mix_olmixexact_lambda0p01"
DIMS = (512, 1536, 2432)
# alt_baselines.RELEASED (natural method, mix method) and CURRENT, by the appendix's names.
DCLM_BASELINE = ("dclm_10k", f"dclm_10k{SFX}")
NEMOTRON = ("nemotron_10k", f"nemotron_full_10k{SFX}")
FINEWEB = ("fineweb_cc_10k", f"fineweb_cc_10k{SFX}")
FINEWEB_EDU = ("fineweb_edu_10k", f"fineweb_edu_10k{SFX}")
ATLANTIC_CC = "atlantic_cc_10k"  # natural runs only
DCLM_REPRO = ("dclm_repro_10k", f"dclm_repro_10k{SFX}")
NEMOTRON_REPRO = ("nemotron_repro_full_10k", f"nemotron_repro_full_10k{SFX}")
FINEWEB_REPRO = ("fineweb_repro_10k", f"fineweb_repro_10k{SFX}")
FINEWEB_EDU_REPRO = "fineweb_edu_repro_10k"
RESILIPARSE = ("resiliparse_c075_10k", f"resiliparse_c075_10k{SFX}")
GC_LLM = ("gc_llm_c075_10k_natural", f"gc_llm_c075_10k{SFX}")
GC_CASCADE = ("gc_cascade_c075_10k", f"gc_cascade_c075_10k{SFX}")
BILLION = 1e9
PERCENT = 100
LARGE_BUDGET = 2e20  # "every setting at 2×10^20 FLOPs and above"

Point = tuple[str, int, str]  # (method, hidden size, budget)


def _load(path: Path) -> dict[Point, float]:
    return {(r["method"], int(r["hidden_dim"]), r["budget"]): float(r["bpb"]) for r in csv.DictReader(path.open())}


def _uncheatable(values: dict[str, float], points: Path) -> dict[Point, float]:
    meta = {r["run_name"]: (r["method"], int(r["hidden_dim"]), r["budget"]) for r in csv.DictReader(points.open())}
    return {meta[name]: value for name, value in values.items()}


@functools.cache
def _snapshots() -> dict[str, dict[Point, float]]:
    current_unch = {r["stem"]: r["macro_bpb"] for r in json.loads(CURRENT_MIX_UNCHEATABLE.read_text())}
    return {
        "released_natural": _load(RELEASED_NATURAL),
        "released_mix": _load(RELEASED_MIX),
        "released_unch": _uncheatable(json.loads(RELEASED_MIX_UNCHEATABLE.read_text()), RELEASED_MIX),
        "current_natural": _load(CURRENT_NATURAL),
        "current_mix": _load(CURRENT_MIX),
        "current_unch": _uncheatable(current_unch, CURRENT_MIX),
    }


def best(points: dict[Point, float], method: str, dim: int) -> float:
    return min(v for (m, d, _), v in points.items() if m == method and d == dim)


def matched(a: dict[Point, float], method_a: str, b: dict[Point, float], method_b: str) -> list[tuple[float, float]]:
    """(a, b) BPB pairs over the cells both ran, at the paper's three sizes (``alt_baselines.matched``)."""
    return [
        (a[k], b[(method_b, k[1], k[2])])
        for k in a
        if k[0] == method_a and k[1] in DIMS and (method_b, k[1], k[2]) in b
    ]


def _lower_pct(released: dict, current: dict, base: str, ours: str, dim: int) -> float:
    return PERCENT * (best(released, base, dim) - best(current, ours, dim)) / best(released, base, dim)


def _natural_gap(ref: str, other: str) -> tuple[int, int, float]:
    """(matched cells, cells where ``ref`` is lower, mean (other - ref) / other in %) on the natural snapshots."""
    s = _snapshots()
    pairs = matched(
        s["current_natural"] | s["released_natural"], ref, s["current_natural"] | s["released_natural"], other
    )
    rel = [PERCENT * (o - r) / o for r, o in pairs]
    return len(pairs), sum(o > r for r, o in pairs), sum(rel) / len(rel)


def _gain(natural: dict, mix: dict, natural_method: str, mix_method: str) -> tuple[int, float]:
    gains = [PERCENT * (a - b) / a for a, b in matched(natural, natural_method, mix, mix_method)]
    return len(gains), sum(gains) / len(gains)


def c80() -> dict[str, float]:
    """Filtering a release penalizes cross-crawl deduplication: tokens kept by each filtered release."""
    tokens = pool_tokens(RERUN_CURATION_PLAN)

    def kept(released: str, reproduced: str) -> float:
        return PERCENT * tokens[released] / tokens[reproduced]

    return {
        "dclm_kept_pct": kept(DCLM_BASELINE[0], DCLM_REPRO[0]),
        "fineweb_kept_tens_pct": kept(FINEWEB[0], FINEWEB_REPRO[0]) / 10,
        "fineweb_edu_kept_tens_pct": kept(FINEWEB_EDU[0], FINEWEB_EDU_REPRO) / 10,
        "nemotron_kept_pct": kept(NEMOTRON[0], NEMOTRON_REPRO[0]),
        "atlantic_kept_pct": kept(ATLANTIC_CC, GC_CASCADE[0]),
    }


def c81() -> dict[str, float]:
    """GC-Cascade and GC-LLM against the released baselines, best observed BPB, with Olmix mixing."""
    s = _snapshots()
    llm_wins = [
        _lower_pct(s[f"released_{suite}"], s[f"current_{suite}"], base[1], GC_LLM[1], dim) > 0
        for suite in ("mix", "unch")
        for base in (DCLM_BASELINE, NEMOTRON)
        for dim in DIMS
    ]
    return {
        "cascade_vs_dclm_olmix_2p9b": _lower_pct(
            s["released_mix"], s["current_mix"], DCLM_BASELINE[1], GC_CASCADE[1], 2432
        ),
        "cascade_vs_nemotron_olmix_2p9b": _lower_pct(
            s["released_mix"], s["current_mix"], NEMOTRON[1], GC_CASCADE[1], 2432
        ),
        "cascade_vs_dclm_unch_2p9b": _lower_pct(
            s["released_unch"], s["current_unch"], DCLM_BASELINE[1], GC_CASCADE[1], 2432
        ),
        "cascade_vs_nemotron_unch_2p9b": _lower_pct(
            s["released_unch"], s["current_unch"], NEMOTRON[1], GC_CASCADE[1], 2432
        ),
        "llm_beats_both_every_size": float(all(llm_wins)),
        "llm_vs_dclm_olmix_2p9b": _lower_pct(s["released_mix"], s["current_mix"], DCLM_BASELINE[1], GC_LLM[1], 2432),
    }


def c82() -> dict[str, float]:
    """The reproductions against their releases, with Olmix mixing, over matched cells."""
    s = _snapshots()
    values: dict[str, float] = {}
    for key, (current, released) in {
        "dclm": (DCLM_REPRO, DCLM_BASELINE),
        "nemotron": (NEMOTRON_REPRO, NEMOTRON),
        "fineweb": (FINEWEB_REPRO, FINEWEB),
    }.items():
        diffs = [a - b for a, b in matched(s["current_mix"], current[1], s["released_mix"], released[1])]
        values[f"{key}_repro_better"] = sum(d < 0 for d in diffs)
        values[f"{key}_cells"] = len(diffs)
        values[f"{key}_mean_gap"] = -sum(diffs) / len(diffs)
    values["fineweb_neither_consistent"] = float(0 < values["fineweb_repro_better"] < values["fineweb_cells"])
    return values


def c83() -> dict[str, float]:
    """Without mixing: GC-Cascade against the released baselines, and Olmix's gain for the released baselines."""
    s = _snapshots()
    cells, cascade_wins, dclm_gap = _natural_gap(GC_CASCADE[0], DCLM_BASELINE[0])
    beaten = sum(
        n == wins for n, wins, _ in (_natural_gap(GC_CASCADE[0], m) for m in (NEMOTRON[0], FINEWEB[0], FINEWEB_EDU[0]))
    )
    gains = {
        key: _gain(s["released_natural"], s["released_mix"], natural, mixed)
        for key, (natural, mixed) in {
            "dclm": DCLM_BASELINE,
            "nemotron": NEMOTRON,
            "fineweb": FINEWEB,
            "fineweb_edu": FINEWEB_EDU,
        }.items()
    }
    tokens = pool_tokens(RERUN_CURATION_PLAN)
    return {
        "within_pct_of_dclm": abs(dclm_gap),
        "matched_pairs": cells,
        "dclm_lower_in": cells - cascade_wins,
        "cascade_beats_everywhere": beaten,
        "gain_dclm_pct": gains["dclm"][1],
        "gain_nemotron_pct": gains["nemotron"][1],
        "gain_fineweb_pct": gains["fineweb"][1],
        "gain_cascade_pct": _gain(s["current_natural"], s["current_mix"], GC_CASCADE[0], GC_CASCADE[1])[1],
        "fineweb_edu_raise_pct": -gains["fineweb_edu"][1],
        "fineweb_edu_tokens_b": tokens[FINEWEB_EDU[0]] / BILLION,
        "fineweb_pairs": gains["fineweb"][0],
        "fineweb_edu_pairs": gains["fineweb_edu"][0],
    }


def c84() -> dict[str, float]:
    """Atlantic-CC filtered to the pool, without mixing."""
    tokens = pool_tokens(RERUN_CURATION_PLAN)
    worse = [_natural_gap(ATLANTIC_CC, other) for other in (GC_CASCADE[0], DCLM_BASELINE[0])]
    beats = [_natural_gap(ATLANTIC_CC, other) for other in (NEMOTRON[0], FINEWEB[0], FINEWEB_EDU[0])]
    return {
        "atlantic_tokens_b": tokens[ATLANTIC_CC] / BILLION,
        "cascade_tokens_b": tokens[GC_CASCADE[0]] / BILLION,
        "worse_everywhere": sum(wins == 0 for _, wins, _ in worse),
        "behind_cascade_pct": -worse[0][2],
        "behind_dclm_pct": -worse[1][2],
        "beats_everywhere": sum(n == wins for n, wins, _ in beats),
        "ahead_of_nemotron_pct": beats[0][2],
        "ahead_of_finewebs_floor_pct": min(beats[1][2], beats[2][2]),
    }


def _figure_winners(rows: list[tuple[str, int, float, float]]) -> dict[tuple[int, float], str]:
    cells: dict[tuple[int, float], dict[str, float]] = {}
    for method, dim, budget, bpb in rows:
        if dim in DIMS:
            cells.setdefault((dim, budget), {})[method] = bpb
    return {cell: min(bpbs, key=bpbs.get) for cell, bpbs in cells.items() if len(bpbs) > 1}


def c85() -> dict[str, float]:
    """The captions of the three alternative-baseline figures."""
    olmix = _figure_winners(
        [(r.method, r.hidden_dim, float(r.budget), r.bpb[OLMIX51]) for r in load_records(FIGURE_OLMIX)]
    )
    unch = _figure_winners(
        [
            (r["method"], r["dim"], float(r["stem"].split("-expFM_natural-")[1].split("-d")[0]), r["macro_bpb"])
            for r in json.loads(FIGURE_UNCHEATABLE.read_text())
        ]
    )
    gc = {GC_LLM[1], GC_CASCADE[1]}
    large = [arm for (_, budget), arm in olmix.items() if budget >= LARGE_BUDGET]
    dclm_in_smaller_half = 0
    for dim in DIMS:
        budgets = sorted(b for d, b in olmix if d == dim)
        ranks = [budgets.index(b) for (d, b), arm in olmix.items() if d == dim and arm == DCLM_BASELINE[1]]
        dclm_in_smaller_half += all(rank < len(budgets) / 2 for rank in ranks)
    s = _snapshots()
    main_cells = {(d, b) for _, d, b in s["current_natural"]}
    atlantic_cells = {(d, b) for m, d, b in s["released_natural"] if m == ATLANTIC_CC}
    [(missing_dim, missing_budget)] = sorted(main_cells - atlantic_cells)
    params = {r.hidden_dim: r.total_params for r in load_records(FIGURE_OLMIX)}
    _, _, dclm_gap = _natural_gap(GC_CASCADE[0], DCLM_BASELINE[0])
    others = (NEMOTRON[0], FINEWEB[0], FINEWEB_EDU[0], RESILIPARSE[0], ATLANTIC_CC)
    return {
        "olmix_gc_lowest": sum(arm in gc for arm in olmix.values()),
        "olmix_settings": len(olmix),
        "olmix_gc_lowest_at_large_budgets": float(all(arm in gc for arm in large)),
        "olmix_large_budget": LARGE_BUDGET,
        "olmix_dclm_lowest_only_in_smaller_half_sizes": dclm_in_smaller_half,
        "unch_cascade_lowest": sum(arm == GC_CASCADE[1] for arm in unch.values()),
        "unch_settings": len(unch),
        "unch_llm_lowest": sum(arm == GC_LLM[1] for arm in unch.values()),
        "natural_missing_runs": len(main_cells - atlantic_cells),
        "natural_missing_params_m": params[missing_dim] / 1e6,
        "natural_missing_budget": float(missing_budget),
        "natural_within_pct_of_dclm": abs(dclm_gap),
        "natural_cascade_beats_everywhere": sum(
            n == wins for n, wins, _ in (_natural_gap(GC_CASCADE[0], other) for other in others)
        ),
    }
