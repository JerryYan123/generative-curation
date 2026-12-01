# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of §5 (with the abstract, introduction and conclusion numbers it supports) and of App F, G, I, K and M.

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``. The final paper
(Overleaf commit e91ca83) reports the c075 rerun: the reproduced baselines and the c075-deduplicated corpora. The
BPB comparisons read the inputs of the paper's figures as registered (the Olmix-51 records of ``fig:main-results``
and the completion records of ``fig:main-results-uncheatable``). FineWeb, which those figures leave out, comes from
the point snapshots ``paper_numbers_rerun.py`` read for the headline numbers (frozen with ``fig:natural-mix``); they
hold the same values for the plotted arms. The domain claims read the MMLU rollup of ``fig:domain-comparison-1b`` and
``-157``, and the single-spec claim the records of ``fig:single_spec``. Pool sizes come from the rerun's curation
plan, mixtures from the rerun's mixture files, and the deduplication and decontamination settings from the code
and run summaries of the three c075 corpora.
"""

import functools
import gzip
import json
import math
import re
from pathlib import Path

from generative_curation.claims import asrun
from generative_curation.claims.bpb import (
    BASELINES,
    FIGURE_ARMS,
    FIGURE_BASELINES,
    SIZES,
    Arm,
    Run,
    best,
    best_reductions,
    cells,
    lowest_by_cell,
    olmix_runs,
    reduction_percent,
    snapshot_olmix_runs,
    snapshot_uncheatable_runs,
    uncheatable_runs,
)
from generative_curation.pretraining import adamh
from generative_curation.pretraining.asrun import (
    SWEEPS,
    TAG,
    class_constants,
    constant,
    function,
    marin_modules,
    paper_style_stand_in,
    pool_tokens,
)
from generative_curation.pretraining.by_size import RERUN_20261201, RERUN_CURATION_PLAN
from generative_curation.pretraining.domain_bars import BARS_RERUN, BARS_SCRIPT, MMLU_LOADER, rollup_filesystem
from generative_curation.pretraining.olmo_bpb import load_records, olmix51_tasks

HERE = Path(__file__).parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
RERUN = CACHE / "rerun_dec1"
OLMIX_RECORDS = RERUN / "olmix51_records_asof_2026-11-28T051329Z.json"  # fig:main-results
UNCHEATABLE_CACHE = RERUN / "uncheatable_gcs_records_rerun_rerun_final.json"  # fig:main-results-uncheatable
SINGLE_SPEC_RECORDS = RERUN / "olmix51_records_asof_2026-11-30T154939Z.json"  # fig:single_spec
ROLLUP = RERUN / "mmlu_rollup_asof_2026-11-30T155738Z.csv.gz"  # fig:domain-comparison-1b, -157
# paper_numbers_rerun.py's MIX_CSV and MIX_UNCH (written 2026-11-30 by natural_mix_stats.py and paper_numbers_rerun.py).
SNAPSHOTS = REPO / "sections" / "app_natural_mix" / "cache" / "natural_mix_rerun"
MIX_POINTS = SNAPSHOTS / "mix_olmix51_points_rerun.csv"
MIX_UNCHEATABLE = SNAPSHOTS / "mix_uncheatable_rerun.json"
CLAIMS = CACHE / "claims_dec1"
MIXTURES = CLAIMS / "mixtures"
DECON = CLAIMS / "decon"
GENERAL_MIX = "{arm}_10k_R3e10_k20_olmixexact_lambda0p01.json"
DOMAIN_MIX = "{arm}_10k_R1e11_k20_{target}_clp_lambda0p05.json"
POOL = REPO / "sections" / "sec4_gc_cascade" / "cache" / "claims" / "dclm_400m_1x_warcs.txt.gz"
FIGURE_1_DIR = REPO / "sections" / "sec1_intro" / "vendored" / "rerun_20261201"
FIGURE_1 = FIGURE_1_DIR / "plot_fig1_rerun.py"  # the rerun panel's corpus-size labels (RELEASED)
FIGURE_1_BASE = FIGURE_1_DIR / "plot_olmixexact_min_bpb_vs_corpus.py"  # the panel script's own RELEASED_TOKENS
UNCHEATABLE_SCRIPT = TAG / "plot_olmixexact_uncheatable_by_size.py"
FIGURE_4 = RERUN_20261201 / "plot_olmixexact_bpb_by_size.py"
MMLU_TABLE = TAG / "make_domain_comparison_table.py"
MMLU_SUBJECTS = TAG / "mmlu_olmes.py"
CURATOR_SPECS = REPO / "src/generative_curation/curator/vendored/extraction_specs.py"
FINEWEB_EDU = "fineweb_edu_repro_10k"  # reproduced on the pool; no Olmix mixture
FINEWEB_EDU_RELEASED = "fineweb_edu_10k_mix_olmixexact_lambda0p01"  # its key in the panel script's RELEASED_TOKENS
BARS_MODULE = "gc_rerun_plot_mmlu_bars_rerun"

BILLION, TRILLION = 1e9, 1e12
GC_ARMS = (Arm.GC_LLM, Arm.GC_CASCADE)
LARGE = (1536, 2432)  # the 1B and 2.9B models
SMALL = 512  # the 157M model
BASELINE_DATASETS = ("DCLM", "Nemotron-CC", "FineWeb", "FineWeb-Edu", "Resiliparse")  # §5.1.1
# "Our datasets continue to improve well into the 100B token range": the best observed run trained on more.
HUNDRED_BILLION = 100e9
# "Smaller datasets like DCLM saturate after 15--45B tokens": DCLM's best observed run trained within this range.
SATURATION_BAND = (15e9, 45e9)
PROXY = (512, 3e18)  # the swarm proxy of App G: the 157M ladder model at 3e18 FLOPs
MMLU_TARGETS = ("mmlu_stem", "mmlu_humanities", "mmlu_social_sciences")
# Olmix task families by key prefix (as-run olmix_tasks.build_olmix_exact_tasks); the rest are QA/RC tasks.
OLMIX_FAMILIES = {
    "code": ("codex_", "mt_mbpp_"),
    "math": ("minerva_math_",),
    "basic_skills": ("basic_skills_",),
    "mmlu": ("mmlu_",),
}
MMLU_GROUPS = ("STEM", "HUMANITIES", "SOCIAL_SCIENCES", "OTHER")
DECON_EVAL_SET = "full-val"
DECON_OVERLAP = 0.5  # a paragraph is contaminated when at least half of its 13-grams are eval phrases
DECON_DROP_SETS = "per-crawl"  # Marin's sample-based boilerplate lists (each crawl's and the global one)
PERCENT = 100


@functools.cache
def _olmix() -> tuple[Run, ...]:
    """The six figure arms from fig:main-results' records, and FineWeb from the headline snapshot."""
    fineweb = tuple(r for r in snapshot_olmix_runs(MIX_POINTS).values() if r.arm == Arm.FINEWEB)
    return olmix_runs(OLMIX_RECORDS) + fineweb


@functools.cache
def _uncheatable() -> tuple[Run, ...]:
    fineweb = tuple(r for r in snapshot_uncheatable_runs(MIX_UNCHEATABLE, MIX_POINTS) if r.arm == Arm.FINEWEB)
    return uncheatable_runs(UNCHEATABLE_CACHE) + fineweb


def _suites() -> tuple[tuple[Run, ...], ...]:
    return _olmix(), _uncheatable()


def _figure_runs(runs: tuple[Run, ...]) -> tuple[Run, ...]:
    return tuple(r for r in runs if r.arm in FIGURE_ARMS)


@functools.cache
def _plan_tokens() -> dict[str, int]:
    return pool_tokens(RERUN_CURATION_PLAN)


def _tokens(arm: Arm) -> int:
    return _plan_tokens()[arm.method]


def _released_t(name: str) -> float:
    """A released corpus's size in trillions, from the rerun Figure 1 panel's labels (``RELEASED``)."""
    return asrun.name_keyed_dict(FIGURE_1, "RELEASED")[name] / TRILLION


def _fineweb_edu_released_t() -> float:
    return constant(FIGURE_1_BASE, "RELEASED_TOKENS")[FINEWEB_EDU_RELEASED] / TRILLION


def _mixture(name: str) -> dict:
    return json.loads((MIXTURES / name).read_text())


def _general(arm: Arm) -> dict:
    return _mixture(GENERAL_MIX.format(arm=arm.value))


def _mix_arms() -> tuple[Arm, ...]:
    return (*FIGURE_ARMS, Arm.FINEWEB)


def c01() -> dict[str, float]:
    return {
        "ratio_vs_dclm": _tokens(Arm.GC_LLM) / _tokens(Arm.DCLM),
        "ratio_vs_nemotron": _tokens(Arm.GC_LLM) / _tokens(Arm.NEMOTRON),
    }


def c02() -> dict[str, float]:
    gaps = [g for runs in _suites() for g in best_reductions(runs, Arm.GC_LLM, (Arm.DCLM, Arm.NEMOTRON), SIZES)]
    return {"high_pct": max(gaps), "lower_in": sum(g > 0 for g in gaps), "comparisons": len(gaps), "low_pct": min(gaps)}


def c05() -> dict[str, float]:
    gaps = [g for runs in _suites() for g in best_reductions(runs, Arm.GC_CASCADE, (Arm.GC_LLM,), LARGE)]
    return {"low_pct": min(gaps), "high_pct": max(gaps)}


def c11() -> dict[str, float]:
    at_2p9b = best_reductions(_olmix(), Arm.GC_CASCADE, BASELINES, (2432,))
    pooled = best_reductions(_olmix(), Arm.GC_CASCADE, BASELINES, (None,))
    heading = best_reductions(_olmix(), Arm.GC_CASCADE, FIGURE_BASELINES, (2432,))
    return {
        "intro_low_pct": min(at_2p9b),
        "intro_high_pct": max(at_2p9b),
        "intro_datasets": len(BASELINES),
        "heading_low_pct": min(heading),
        "heading_high_pct": max(heading),
        "conclusion_low_pct": min(pooled),
        "conclusion_high_pct": max(pooled),
    }


def c12() -> dict[str, float]:
    return {"max_ratio_vs_dclm": max(_tokens(arm) for arm in GC_ARMS) / _tokens(Arm.DCLM)}


def _grid() -> tuple[tuple[int, ...], list[float]]:
    """fig:main-results' model sizes (the Figure 4 script's default ``--dims``) and the run budgets its records hold."""
    dims = tuple(constant(FIGURE_4, "PAPER_DIMS"))
    budgets = sorted({float(r.budget) for r in load_records(OLMIX_RECORDS) if r.hidden_dim in dims})
    return dims, budgets


def c26() -> dict[str, float]:
    dims, budgets = _grid()
    return {"sizes": len(dims), "budgets": len(budgets)}


def c27() -> dict[str, float]:
    return {
        "baseline_datasets": len(BASELINE_DATASETS),
        "fineweb_edu_tokens_t": _fineweb_edu_released_t(),
        "fineweb_edu_pool_tokens_b": _plan_tokens()[FINEWEB_EDU] / BILLION,
        "fineweb_edu_unmixed": float(not (MIXTURES / GENERAL_MIX.format(arm="fineweb_edu_repro")).exists()),
    }


def c28() -> dict[str, float]:
    """The c075 rule of the three corpora's drivers: one MinHash setting, then containment verification."""
    drivers = [asrun.rerun_source(name) for name in ("dedup_extracted.py", "dedup_resiliparse_warc_scaling.py")]
    cascade = asrun.rerun_source("docs.py")  # Atlantic-CC's rdedup, which deduplicated GC-Cascade's pool
    perms = {v for d in drivers for v in asrun.keyword_literals(d, "num_perms")} | {constant(cascade, "NUM_PERMS")}
    bands = {v for d in drivers for v in asrun.keyword_literals(d, "num_bands")} | {constant(cascade, "NUM_BANDS")}
    ngram = {v for d in drivers for v in asrun.keyword_literals(d, "ngram_size")} | {constant(cascade, "NGRAM_SIZE")}
    jaccard = {v for d in drivers for v in asrun.dict_literals(d, "approx_jaccard_threshold")}
    [perms], [bands], [ngram], [jaccard] = perms, bands, ngram, jaccard
    [containment] = asrun.keyword_literals(asrun.rerun_source("verified_dedup.py"), "minimum_containment")
    [word_ngram] = asrun.keyword_literals(asrun.rerun_source("verified_dedup.py"), "ngram_size")
    return {
        "permutations": perms,
        "bands": bands,
        "ngram_chars": ngram,
        "jaccard": jaccard,
        "containment_pct": PERCENT * containment,
        "containment_word_ngram": word_ngram,
    }


def _decon_summaries() -> dict[Arm, dict]:
    return {arm: json.loads((DECON / f"{arm.value}_summary.json").read_text()) for arm in (*GC_ARMS, Arm.RESILIPARSE)}


def c29() -> dict[str, float]:
    """Decon v4 (full-val) as run on the three corpora: eval set, matching rule, boilerplate lists, removals."""
    summaries = _decon_summaries()
    filter_config = asrun.rerun_source("decon_8m.py")
    ngram = set(asrun.keyword_literals(filter_config, "ngram_length"))
    overlap = set(asrun.keyword_literals(filter_config, "overlap_threshold"))
    [min_matches] = {s["min_matched_features"] for s in summaries.values()}
    [pool_df] = {s["pool_drop_min_df"] for s in summaries.values()}
    [code_df] = {s["code_drop_min_df"] for s in summaries.values()}
    [eval_set] = {s["eval_set"] for s in summaries.values()}
    [drop_sets] = {s["drop_sets"] for s in summaries.values()}
    # GC-LLM's summary names a us-central1 copy of the reference counts; the other two name the pool itself.
    pools = (re.search(r"/(\d+)warcs$", s["reference_pool"]) for s in summaries.values())
    [reference_warcs] = {int(m[1]) for m in pools if m}
    if eval_set != DECON_EVAL_SET or drop_sets != DECON_DROP_SETS or overlap != {DECON_OVERLAP} or len(ngram) != 1:
        raise ValueError(f"unexpected decon settings: {eval_set}, {drop_sets} drop sets, overlap {overlap}, n {ngram}")
    [ngram] = ngram
    lmh = json.loads((DECON / "eval_corpus" / "lmh_manifest.json").read_text())
    aa = json.loads((DECON / "eval_corpus" / "aa_manifest.json").read_text())
    val = json.loads((DECON / "eval_corpus" / "val_manifest.json").read_text())
    removed = {arm: PERCENT * s["decon/docs_removed"] / s["decon/docs_in"] for arm, s in summaries.items()}
    return {
        "aa_benchmarks": len(aa["benchmarks"]),
        "lmh_tasks": len(lmh["configured_tasks"]),
        "overlap_threshold": DECON_OVERLAP,
        "ngram": ngram,
        "min_matched_13grams": min_matches,
        "pool_df_threshold": pool_df,
        "pool_min_crawls": constant(filter_config, "POOL_DROP_MIN_CRAWLS"),
        "code_df_threshold": code_df,
        "removed_pct_low": min(removed.values()),
        "removed_pct_high": max(removed.values()),
        "reference_pool_warcs": reference_warcs,
        "paloma_subsets": sum(name.startswith("paloma_") for name in val),
        "uncheatable_subsets": sum(name.startswith("uncheatable_") for name in val),
        "lima": float("lima" in val),
        "removed_pct_gc_cascade": removed[Arm.GC_CASCADE],
        "removed_pct_gc_llm": removed[Arm.GC_LLM],
        "removed_pct_resiliparse": removed[Arm.RESILIPARSE],
    }


def c30() -> dict[str, float]:
    general = [_general(arm) for arm in _mix_arms()]
    domains = {key for mix in general for key in mix["natural"]}
    [swarm] = {mix["swarm_runs"] for mix in general}
    return {
        "cells": len(domains),
        "topics": len({key.split("_")[0] for key in domains}),
        "quality_bins": len({key.split("_")[1] for key in domains}),
        "proxies": swarm,
        "tasks": len(olmix51_tasks()),
        "mmlu_mixes": len(MMLU_TARGETS),
    }


def c31() -> dict[str, float]:
    (small, medium, large), budgets = _grid()
    params = {r.hidden_dim: r.total_params for r in load_records(OLMIX_RECORDS)}
    return {
        "params_157m_m": params[small] / 1e6,
        "params_998m_m": params[medium] / 1e6,
        "params_2p9b_b": params[large] / BILLION,
        "hidden_157m": small,
        "hidden_998m": medium,
        "hidden_2p9b": large,
        "budgets": len(budgets),
        "budget_min": budgets[0],
        "budget_max": budgets[-1],
        "dclm_tokens_b": _tokens(Arm.DCLM) / BILLION,
        "nemotron_tokens_b": _tokens(Arm.NEMOTRON) / BILLION,
        "nemotron_org_tokens_b": _tokens(Arm.NEMOTRON_ORG) / BILLION,
        "fineweb_tokens_b": _tokens(Arm.FINEWEB) / BILLION,
        "cascade_tokens_b": _tokens(Arm.GC_CASCADE) / BILLION,
        "llm_tokens_b": _tokens(Arm.GC_LLM) / BILLION,
        "resiliparse_tokens_b": _tokens(Arm.RESILIPARSE) / BILLION,
    }


def c32() -> dict[str, float]:
    return {"dclm_tokens_t": _released_t("DCLM"), "nemotron_tokens_t": _released_t("NEMO")}


def c33() -> dict[str, float]:
    window = re.search(r"FROZEN (\d{4})-(\d{2})-(\d{2})→(\d{2})-(\d{2})", UNCHEATABLE_SCRIPT.read_text())
    year, month, first, last_month, last = (int(g) for g in window.groups())
    if last_month != month:
        raise ValueError(f"the eval window spans months {month} and {last_month}; the claim prints one month")
    tasks = olmix51_tasks()
    families = {name: sum(t.startswith(prefixes) for t in tasks) for name, prefixes in OLMIX_FAMILIES.items()}
    return {
        "split_month": month,
        "split_first_day": first,
        "split_last_day": last,
        "split_year": year,
        "tasks": len(tasks),
        "coding": families["code"],
        "math": families["math"],
        "qa_rc": len(tasks) - sum(families.values()),
        "basic_skills": families["basic_skills"],
        "mmlu_categories": families["mmlu"],
    }


def c34() -> dict[str, float]:
    """The main-results paragraph: who leads at small budgets, and the best observed BPB by size, on both suites."""
    dclm_first = 0
    cascade_large = 0
    llm_small = 0
    for runs in _suites():
        figure = _figure_runs(runs)
        lowest = lowest_by_cell(figure, FIGURE_ARMS)
        for dim in SIZES:
            smallest = min(budget for (d, budget) in lowest if d == dim)
            dclm_first += lowest[(dim, smallest)] == Arm.DCLM
        best_arm = {dim: min(FIGURE_ARMS, key=lambda arm, dim=dim: best(figure, arm, dim).bpb) for dim in SIZES}
        cascade_large += sum(best_arm[dim] == Arm.GC_CASCADE for dim in LARGE)
        llm_small += best(figure, Arm.GC_LLM, SMALL).bpb < best(figure, Arm.GC_CASCADE, SMALL).bpb
    olmix = _figure_runs(_olmix())
    return {
        "dclm_lowest_at_smallest_budget": float(dclm_first == len(SIZES) * len(_suites())),
        "cascade_lowest_best_large_size_suites": cascade_large,
        "llm_below_cascade_157m_both_suites": float(llm_small == len(_suites())),
        "llm_best_olmix_157m": best(olmix, Arm.GC_LLM, SMALL).bpb,
        "cascade_best_olmix_157m": best(olmix, Arm.GC_CASCADE, SMALL).bpb,
        "llm_below_cascade_157m_olmix_pct": reduction_percent(
            best(olmix, Arm.GC_CASCADE, SMALL).bpb, best(olmix, Arm.GC_LLM, SMALL).bpb
        ),
    }


def c35() -> dict[str, float]:
    low, high = SATURATION_BAND
    dclm = [best(_olmix(), Arm.DCLM, dim) for dim in SIZES]
    largest = {dim: max(r.budget for r in _olmix() if r.arm == Arm.DCLM and r.dim == dim) for dim in SIZES}
    beyond = sum(
        max(best(runs, arm, dim).tokens for dim in SIZES) > HUNDRED_BILLION for runs in _suites() for arm in GC_ARMS
    )
    return {
        "dclm_best_within_15_to_45b": sum(low <= r.tokens <= high for r in dclm),
        "dclm_best_before_largest_budget": sum(r.budget < largest[r.dim] for r in dclm),
        "dclm_unique_tokens_b": _tokens(Arm.DCLM) / BILLION,
        "gc_suites_best_beyond_100b": beyond,
        **{f"dclm_best_tokens_b_{SIZES[r.dim]}": r.tokens / BILLION for r in dclm},
    }


def c36() -> dict[str, float]:
    released = [_released_t(name) for name in ("DCLM", "NEMO", "FW")] + [_fineweb_edu_released_t()]
    return {"released_min_t": min(released), "released_max_t": max(released)}


@functools.cache
def _bars() -> tuple[dict, dict, frozenset]:
    """The bars as ``plot_mmlu_bars_rerun`` draws the paper's "common" variant from the frozen rollup.

    Returns ({(corpus, target, dim): bar height}, {(target, dim): budgets every row has}, the domain-mixture rows).
    """
    vendored = [
        (f"{SWEEPS}.olmo_bpb.mmlu_olmes", MMLU_SUBJECTS),
        (f"{SWEEPS}.plot_domain_v2_mmlu", MMLU_LOADER),
        (f"{SWEEPS}.make_domain_comparison_table", MMLU_TABLE),
        (f"{SWEEPS}.plot_domain_comparison_bars", TAG / BARS_SCRIPT),
        (BARS_MODULE, BARS_RERUN),
    ]
    with marin_modules([paper_style_stand_in(), rollup_filesystem(ROLLUP)], vendored) as modules:
        script, bars = modules[BARS_MODULE], modules[f"{SWEEPS}.plot_domain_comparison_bars"]
        per_budget = script.per_budget()
        common = {
            (t, d): set.intersection(*[set(per_budget.get((c, t, d), {})) for _, c, _ in script.ROWS])
            for t in bars.TARGETS
            for d in bars.DIMS
        }
        heights = script.best(per_budget, lambda t, d: common[(t, d)])
        return heights, common, frozenset(c for _, c, _ in script.ROWS)


def _domain_figure(dim: int) -> dict[str, float]:
    heights, common, mixed_rows = _bars()
    swept = sorted({b for (_, d), budgets in common.items() if d == dim for b in budgets})
    top = [
        max((key for key in heights if key[1] == target and key[2] == dim), key=heights.get)[0]
        for target in MMLU_TARGETS
    ]
    return {
        "sweep_min": swept[0],
        "sweep_max": swept[-1],
        "domain_mix_bars": sum(key[2] == dim and key[0] in mixed_rows for key in heights),
        "other_bars": sum(key[2] == dim and key[0] not in mixed_rows for key in heights),
        "cascade_top": sum(corpus == f"{Arm.GC_CASCADE.value}_10k" for corpus in top),
        "gc_top": sum(corpus in {f"{arm.value}_10k" for arm in GC_ARMS} for corpus in top),
    }


def c37() -> dict[str, float]:
    fig5, fig12 = _domain_figure(1536), _domain_figure(512)
    return {
        "fig5_sweep_min": fig5["sweep_min"],
        "fig5_sweep_max": fig5["sweep_max"],
        "fig5_domain_mix_bars": fig5["domain_mix_bars"],
        "fig5_other_bars": fig5["other_bars"],
        "fig5_cascade_top_domains": fig5["cascade_top"],
        "text_gc_best_domains": fig5["gc_top"],
        "fig12_sweep_min": fig12["sweep_min"],
        "fig12_sweep_max": fig12["sweep_max"],
        "fig12_domain_mix_bars": fig12["domain_mix_bars"],
        "fig12_other_bars": fig12["other_bars"],
        "fig12_gc_top_domains": fig12["gc_top"],
    }


def c58() -> dict[str, float]:
    mixture = _general(Arm.GC_LLM)
    domains = len(mixture["natural"])
    clip = function(asrun.source("olmix_sample.py"), "minimum_weight_for_m", {})
    [tokens] = {r.tokens for r in _olmix() if (r.dim, r.budget) == PROXY}
    edges = constant(asrun.source("artifact.py"), "BUCKET_EDGES")
    return {
        **{f"quality_cut_{i}": edge for i, edge in enumerate(edges, start=1)},
        "proxies": constant(asrun.source("launch_olmix_swarm.py"), "SWARM_SIZE"),
        "concentration_min": constant(asrun.source("launch_olmix_swarm.py"), "STRENGTH_MIN"),
        "concentration_max": constant(asrun.source("launch_olmix_swarm.py"), "STRENGTH_MAX"),
        "weight_clip": clip(domains),
        "proxies_per_domain_plus_one": mixture["swarm_runs"] / (domains + 1),
        "domains": domains,
        "proxy_tokens_b": tokens / BILLION,
    }


def c59() -> dict[str, float]:
    tasks = olmix51_tasks()
    subjects = {group: constant(MMLU_SUBJECTS, f"MMLU_{group}") for group in MMLU_GROUPS}
    return {
        "mbpp_languages": sum(t.startswith("mt_mbpp_") for t in tasks),
        "minerva_subjects": sum(t.startswith("minerva_math_") for t in tasks),
        "mmlu_categories": sum(t.startswith("mmlu_") for t in tasks),
        "olmix_metrics": len(tasks) + 1,  # the 51 tasks plus the dropped basic_skills parent aggregate
        "basic_skills_subskills": sum(t.startswith("basic_skills_") for t in tasks),
        "mmlu_subjects": sum(len(s) for s in subjects.values()),
        "mmlu_shots": constant(MMLU_SUBJECTS, "MMLU_NUM_SHOTS"),
        "stem_subjects": len(subjects["STEM"]),
        "humanities_subjects": len(subjects["HUMANITIES"]),
        "social_science_subjects": len(subjects["SOCIAL_SCIENCES"]),
    }


def _held_cells(mix: dict) -> list[str]:
    """Cells no swarm mixture sampled: they keep their natural share in the solved mixture."""
    held = [cell for cell, share in mix["natural"].items() if math.isclose(share, mix["weights"][cell], rel_tol=1e-12)]
    if len(held) != len(mix["natural"]) - mix["live_domains"]:
        raise ValueError(f"{len(held)} cells sit at their natural share, not the {mix['live_domains']} unsampled")
    return held


def c60() -> dict[str, float]:
    values: dict[str, float] = {}
    shares = []
    for arm, key in ((Arm.GC_LLM, "llm"), (Arm.GC_CASCADE, "cascade")):
        mix = _general(arm)
        held = _held_cells(mix)
        values[f"{key}_held_cells"] = len(held)
        values["cells"] = len(mix["natural"])
        shares.append(PERCENT * sum(mix["natural"][cell] for cell in held))
        values[f"{key}_held_share_pct"] = shares[-1]
    values["held_share_below_1pct"] = float(max(shares) < 1)
    return values


def c61() -> dict[str, float]:
    general = _general(Arm.GC_LLM)
    domain = [_mixture(DOMAIN_MIX.format(arm=arm.value, target=t)) for arm in GC_ARMS for t in MMLU_TARGETS]
    [domain_lambda] = {m["kl_reg"] for m in domain}
    [domain_tokens] = {m["requested_tokens"] for m in domain}
    [domain_k] = {m["repetition_factor"] for m in domain}
    return {
        "general_lambda": general["kl_reg"],
        "general_r_b": general["requested_tokens"] / BILLION,
        "general_k": general["repetition_factor"],
        "domain_lambda": domain_lambda,
        "domain_r_b": domain_tokens / BILLION,
        "domain_k": domain_k,
        "cap_tightening": domain_tokens / general["requested_tokens"],
    }


def c62() -> dict[str, float]:
    recipe = adamh.recipe()
    reference = re.search(
        r"Reference point \(B0=(\d+), H0=(\d+), T0=([\d.e]+), seq_len=(\d+)\)", adamh.SOURCE.read_text()
    )
    return {
        "b0": recipe["reference_batch_size"],
        "d0_billions": float(reference[3]) / BILLION,
        "hidden": int(reference[2]),
        "seq_len": constant(adamh.SOURCE, "SEQ_LEN"),
        "lr0": recipe["lr_base"],
        "adam_lr0": recipe["adam_lr_base"],
        "epsilon0": recipe["epsilon_base"],
        "beta2_0": recipe["beta2_base"],
    }


def c63() -> dict[str, float]:
    fields = class_constants(adamh.SOURCE, adamh.HEURISTIC)
    offset = fields["base_hidden_layer_ratio"] - fields["layer_formula_offset"]
    scale = fields["layer_scaling_factor"]
    trained = {
        r.hidden_dim: int(re.search(r"-L(\d+)-", r.run_stem)[1])
        for r in load_records(OLMIX_RECORDS)
        if r.hidden_dim in constant(FIGURE_4, "PAPER_DIMS")
    }
    return {
        "head_dim": fields["hidden_head_ratio"],
        "mlp_ratio": fields["mlp_ratio"],
        "layer_offset": offset,
        "layer_scale": scale,
        "layer_formula_matches_runs": sum(
            round(d / (offset + scale * math.log2(d))) == layers for d, layers in trained.items()
        ),
        "steps_log2": adamh.recipe()["steps_per_run_log2"],
        "lr_cap_exponent": math.log10(fields["max_learning_rate"]),
        "beta2_floor": fields["min_beta2"],
        "min_batch": fields["min_batch_size"],
    }


def c64() -> dict[str, float]:
    output = constant(asrun.source("run_extract_standalone.py"), "MAX_OUTPUT_TOKENS")
    document = constant(asrun.source("run_extract_standalone.py"), "MAX_DOC_TOKENS")
    return {"context_tokens": document + output, "output_tokens": output}


def c65() -> dict[str, float]:
    """App M: Single-Spec (High Quality) against the c075 GC corpora, on fig:single_spec's records."""
    grid = cells(olmix_runs(SINGLE_SPEC_RECORDS), (Arm.SINGLE_SPEC, *GC_ARMS))
    lead_over_cascade = []
    below_llm_everywhere = 0
    below_cascade_at_smallest = 0
    for dim in LARGE:
        shared = sorted(b for (d, b), arms in grid.items() if d == dim and len(arms) == 3)
        lead_over_cascade += [grid[(dim, b)][Arm.GC_CASCADE] - grid[(dim, b)][Arm.SINGLE_SPEC] for b in shared]
        below_llm_everywhere += all(grid[(dim, b)][Arm.SINGLE_SPEC] < grid[(dim, b)][Arm.GC_LLM] for b in shared)
        below_cascade_at_smallest += grid[(dim, shared[0])][Arm.SINGLE_SPEC] < grid[(dim, shared[0])][Arm.GC_CASCADE]
    rules = constant(CURATOR_SPECS, "_HIGH_QUALITY_RULES")
    with gzip.open(POOL, "rt") as fh:
        warcs = sum(1 for line in fh if line.strip())
    return {
        "pool_warcs": warcs,
        "prose_words": int(re.search(r"roughly (\d+) or more words", rules)[1]),
        "keep_one_in": int(re.search(r"only about 1 in (\d+) pages should pass", rules)[1]),
        "max_lead_over_cascade": max(lead_over_cascade),
        "below_cascade_at_smallest_budget_sizes": below_cascade_at_smallest,
        "below_llm_at_every_budget_sizes": below_llm_everywhere,
        "single_spec_tokens_b": _tokens(Arm.SINGLE_SPEC) / BILLION,
        "llm_tokens_b": _tokens(Arm.GC_LLM) / BILLION,
        "cascade_tokens_b": _tokens(Arm.GC_CASCADE) / BILLION,
    }


def c72() -> dict[str, float]:
    """Figure 4's caption: who has the lowest best observed Olmix BPB at each size, and DCLM's small-budget lead."""
    runs = _figure_runs(_olmix())
    lowest_best = {dim: min(FIGURE_ARMS, key=lambda arm: best(runs, arm, dim).bpb) for dim in SIZES}
    winners = lowest_by_cell(runs, FIGURE_ARMS)
    smallest = {dim: min(b for d, b in winners if d == dim) for dim in SIZES}
    largest = {dim: max(r.budget for r in runs if r.arm == Arm.DCLM and r.dim == dim) for dim in SIZES}
    return {
        "cascade_lowest_best_large_sizes": sum(lowest_best[dim] == Arm.GC_CASCADE for dim in LARGE),
        "llm_lowest_best_157m": float(lowest_best[512] == Arm.GC_LLM),
        "dclm_lowest_at_smallest_budget_sizes": sum(winners[(dim, smallest[dim])] == Arm.DCLM for dim in SIZES),
        "dclm_worse_at_largest_than_best_sizes": sum(
            next(r.bpb for r in runs if (r.arm, r.dim, r.budget) == (Arm.DCLM, dim, largest[dim]))
            > best(runs, Arm.DCLM, dim).bpb
            for dim in SIZES
        ),
    }


def c73() -> dict[str, float]:
    """Figure 11's caption: per-budget winners on Uncheatable Eval."""
    winners = lowest_by_cell(_figure_runs(_uncheatable()), FIGURE_ARMS)
    dclm_only_smaller = 0
    for dim in SIZES:
        budgets = sorted(b for d, b in winners if d == dim)
        dclm = [budgets.index(b) for (d, b), arm in winners.items() if d == dim and arm == Arm.DCLM]
        dclm_only_smaller += all(rank < len(budgets) / 2 for rank in dclm)
    return {
        "cascade_lowest": sum(arm == Arm.GC_CASCADE for arm in winners.values()),
        "settings": len(winners),
        "llm_lowest": sum(arm == Arm.GC_LLM for arm in winners.values()),
        "dclm_lowest_only_in_smaller_half_sizes": dclm_only_smaller,
        "other_lowest": sum(arm not in (*GC_ARMS, Arm.DCLM) for arm in winners.values()),
    }


def c74() -> dict[str, float]:
    """App F's data-mixing cost: one swarm of 3e18-FLOP proxies per mixed corpus; FineWeb-Edu has no mixture."""
    [swarm] = {_general(arm)["swarm_runs"] for arm in _mix_arms()}
    _, budget = PROXY
    return {
        "proxies": swarm,
        "proxy_flops": budget,
        "flops_per_corpus": swarm * budget,
        "fineweb_edu_unmixed": float(not (MIXTURES / GENERAL_MIX.format(arm="fineweb_edu_repro")).exists()),
    }
