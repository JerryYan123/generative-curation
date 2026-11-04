# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of §5 (with the abstract and introduction numbers it supports) and of App F, G and J.

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``. The BPB
comparisons read the inputs of the paper's figures as registered: the Olmix-51 records of ``fig:main-results``
and the W&B Uncheatable Eval cache of ``fig:main-results-uncheatable``. The domain claims read the MMLU
rollups of ``fig:domain-comparison-1b`` and ``-157``, and the single-spec claim the snapshot of
``fig:single_spec``.
"""

import functools
import gzip
import json
import math
import re
import statistics
from pathlib import Path

from generative_curation.claims import asrun
from generative_curation.claims.bpb import (
    BASELINES,
    FIGURE_ARMS,
    SIZES,
    Arm,
    Run,
    best,
    best_reductions,
    cells,
    lowest_count,
    olmix_runs,
    uncheatable_runs,
)
from generative_curation.harness import load_entry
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
from generative_curation.pretraining.domain_bars import MMLU_LOADER, rollup_filesystem
from generative_curation.pretraining.olmo_bpb import OLMIX51, load_records, olmix51_tasks, snapshot_records
from generative_curation.registry import EntryRef

HERE = Path(__file__).parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
OLMIX_RECORDS = CACHE / "fig_main_results_nov3" / "olmix51_records_2026-11-03.json"
UNCHEATABLE_CACHE = CACHE / "paper_snapshot" / "wandb" / "uncheatable_cache_asof_2026-09-25T082305Z.json"
ROLLUP_1B = CACHE / "mmlu" / "rollup_asof_2026-11-02T0256Z.csv.gz"
ROLLUP_157M = CACHE / "mmlu" / "rollup_asof_2026-09-26T1050Z.csv.gz"
MIXTURES = CACHE / "claims" / "mixtures"
GENERAL_MIX = "{arm}_10k_R3e10_k20_olmixexact_lambda0p01.json"
DOMAIN_MIX = "{arm}_10k_R1e11_k20_{target}_clp_lambda0p05.json"
POOL = REPO / "sections" / "sec4_gc_cascade" / "cache" / "claims" / "dclm_400m_1x_warcs.txt.gz"
FIGURES = "sections/sec5_pretraining/figures.py"
FIGURE_1 = REPO / "src/generative_curation/pretraining/vendored/worktree_20261029/plot_olmixexact_min_bpb_vs_corpus.py"
UNCHEATABLE_SCRIPT = TAG / "plot_olmixexact_uncheatable_by_size.py"
FIGURE_4 = REPO / "src/generative_curation/pretraining/vendored/worktree_20261101/plot_olmixexact_bpb_by_size.py"
MMLU_TABLE = TAG / "make_domain_comparison_table.py"
MMLU_SUBJECTS = TAG / "mmlu_olmes.py"
CURATOR_SPECS = REPO / "src/generative_curation/curator/vendored/extraction_specs.py"

BILLION, TRILLION, TEN_BILLION = 1e9, 1e12, 1e10
GC_ARMS = (Arm.GC_LLM, Arm.GC_CASCADE)
RIVALS = (Arm.DCLM, Arm.NEMOTRON, Arm.RESILIPARSE)
RELEASED = (Arm.DCLM, Arm.NEMOTRON, Arm.FINEWEB, Arm.FINEWEB_EDU)
# "Our datasets continue to improve well into the 100B token range": the best observed run trained on more.
HUNDRED_BILLION = 100e9
PROXY = (512, 3e18)  # the swarm proxy of App F: the 157M ladder model at 3e18 FLOPs
NATURAL = "natural"  # the FineWeb-Edu bars are natural-distribution runs, not domain mixtures
# Olmix task families by key prefix (as-run olmix_tasks.build_olmix_exact_tasks); the rest are QA/RC tasks.
OLMIX_FAMILIES = {
    "code": ("codex_", "mt_mbpp_"),
    "math": ("minerva_math_",),
    "basic_skills": ("basic_skills_",),
    "mmlu": ("mmlu_",),
}
MMLU_GROUPS = ("STEM", "HUMANITIES", "SOCIAL_SCIENCES", "OTHER")


@functools.cache
def _olmix() -> tuple[Run, ...]:
    return olmix_runs(OLMIX_RECORDS)


@functools.cache
def _uncheatable() -> tuple[Run, ...]:
    return uncheatable_runs(UNCHEATABLE_CACHE)


def _suites() -> tuple[tuple[Run, ...], ...]:
    return _olmix(), _uncheatable()


@functools.cache
def _tokens() -> dict[Arm, int]:
    tokens = pool_tokens()
    return {arm: tokens[arm.method] for arm in Arm}


def _released_t(arm: Arm) -> float:
    """Figure 1's corpus-size label for ``arm``, in trillions (the panel script's ``RELEASED_TOKENS``)."""
    return constant(FIGURE_1, "RELEASED_TOKENS")[arm.method] / TRILLION


def _mixture(name: str) -> dict:
    return json.loads((MIXTURES / name).read_text())


def _figure(name: str) -> object:
    return load_entry(REPO, EntryRef(FIGURES, name))


def c01() -> dict[str, float]:
    tokens = _tokens()
    return {
        "ratio_vs_nemotron": tokens[Arm.GC_LLM] / tokens[Arm.NEMOTRON],
        "ratio_vs_dclm": tokens[Arm.GC_LLM] / tokens[Arm.DCLM],
    }


def c02() -> dict[str, float]:
    gaps = [g for runs in _suites() for g in best_reductions(runs, Arm.GC_LLM, (Arm.DCLM, Arm.NEMOTRON), SIZES)]
    return {"low_pct": min(gaps), "high_pct": max(gaps)}


def c05() -> dict[str, float]:
    gaps = [g for runs in _suites() for g in best_reductions(runs, Arm.GC_CASCADE, (Arm.GC_LLM,), (1536, 2432))]
    return {"low_pct": min(gaps), "high_pct": max(gaps)}


def c11() -> dict[str, float]:
    at_2p9b = best_reductions(_olmix(), Arm.GC_CASCADE, BASELINES, (2432,))
    pooled = best_reductions(_olmix(), Arm.GC_CASCADE, BASELINES, (None,))
    return {
        "intro_low_pct": min(at_2p9b),
        "intro_high_pct": max(at_2p9b),
        "heading_low_pct": min(pooled),
        "heading_high_pct": max(pooled),
        "conclusion_low_pct": min(pooled),
        "conclusion_high_pct": max(pooled),
    }


def c12() -> dict[str, float]:
    tokens = _tokens()
    return {"max_ratio_vs_baselines": max(tokens[Arm.GC_CASCADE] / tokens[base] for base in BASELINES)}


def c27() -> dict[str, float]:
    return {"baseline_datasets": len(BASELINES), "fineweb_edu_tokens_t": _released_t(Arm.FINEWEB_EDU)}


def c28() -> dict[str, float]:
    [perms] = set(asrun.keyword_literals(asrun.source("dedup_extracted.py"), "num_perms"))
    [bands] = set(asrun.keyword_literals(asrun.source("dedup_extracted.py"), "num_bands"))
    [ngram] = set(asrun.keyword_literals(asrun.source("dedup_extracted.py"), "ngram_size"))
    [jaccard] = set(asrun.dict_literals(asrun.source("dedup_extracted.py"), "approx_jaccard_threshold"))
    return {"permutations": perms, "bands": bands, "ngram_chars": ngram, "jaccard": jaccard}


def c29() -> dict[str, float]:
    # One rendered decontamination file per distinct lm-eval task of the CORE map (hellaswag 0- and 10-shot share one).
    benchmarks = {args[1] for args in asrun.constructor_args(asrun.source("task_mapping.py"), "TaskMapEntry")}
    return {
        "benchmarks": len(benchmarks),
        "ngram": asrun.argparse_default(asrun.source("decon_apply.py"), "--ngram-length"),
        "df_threshold": asrun.argparse_default(asrun.source("decon_apply.py"), "--df-threshold"),
    }


def c30() -> dict[str, float]:
    general = [_mixture(GENERAL_MIX.format(arm=arm.value)) for arm in (*FIGURE_ARMS, Arm.FINEWEB, Arm.FINEWEB_EDU)]
    domains = {key for mix in general for key in mix["natural"]}
    [swarm] = {mix["swarm_runs"] for mix in general}
    return {
        "cells": len(domains),
        "topics": len({key.split("_")[0] for key in domains}),
        "quality_bins": len({key.split("_")[1] for key in domains}),
        "proxies": swarm,
        "tasks": len(olmix51_tasks()),
        "mmlu_mixes": len(constant(MMLU_TABLE, "TARGETS")),
    }


def c31() -> dict[str, float]:
    small, medium, large = constant(FIGURE_4, "PAPER_DIMS")  # the Figure 4 script's default --dims
    records = [r for r in load_records(OLMIX_RECORDS) if r.method in {a.method for a in FIGURE_ARMS}]
    params = {r.hidden_dim: r.total_params for r in records}
    budgets = sorted({float(r.budget) for r in records if r.hidden_dim in (small, medium, large)})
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
        "dclm_tokens_b": _tokens()[Arm.DCLM] / BILLION,
        "nemotron_tokens_b": _tokens()[Arm.NEMOTRON] / BILLION,
    }


def c32() -> dict[str, float]:
    return {"dclm_tokens_t": _released_t(Arm.DCLM), "nemotron_tokens_t": _released_t(Arm.NEMOTRON)}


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
    llm_best = 0
    llm_scales_past_dclm = 0
    for runs in _suites():
        pair = cells(runs, (Arm.GC_LLM, Arm.DCLM))
        for dim in SIZES:
            llm = best(runs, Arm.GC_LLM, dim).bpb
            llm_best += all(llm < best(runs, base, dim).bpb for base in RIVALS)
            shared = sorted(b for (d, b), arms in pair.items() if d == dim and len(arms) == 2)
            small, large = pair[(dim, shared[0])], pair[(dim, shared[-1])]
            llm_scales_past_dclm += small[Arm.DCLM] < small[Arm.GC_LLM] and large[Arm.GC_LLM] < large[Arm.DCLM]
    return {
        "olmix_cells_cascade_lowest": lowest_count(_olmix(), Arm.GC_CASCADE, FIGURE_ARMS)[0],
        "uncheatable_cells_cascade_lowest": lowest_count(_uncheatable(), Arm.GC_CASCADE, FIGURE_ARMS)[0],
        "llm_best_below_baselines": llm_best,
        "llm_behind_dclm_at_smallest_ahead_at_largest": llm_scales_past_dclm,
    }


def c35() -> dict[str, float]:
    saturation = [
        best(runs, arm, dim).tokens for runs in _suites() for arm in (Arm.DCLM, Arm.NEMOTRON) for dim in SIZES
    ]
    beyond = sum(
        max(best(runs, arm, dim).tokens for dim in SIZES) > HUNDRED_BILLION for runs in _suites() for arm in GC_ARMS
    )
    return {
        "saturation_tokens_tens_of_billions": statistics.median(saturation) / TEN_BILLION,
        "dclm_unique_tokens_tens_of_billions": _tokens()[Arm.DCLM] / TEN_BILLION,
        "nemotron_unique_tokens_tens_of_billions": _tokens()[Arm.NEMOTRON] / TEN_BILLION,
        "gc_suites_best_beyond_100b": beyond,
    }


def c36() -> dict[str, float]:
    released = [_released_t(arm) for arm in RELEASED]
    return {"released_min_t": min(released), "released_max_t": max(released)}


@functools.cache
def _mmlu_records(rollup: Path) -> tuple:
    vendored = [(f"{SWEEPS}.olmo_bpb.mmlu_olmes", MMLU_SUBJECTS), (f"{SWEEPS}.plot_domain_v2_mmlu", MMLU_LOADER)]
    with marin_modules([paper_style_stand_in(), rollup_filesystem(rollup)], vendored) as modules:
        return tuple(modules[f"{SWEEPS}.plot_domain_v2_mmlu"].load_records())


def domain_bars(rollup: Path, dim: int) -> dict[tuple[str, str], tuple[float, str]]:
    """(corpus, target) -> (bar height, mixture generation of the run that sets it), as the bar script picks them.

    The bar script takes the best target-category choice log-prob over budgets and k5/k20 mixtures
    (``make_domain_comparison_table.best_cells``) and, for FineWeb-Edu, over its natural runs
    (``plot_domain_comparison_bars.natural_cells``); this also keeps which generation won.
    """
    targets = constant(MMLU_TABLE, "TARGET_CATEGORY")
    bars: dict[tuple[str, str], tuple[float, str]] = {}
    for record in _mmlu_records(rollup):
        if record.hidden_dim != dim:
            continue
        for target, category in targets.items():
            value = dict(record.clp_by_cat).get(category)
            key = (record.corpus, target)
            if record.target in (target, "all") and value is not None and (key not in bars or value > bars[key][0]):
                bars[key] = (value, record.gen)
    return bars


def _domain_figure(rollup: Path, dim: int) -> dict[str, float]:
    bars = domain_bars(rollup, dim)
    targets = constant(MMLU_TABLE, "TARGET_CATEGORY")
    top = [max((key for key in bars if key[1] == target), key=lambda key: bars[key][0])[0] for target in targets]
    swept = sorted({r.budget for r in _mmlu_records(rollup) if r.hidden_dim == dim and r.gen != NATURAL})
    return {
        "sweep_min": swept[0],
        "sweep_max": swept[-1],
        "domain_mix_bars": sum(gen != NATURAL for _, gen in bars.values()),
        "cascade_top": sum(corpus == f"{Arm.GC_CASCADE.value}_10k" for corpus in top),
        "gc_top": sum(corpus in {f"{arm.value}_10k" for arm in GC_ARMS} for corpus in top),
    }


def c37() -> dict[str, float]:
    fig5, fig8 = _domain_figure(ROLLUP_1B, 1536), _domain_figure(ROLLUP_157M, 512)
    return {
        "fig5_sweep_min": fig5["sweep_min"],
        "fig5_sweep_max": fig5["sweep_max"],
        "fig5_domain_mix_bars": fig5["domain_mix_bars"],
        "fig5_cascade_top_domains": fig5["cascade_top"],
        "text_gc_best_domains": fig5["gc_top"],
        "fig8_sweep_min": fig8["sweep_min"],
        "fig8_sweep_max": fig8["sweep_max"],
        "fig8_domain_mix_bars": fig8["domain_mix_bars"],
        "fig8_gc_top_domains": fig8["gc_top"],
    }


def c58() -> dict[str, float]:
    mixture = _mixture(GENERAL_MIX.format(arm=Arm.GC_LLM.value))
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


def c60() -> dict[str, float]:
    values: dict[str, float] = {}
    shares = []
    for arm, key in ((Arm.GC_LLM, "llm"), (Arm.GC_CASCADE, "cascade")):
        mix = _mixture(GENERAL_MIX.format(arm=arm.value))
        held = [
            cell for cell, share in mix["natural"].items() if math.isclose(share, mix["weights"][cell], rel_tol=1e-12)
        ]
        if len(held) != len(mix["natural"]) - mix["live_domains"]:
            raise ValueError(
                f"{arm}: {len(held)} cells sit at their natural share, not the {mix['live_domains']} unsampled"
            )
        values[f"{key}_held_cells"] = len(held)
        values["cells"] = len(mix["natural"])
        shares.append(100 * sum(mix["natural"][cell] for cell in held))
    values["held_share_below_1pct"] = float(max(shares) < 1)
    return values


def c61() -> dict[str, float]:
    general = _mixture(GENERAL_MIX.format(arm=Arm.GC_LLM.value))
    domain = [
        _mixture(DOMAIN_MIX.format(arm=arm.value, target=t)) for arm in GC_ARMS for t in constant(MMLU_TABLE, "TARGETS")
    ]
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
        if r.method in {a.method for a in FIGURE_ARMS} and r.hidden_dim in constant(FIGURE_4, "PAPER_DIMS")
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
    single, llm, cascade = _figure("SINGLE_SPEC"), _figure("GC_LLM"), _figure("GC_CASCADE")
    records = snapshot_records(
        CACHE, "paper_snapshot", _figure("SINGLE_SPEC_CUTOFF"), (llm, cascade, single), _figure("RESCUE_RUNS")
    )
    by_cell: dict[tuple[int, float], dict[str, float]] = {}
    for record in records:
        by_cell.setdefault((record.hidden_dim, float(record.budget)), {})[record.method] = record.bpb[OLMIX51]
    lower_at_smallest = 0
    for dim in SIZES:
        shared = sorted(b for (d, b), arms in by_cell.items() if d == dim and single in arms and llm in arms)
        lower_at_smallest += by_cell[(dim, shared[0])][single] < by_cell[(dim, shared[0])][llm]
    rules = constant(CURATOR_SPECS, "_HIGH_QUALITY_RULES")
    with gzip.open(POOL, "rt") as fh:
        warcs = sum(1 for line in fh if line.strip())
    return {
        "pool_warcs": warcs,
        "prose_words": int(re.search(r"roughly (\d+) or more words", rules)[1]),
        "keep_one_in": int(re.search(r"only about 1 in (\d+) pages should pass", rules)[1]),
        "lower_than_llm_sizes": lower_at_smallest,
        "single_spec_tokens_b": _tokens()[Arm.SINGLE_SPEC] / BILLION,
        "llm_tokens_b": _tokens()[Arm.GC_LLM] / BILLION,
        "cascade_tokens_b": _tokens()[Arm.GC_CASCADE] / BILLION,
    }
