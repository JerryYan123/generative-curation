# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of §3 (model selection, scaffolding, spec selection), App B (distillation) and the AI-use statement.

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``. Sources: the
frozen subset metrics of ``tab:extraction-benchmark``, the custom benchmark's file listing, the as-run curator
budgets, the devset table and the held-out two-spec decisions, the devset ROUGE-5 cache of
``tab:extraction-main``, and the App B spec pool, spec-bench curve, SFT cache ledgers and W&B run configs.
"""

import collections
import csv
import json
import math
import re
from pathlib import Path

from generative_curation.benchmarks.paper_table import ROWS, load_article_metrics, load_custom_metrics, printed_values
from generative_curation.curator import asrun
from generative_curation.metrics.extraction import load_page_scores, system_rouge

HERE = Path(__file__).parent
REPO = HERE.parents[1]
CACHE = HERE / "cache"
TAB1 = CACHE / "tab1"
ARTICLE = TAB1 / "article_extraction" / "truncation_safe_1ea77f0a"
CUSTOM = TAB1 / "ctrl_bench" / "truncation_safe_5817acaf"
BENCHMARK_FILES = TAB1 / "ctrl_bench" / "benchmark_files.txt"
DEVSET = CACHE / "devset"
APPB = CACHE / "appB"
SPEC_POOL = APPB / "training_data" / "raw_specs"
TRAINING_SPECS = APPB / "training_data" / "rephrased_specs" / "rephrased.csv"
SPEC_BENCH = (
    APPB
    / "train_spec_bench"
    / "together_ai-openai-gpt-oss-120b_predict_preproc-body_spec-input"
    / "trial0"
    / "n_curve.csv"
)
SFT_RUNS = APPB / "wandb_sft_runs.json"
SFT_CACHES = APPB / "sft_caches"
SMALL_SET = "rephraser_small_check_0213_qwen3_filtered_32k-f0b036"  # the 8B student's training cache
MID_SET = "rephraser_mid_check_0219_qwen3_filtered_32k-8731d6"  # the 0.6B / 1.7B students' training cache
DEVSET_SCORES = REPO / "sections" / "sec6_analyses" / "cache" / "tab2" / "devset_page_scores.json.gz"

THOUSAND = 1000
KEEP_LABELS = ("keep", "weak_keep")
FIRM_LABELS = ("keep", "drop")  # an author's firm keep/drop label; weak labels and "unsure" are not scored
KEPT_STAGE = "extract"  # a page the two-spec filter keeps goes on to extraction
INSTRUCTIONS_PER_SPEC = 3
OURS, BASE = "-ours", ""
QWEN_SCALES = ("qwen3-0.6b", "qwen3-1.7b", "qwen3-8b")
METRICS = ("f1", "cp", "sa")
# LLMs below 100B parameters in tab:extraction-benchmark (GPT-5.1's size is not public).
SUB_100B = (
    "qwen3-0.6b",
    "qwen3-0.6b-ours",
    "qwen3-1.7b",
    "qwen3-1.7b-ours",
    "qwen3-8b",
    "qwen3-8b-ours",
    "gpt-oss-20b",
)
SFT_8B, SFT_1P7B, SFT_0P6B = (
    "qwen3-8b-rephraser-sft-v4-193d7b",
    "qwen3-1.7b-rephraser-mid-sft-v1-bab2de",
    "qwen3-0.6b-rephraser-mid-sft-v1-d39527",
)
QWEN3_8B_DISTILL = "Qwen3-8B Distill"
PIPELINE_ID = "llm_pipeline_v1_1"  # the two-spec curator behind the GC-LLM corpora


def _tab1() -> dict[str, float]:
    article = load_article_metrics(ARTICLE / "subset_metrics.csv")
    custom = load_custom_metrics(CUSTOM / "subset_metrics.csv")
    return printed_values(article, custom)


def _billions(display_name: str) -> float:
    return float(re.search(r"([\d.]+)B", display_name)[1])


def _matches(values: dict[str, float], a: str, b: str, metric: str) -> bool:
    """Two printed means "match" when their one-SD bootstrap intervals overlap."""
    low_a, high_a = (
        values[f"{a}.{metric}"] - values[f"{a}.{metric}_std"],
        values[f"{a}.{metric}"] + values[f"{a}.{metric}_std"],
    )
    low_b, high_b = (
        values[f"{b}.{metric}"] - values[f"{b}.{metric}_std"],
        values[f"{b}.{metric}"] + values[f"{b}.{metric}_std"],
    )
    return low_a <= high_b and low_b <= high_a


def _sft_runs() -> dict[str, dict]:
    return {run["name"]: run["config"] for run in json.loads(SFT_RUNS.read_text())["runs"]}


def _cache_rows(name: str) -> int:
    return json.loads((SFT_CACHES / name / "train" / "shard_ledger.json").read_text())["total_num_rows"]


def _devset_rows() -> dict[str, dict]:
    rows = (json.loads(line) for line in (DEVSET / "devset.jsonl").read_text().splitlines() if line.strip())
    return {row["hid"]: row for row in rows}


def c14() -> dict[str, float]:
    article = json.loads((ARTICLE / "subset_summary.json").read_text())
    custom = json.loads((CUSTOM / "subset_summary.json").read_text())
    files = BENCHMARK_FILES.read_text().split()
    pages = [Path(f).stem for f in files if f.startswith("html/")]
    categories = collections.Counter(re.sub(r"\d+$", "", p) for p in pages)
    return {
        "zyte_pages": article["total_docs"],
        "custom_pages": len(pages),
        "categories": len(categories),
        "articles": categories["article"],
        "code": categories["code"],
        "math": categories["math"],
        "scientific": categories["science"],
        "tables": categories["table"],
        "long": categories["long"],
        "generic": categories["general"],
        "specs": sum(f.startswith("specs/") for f in files),
        "pairs": custom["total_pairs"],
        "zyte_fit": article["subset_size"],
        "zyte_total": article["total_docs"],
        "custom_fit": custom["subset_size"],
        "custom_total": custom["total_pairs"],
    }


def c15() -> dict[str, float]:
    values = _tab1()
    ours = "qwen3-8b-ours"
    sub_100b_best = sum(values[f"{ours}.{m}"] >= max(values[f"{row}.{m}"] for row in SUB_100B) for m in METRICS)
    names = {row.key: row.display_name for row in ROWS}
    kimi_first = (
        max((row.key for row in ROWS if f"{row.key}.sa" in values), key=lambda k: values[f"{k}.sa"]) == "kimi-k2.5-1t"
    )
    return {
        "distill_helps_scales": sum(
            all(values[f"{scale}{OURS}.{m}"] > values[f"{scale}{BASE}.{m}"] for m in METRICS) for scale in QWEN_SCALES
        ),
        "best_sub_100b_metrics": sub_100b_best,
        "beats_gpt_oss_20b_metrics": sum(values[f"{ours}.{m}"] > values[f"gpt-oss-20b.{m}"] for m in METRICS),
        "param_ratio": _billions(names["gpt-oss-20b"]) / _billions(names[ours]),
        "cp_matches_resiliparse": float(_matches(values, ours, "resiliparse", "cp")),
        "f1_matches_trafilatura": float(_matches(values, ours, "trafilatura", "f1")),
        "spec_adherence_pct": 100 * values[f"{ours}.sa"],
        "kimi_leads_spec_adherence": float(kimi_first),
        "caption_bootstrap_samples": json.loads((ARTICLE / "subset_summary.json").read_text())["n_bootstrap"],
    }


def c16() -> dict[str, float]:
    specs = asrun.module("pipeline_specs")
    pipeline = specs.get_pipeline(PIPELINE_ID)
    budget = pipeline.budget
    # A kept page takes the filter call, then at least one extraction call (the head spec on its first chunk).
    stages = sum(bool(spec) for spec in (pipeline.filter_spec, pipeline.head_spec))
    return {
        "filter_input_k": budget.filter_view_tokens / THOUSAND,
        "filter_reasoning_k": budget.filter_max_tokens / 1024,
        "chunk_k": budget.chunk_tokens / THOUSAND,
        "harness_chunk_k": budget.chunk_tokens / THOUSAND,
        "min_calls": stages,
    }


def c17() -> dict[str, float]:
    rows = _devset_rows()
    held_out = [
        json.loads(line)["hid"]
        for line in (DEVSET / "holdout_twostage_v52_decisions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    return {
        "pages": len(rows),
        "top_quality": sum(r["top_quality"] for r in rows.values()),
        "test_pages": len(held_out),
        "test_top_quality": sum(rows[h]["top_quality"] for h in held_out),
    }


def c18() -> dict[str, float]:
    rows = _devset_rows()
    decisions = [
        json.loads(line)
        for line in (DEVSET / "holdout_twostage_v52_decisions.jsonl").read_text().splitlines()
        if line.strip()
    ]
    firm = [d for d in decisions if rows[d["hid"]]["label"] in FIRM_LABELS]
    correct = sum((d["stage"] == KEPT_STAGE) == (rows[d["hid"]]["label"] in KEEP_LABELS) for d in firm)
    top = [d for d in decisions if rows[d["hid"]]["top_quality"]]
    return {
        "accuracy_pct": 100 * correct / len(firm),
        "top_quality_kept_pct": 100 * sum(d["stage"] == KEPT_STAGE for d in top) / len(top),
    }


def c19() -> dict[str, float]:
    meta = json.loads((DEVSET / "devset_meta.json").read_text())
    return {"gold_pages": meta["num_gold"], "f1": system_rouge(load_page_scores(DEVSET_SCORES), QWEN3_8B_DISTILL).f1}


def c47() -> dict[str, float]:
    return {"gold_pages": json.loads((DEVSET / "devset_meta.json").read_text())["num_gold"]}


def c48() -> dict[str, float]:
    with SPEC_BENCH.open() as fh:
        curve = {int(row["num_specs"]): float(row["all_pass_rate"]) for row in csv.DictReader(fh)}
    pool = {
        path.stem.removeprefix("specs_"): [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        for path in SPEC_POOL.glob("specs_*.jsonl")
    }
    with TRAINING_SPECS.open() as fh:
        sizes = {int(row["num_specs"]) for row in csv.DictReader(fh)}
    [size] = sizes
    return {
        "adherence_pct": 100 * curve[INSTRUCTIONS_PER_SPEC],
        "training_instructions": size,
        "pool": sum(len(specs) for specs in pool.values()),
        "categories": len(pool),
        "cleaning": len(pool["cleaning"]),
        "filtering": len(pool["filter"]),
        "syntax": len(pool["syntax"]),
        "transform": len(pool["transform"]),
    }


def c50() -> dict[str, float]:
    run = _sft_runs()[SFT_8B]
    return {
        "steps": run["trainer.num_train_steps"],
        "learning_rate": run["optimizer.learning_rate"],
        "warmup_pct": 100 * run["optimizer.warmup"],
        "weight_decay": run["optimizer.weight_decay"],
        "batch": run["trainer.train_batch_size"],
        "seq_len": run["train_seq_len"],
    }


def c51() -> dict[str, float]:
    runs = _sft_runs()
    [steps] = {runs[name]["trainer.num_train_steps"] for name in (SFT_1P7B, SFT_0P6B)}
    [learning_rate] = {runs[name]["optimizer.learning_rate"] for name in (SFT_1P7B, SFT_0P6B)}
    [batch] = {runs[name]["trainer.train_batch_size"] for name in (SFT_1P7B, SFT_0P6B)}
    return {
        "set_ratio": _cache_rows(MID_SET) / _cache_rows(SMALL_SET),
        "one_epoch_steps": math.ceil(_cache_rows(MID_SET) / batch),
        "steps": steps,
        "learning_rate": learning_rate,
    }
