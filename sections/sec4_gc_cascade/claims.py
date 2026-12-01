# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of §4, App E and App F (with the abstract, introduction and §6 numbers they support).

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``. Sources: the
planner series behind ``fig:cascade`` (each classifier's F1 and throughput, and the deployed cascade), the
inference benchmarks (parameter counts and forward times), the classifier training runs' W&B configs, the
FastText training metrics, the training-set statistics, and as-run constants (FLOP calculator, FastText recipe).
"""

import functools
import gzip
import importlib.util
import json
import re
from pathlib import Path

from generative_curation.cascade.sweep import ARCH_SWEEP, load_singles
from generative_curation.claims import asrun
from generative_curation.harness import load_entry
from generative_curation.pretraining.asrun import class_constants, constant
from generative_curation.registry import EntryRef

HERE = Path(__file__).parent
CACHE = HERE / "cache"
SERIES = CACHE / "planner" / "planner_series.json"
BENCHMARKS = CACHE / "arch_inference"
CLASSIFIER_RUNS = CACHE / "wandb" / "classifier_runs.json"
FASTTEXT_METRICS = CACHE / "fasttext_metrics"
DEPLOYED_FASTTEXT = "resiliparse_scale_w640_sub0p22_strat_prep_mc500_TEXT"
SURVIVORS = CACHE / "survivor_stats"
FLOPS_C47 = CACHE / "flops" / "cascade_flops_c47.json"
POOL = CACHE / "claims" / "dclm_400m_1x_warcs.txt.gz"
EVAL_WARCS = CACHE / "claims" / "dclm_1p7b_completed_sample200_warcs.txt"
POOLED_CONFIG = CACHE / "claims" / "pooled_transformer_config.json"

MILLION, BILLION = 1e6, 1e9
REPO = HERE.parents[1]
SEC6_CLAIMS = "sections/sec6_analyses/claims.py"
# App F's recorded build costs, carried as data (the runs' logs are not in the frozen inputs): fine-tuning FLOPs,
# the per-page labeling cost range of the two-spec system, the pool's page count, and the classifier-training
# FLOP ceiling. The claims derive the totals the appendix states from them.
FINETUNE_FLOPS = 2.9e20
LABEL_FLOPS_PER_PAGE = (8e13, 1e14)
POOL_PAGES = 474e6
CLASSIFIER_TRAINING_FLOPS_CEILING = 1e20
SNAPSHOT_RE = re.compile(r"crawl-data/CC-MAIN-(\d{4})-(\d{2})/")
CONTEXT_RE = re.compile(r"_c(\d+)$")
FULL_CONTEXT = 8192  # a planner id without a _c<tokens> suffix scores the full 8,192-token context
ONE_MILLION_PAGES = 1_000_000  # the 1M training set of tab:arch-sweep
# Model families of the paper's sweep, by planner id prefix (HTML input, then text input).
TEXT_VS_HTML = (
    ("text_base_1M", "bert_lpv11_base_1M"),
    ("text_base_10M", "bert_lpv11_base_10M"),
    ("text_ettin68_1M", "sweep_ettin68_1M"),
    ("text_ettin68_10M", "bert_lpv11_ettin68_10M"),
    ("text_pooled_1M", "pooled_lpv11_1M_r5"),
    ("text_pooled_10M", "pooled_lpv11_10M"),
    ("text_pooled_90M", "pooled_lpv11_90M"),
)
FASTTEXT_TEXT_VS_HTML = ("fasttext_lpv11_text_w640", "fasttext_lpv11_w640")
DATA_SIZES = {"ModernBERT-base": "text_base_", "Ettin-68M": "text_ettin68_", "pooled": "text_pooled_"}
# Architectures trained from scratch (tab:arch-sweep's init column); every other classifier starts pretrained.
SCRATCH_ARCHS = ("arch-tiny2", "arch-tiny4", "arch-pooled", "arch-pooled_big")
FINISHED = "finished"


@functools.cache
def _singles() -> dict:
    return load_singles(SERIES)


def _anchors() -> dict:
    return json.loads(SERIES.read_text())["anchors"]


def _f1(planner_id: str) -> float:
    return _singles()[planner_id]["best"]["f1"]


@functools.cache
def _benchmark(arch: str, file: str) -> dict:
    [entry] = [a for a in json.loads((BENCHMARKS / file).read_text())["archs"] if a["arch"] == arch]
    return entry


def _params(arch: str, file: str = "v6e-4-sweep-precise.json") -> int:
    return _benchmark(arch, file)["params"]


def _forward_ms(arch: str, context: int) -> float:
    """ms per forward of a 32-document batch on a v6e-4, from the benchmark that times the pooled models."""
    [cell] = [c for c in _benchmark(arch, "v6e-4-pooled-big.json")["cells"] if c["ctx"] == context]
    return cell["ms_per_forward"]


@functools.cache
def _runs() -> tuple[dict, ...]:
    return tuple(r for r in json.loads(CLASSIFIER_RUNS.read_text())["runs"] if r["state"] == FINISHED)


def _config_values(key: str, runs) -> set:
    return {r["config"][key] for r in runs}


def _pool() -> list[str]:
    with gzip.open(POOL, "rt") as fh:
        return [line.strip() for line in fh if line.strip()]


def _flop_calculator():
    spec = importlib.util.spec_from_file_location("flop_calculator", asrun.source("flop_calculator.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _total_warcs() -> int:
    return constant(asrun.source("data_curation_math.py"), "TOTAL_WARCS_CC")


def c03() -> dict[str, float]:
    return {
        "pooled_params_m": _params("pooled_transformer", "v6e-4-pooled-big.json") / MILLION,
        "ettin_params_m": _params("ettin68", "v6e-4-ettin68-precise.json") / MILLION,
    }


def c04() -> dict[str, float]:
    anchors = _anchors()
    keep_rate = anchors["lpv11"]["keptFrac"]  # GC-LLM's keep rate on the planner sample
    precision, recall = anchors["v2"]["precision"], anchors["v2"]["recall"]
    false_negatives = keep_rate * (1 - recall)
    false_positives = keep_rate * recall * (1 - precision) / precision
    return {"agreement_pct": 100 * (1 - false_negatives - false_positives)}


def c07() -> dict[str, float]:
    calculator = _flop_calculator()
    per_warc = calculator.BASELINE_INPUT_TOKENS_ALL / calculator.BASELINE_WARCS
    lower_bound = per_warc * _total_warcs()
    return {"html_tokens_exceed_1e15": float(lower_bound > 1e15)}


def c08() -> dict[str, float]:
    total = _flop_calculator().project_flops(1.0, "qwen3-8b", _total_warcs())["total"]
    return {"intro_flops": total, "section4_flops": total}


def c10() -> dict[str, float]:
    c47 = json.loads(FLOPS_C47.read_text())
    cost = c47["cost_per_doc_padded"]
    passed = c47["p_fasttext_pass"]
    per_doc = cost["fasttext"] + passed * cost["pooled"] + passed * c47["p_band"] * cost["ettin68"]
    total = per_doc * c47["extracted_docs_per_warc"] * c47["warcs_cc"]
    return {"intro_flops": total, "section4_flops": total}


def c20() -> dict[str, float]:
    pool = _pool()
    evaluation = [line.strip() for line in EVAL_WARCS.read_text().splitlines() if line.strip()]
    pool_snapshots = {SNAPSHOT_RE.search(w).groups() for w in pool}
    eval_snapshots = {SNAPSHOT_RE.search(w).groups() for w in evaluation if w in set(pool)}
    years = sorted(int(year) for year, _ in pool_snapshots)
    c47 = json.loads(FLOPS_C47.read_text())
    return {
        "intro_pool_warcs": len(pool),
        "pool_warcs": len(pool),
        "pages_m": len(pool) * c47["extracted_docs_per_warc"] / MILLION,
        "eval_warcs": len(evaluation),
        "eval_snapshots": len(eval_snapshots),
        "first_year": years[0],
        "last_year": years[-1],
    }


def c23() -> dict[str, float]:
    [transformers, _fasttext] = ARCH_SWEEP
    return {
        "pretrained_encoders": sum(row.init == "pretrained" for row in transformers),
        "scratch_transformers": sum(row.init == "scratch" for row in transformers),
        "models_on_1m": len(transformers),
    }


def c24() -> dict[str, float]:
    contexts = sorted(
        int(m[1]) if (m := CONTEXT_RE.search(pid)) else FULL_CONTEXT
        for pid in _singles()
        if pid.startswith("text_ettin68_10M")
    )
    sizes = {
        family: sorted(int(m[1]) for pid in _singles() if (m := re.fullmatch(rf"{prefix}(\d+)M", pid)))
        for family, prefix in DATA_SIZES.items()
    }
    metrics = [json.loads(p.read_text()) for p in sorted(FASTTEXT_METRICS.glob("body_strip_*.metrics.json"))]
    lines = [sum(m["split_counts"]["train"].values()) / MILLION for m in metrics]
    warcs = sorted(m["config"]["train_warcs"] for m in metrics)
    return {
        **{f"context_{i}_k": c / 1024 for i, c in enumerate(contexts, start=1)},
        "base_size_1_m": sizes["ModernBERT-base"][0],
        "base_size_2_m": sizes["ModernBERT-base"][1],
        "ettin_size_1_m": sizes["Ettin-68M"][0],
        "ettin_size_2_m": sizes["Ettin-68M"][1],
        **{f"pooled_size_{i}_m": s for i, s in enumerate(sizes["pooled"], start=1)},
        "fasttext_docs_min_m": min(lines),
        "fasttext_docs_max_m": max(lines),
        **{f"fasttext_warcs_{i}": w for i, w in enumerate(warcs, start=1)},
    }


def c25() -> dict[str, float]:
    anchors = _anchors()
    stages = {stage["id"] for stage in anchors["v2"]["stages"]}
    fasttext = next(s for s in stages if s.startswith("fasttext_"))
    pooled = next(s for s in stages if "pooled" in s)
    ettin = next(s for s in stages if "ettin68" in s)
    return {
        "fasttext_warcs": int(re.search(r"_w(\d+)$", fasttext)[1]),
        "pooled_pages_m": int(re.search(r"_(\d+)M", pooled)[1]),
        "pooled_context_k": (int(m[1]) if (m := CONTEXT_RE.search(pooled)) else FULL_CONTEXT) / 1024,
        "ettin_params_m": _params("ettin68", "v6e-4-ettin68-precise.json") / MILLION,
        "ettin_context_k": int(CONTEXT_RE.search(ettin)[1]) / 1024,
        "text_f1": anchors["v2"]["f1"],
        "text_speedup": anchors["lpv11"]["wallDays"] / anchors["v2"]["wallDays"],
        "caption_f1": anchors["v2"]["f1"],
        "caption_speedup": anchors["lpv11"]["wallDays"] / anchors["v2"]["wallDays"],
    }


def c45() -> dict[str, float]:
    total = _params("pooled_transformer", "v6e-4-pooled-big.json") + _params("ettin68", "v6e-4-ettin68-precise.json")
    return {"cascade_params_m": total / MILLION}


def c52() -> dict[str, float]:
    [transformers, _fasttext] = ARCH_SWEEP
    runs = {r["name"]: r["config"] for r in _runs()}
    funnel = class_constants(asrun.source("funnelbert.py"), "FunnelBertConfig")
    reference = _benchmark("mb-base", "v6e-4-sweep-precise.json")
    pruned = _params("pruned8")
    sample = _anchors()["v2"]["stages"][0]["docsIn"]
    return {
        "reference_params_m": reference["params"] / MILLION,
        "reference_f1": _f1("bert_lpv11_base_1M"),
        "reference_docs_per_s": _singles()["bert_lpv11_base_1M"]["throughput"],
        "ettin_17_m": _params("ettin17") / MILLION,
        "ettin_32_m": _params("ettin32") / MILLION,
        "ettin_68_m": _params("ettin68", "v6e-4-ettin68-precise.json") / MILLION,
        "pruned_layers": runs["mb-clf-lpv11-pruned8-1M"]["model.num_layers"],
        "base_layers": runs["mb-clf-lpv11-base-1M-c8192"]["model.num_layers"],
        "funnel_full_layers": funnel["num_full_layers"],
        "funnel_pool_factor": funnel["pool_factor"],
        "funnel_pooled_layers": funnel["num_pooled_layers"],
        "pooled_window": json.loads(POOLED_CONFIG.read_text())["pool_window"],
        "tiny_layers_small": runs["mb-clf-lpv11-tiny2-1M"]["model.num_layers"],
        "tiny_layers_large": runs["mb-clf-lpv11-tiny4-1M"]["model.num_layers"],
        "candidates": len(transformers) - 1,  # every transformer row but the reference
        "caption_pages": ONE_MILLION_PAGES,
        "caption_context": FULL_CONTEXT,
        "caption_eval_sample_k": sample / 1000,
        "caption_vocab": json.loads(POOLED_CONFIG.read_text())["vocab_size"],
        "pruned_keeps_over_half": float(pruned / reference["params"] > 0.5),
        "pruned_layer_fraction_thirds": 3
        * runs["mb-clf-lpv11-pruned8-1M"]["model.num_layers"]
        / runs["mb-clf-lpv11-base-1M-c8192"]["model.num_layers"],
    }


def c53() -> dict[str, float]:
    config = json.loads(POOLED_CONFIG.read_text())
    windows = config["max_seq_len"] // config["pool_window"]
    total = _params("pooled_transformer", "v6e-4-pooled-big.json")
    return {
        "embed_dim": config["embed_dim"],
        "window": config["pool_window"],
        "page_tokens": config["max_seq_len"],
        "vectors": windows,
        "layers": config["num_layers"],
        "hidden": config["hidden_dim"],
        "heads": config["num_heads"],
        "mlp_ratio": config["mlp_ratio"],
        "attention_windows": windows,
        "attention_tokens": config["max_seq_len"],
        "params_m": total / MILLION,
        "embedding_params_m": config["vocab_size"] * config["embed_dim"] / MILLION,
    }


def c54() -> dict[str, float]:
    metrics = json.loads((FASTTEXT_METRICS / f"{DEPLOYED_FASTTEXT}.metrics.json").read_text())
    tuned, counts = metrics["tuned_hyperparameters"], metrics["split_counts"]["train"]
    return {
        "epochs": tuned["epoch"],
        "learning_rate": tuned["lr"],
        "dim": tuned["dim"],
        "word_ngrams": tuned["wordNgrams"],
        "min_count": tuned["minCount"],
        "keep_per_drop": counts["useful"] / counts["no_useful"],
    }


def c55() -> dict[str, float]:
    runs = _runs()
    scratch = [r for r in runs if set(r["tags"]) & set(SCRATCH_ARCHS)]
    pretrained = [r for r in runs if not set(r["tags"]) & set(SCRATCH_ARCHS)]
    [batch] = _config_values("trainer.train_batch_size", runs)
    [warmup] = _config_values("optimizer.warmup", runs)
    [clip] = _config_values("optimizer.max_grad_norm", runs)
    [context] = _config_values("model.max_seq_len", runs)
    [lr_pretrained] = _config_values("optimizer.learning_rate", pretrained)
    [lr_scratch] = _config_values("optimizer.learning_rate", scratch)
    pages = {"1M": ONE_MILLION_PAGES, "10M": _survivor_docs("10M_text"), "90M": _survivor_docs("90M_text")}
    epochs = {
        size: {
            r["config"]["trainer.num_train_steps"] * batch / n
            for r in runs
            if r["name"].endswith((f"-{size}", f"-{size}-c8192"))
        }
        for size, n in pages.items()
    }
    ettin = next(s["id"] for s in _anchors()["v2"]["stages"] if "ettin68" in s["id"])
    return {
        "batch": batch,
        "epochs_1m": max(epochs["1M"]),
        "epochs_10m": max(epochs["10M"]),
        "epochs_90m": max(epochs["90M"]),
        "warmup_steps": warmup,
        "grad_clip": clip,
        "max_tokens": context,
        "lr_pretrained": lr_pretrained,
        "lr_scratch": lr_scratch,
        "ettin_deployed_tokens": int(CONTEXT_RE.search(ettin)[1]),
        "pooled_ms_1k": _forward_ms("pooled_transformer", 1024),
        "pooled_ms_8k": _forward_ms("pooled_transformer", 8192),
        "modernbert_ms_1k": _forward_ms("mb-base", 1024),
        "modernbert_ms_8k": _forward_ms("mb-base", 8192),
        "pooled_reads_tokens": json.loads(POOLED_CONFIG.read_text())["max_seq_len"],
    }


def _survivor_docs(directory: str) -> int:
    stats = [json.loads(p.read_text()) for p in (SURVIVORS / directory).glob("train_shard_*.json")]
    return sum(s["docs"] for s in stats)


def c56() -> dict[str, float]:
    gaps = [_f1(text) - _f1(html) for text, html in TEXT_VS_HTML]
    fasttext_gap = _f1(FASTTEXT_TEXT_VS_HTML[0]) - _f1(FASTTEXT_TEXT_VS_HTML[1])
    ettin = {
        CONTEXT_RE.search(p)[1] if CONTEXT_RE.search(p) else "8192": p
        for p in _singles()
        if p.startswith("text_ettin68_10M")
    }
    singles = _singles()
    return {
        "text_beats_html_pairs": sum(g > 0 for g in (*gaps, fasttext_gap)),
        "transformer_gap_min": min(gaps),
        "transformer_gap_max": max(gaps),
        "fasttext_gap": fasttext_gap,
        "ettin_f1_1k": _f1(ettin["1024"]),
        "ettin_f1_8k": _f1(ettin["8192"]),
        "ettin_throughput_ratio": singles[ettin["1024"]]["throughput"] / singles[ettin["8192"]]["throughput"],
        "pooled_text_gain_1m_to_90m": _f1("text_pooled_90M") - _f1("text_pooled_1M"),
        "bigger_pooled_params_ratio": _params("pooled_big", "v6e-4-pooled-big.json")
        / _params("pooled_transformer", "v6e-4-pooled-big.json"),
        "bigger_pooled_params_m": _params("pooled_big", "v6e-4-pooled-big.json") / MILLION,
        "bigger_pooled_hidden": {r["name"]: r["config"] for r in _runs()}["mb-clf-lpv11-pooledbig-10M"][
            "model.hidden_dim"
        ],
        "bigger_pooled_layers": {r["name"]: r["config"] for r in _runs()}["mb-clf-lpv11-pooledbig-10M"][
            "model.num_layers"
        ],
        "bigger_pooled_gain": _f1("pooled_lpv11_big_10M") - _f1("pooled_lpv11_10M"),
        "three_epochs_no_gain": float(_f1("pooled_lpv11_10M_e3") <= _f1("pooled_lpv11_10M")),
    }


def c57() -> dict[str, float]:
    ratios = {}
    for directory in ("10M_text", "90M_text"):
        stats = [json.loads(p.read_text()) for p in (SURVIVORS / directory).glob("train_shard_*.json")]
        html = sum(s["docs"] * s["mean_html_chars"] for s in stats)
        text = sum(s["docs"] * s["mean_text_chars"] for s in stats)
        ratios[directory] = html / text
    return {
        "pages_10m": _survivor_docs("10M_text"),
        "pages_90m": _survivor_docs("90M_text"),
        "html_over_text_10m": ratios["10M_text"],
        "html_over_text_90m": ratios["90M_text"],
    }


def _cascade_flops() -> tuple[float, dict]:
    """Per extracted document FLOPs of the deployed cascade (padded lengths), and the stage costs it adds up."""
    c47 = json.loads(FLOPS_C47.read_text())
    cost = c47["cost_per_doc_padded"]
    passed, band = c47["p_fasttext_pass"], c47["p_band"]
    stages = {"fasttext": cost["fasttext"], "pooled": passed * cost["pooled"], "ettin": passed * band * cost["ettin68"]}
    return sum(stages.values()), {**c47, "stages": stages}


def c75() -> dict[str, float]:
    """App F, running GC-LLM: the FLOP model's constants and the single-spec projection."""
    calculator = _flop_calculator()
    qwen = calculator.QWEN3_FAMILY["qwen3-8b"]
    attention = qwen.n_layers * (4 * qwen.num_heads * qwen.head_dim + 3 * qwen.num_heads)
    if attention != qwen.c_attn:
        raise ValueError(f"A = L(4 n_h d_h + 3 n_h) = {attention}, the calculator's c_attn is {qwen.c_attn}")
    total = calculator.project_flops(1.0, "qwen3-8b", _total_warcs())["total"]
    return {
        "non_embedding_params": qwen.c_non_attn / 2,  # weight matrices, lm_head included; 2 FLOPs per multiply-add
        "layers": qwen.n_layers,
        "heads": qwen.num_heads,
        "head_dim": qwen.head_dim,
        "sample_warcs": calculator.BASELINE_WARCS,
        "sample_flops": calculator.BASELINE_TOTAL_FLOPS,
        "cc_warcs": _total_warcs(),
        "cc_flops": total,
    }


def c76() -> dict[str, float]:
    """App F, running GC-Cascade: E[F] from the published stage costs and pass rates."""
    per_doc, c47 = _cascade_flops()
    return {
        "total_flops": per_doc * c47["extracted_docs_per_warc"] * c47["warcs_cc"],
        "p_fasttext": c47["p_fasttext_pass"],
        "p_band": c47["p_band"],
        "ettin_share_pct": 100 * c47["stages"]["ettin"] / per_doc,
        "docs_per_warc": c47["extracted_docs_per_warc"],
        "cc_warcs": c47["warcs_cc"],
        "total_flops_again": per_doc * c47["extracted_docs_per_warc"] * c47["warcs_cc"],
    }


def c77() -> dict[str, float]:
    """App F and §6 Limitations: the cost of building GC-Cascade, of rebuilding it for a new spec, and in total."""
    per_doc, c47 = _cascade_flops()
    run = per_doc * c47["extracted_docs_per_warc"] * c47["warcs_cc"]
    label_mid = sum(LABEL_FLOPS_PER_PAGE) / 2
    labeling = POOL_PAGES * label_mid
    respec_pages = c57()["pages_90m"]  # the largest classifier's training set
    respec = respec_pages * label_mid + CLASSIFIER_TRAINING_FLOPS_CEILING
    total = FINETUNE_FLOPS + labeling + CLASSIFIER_TRAINING_FLOPS_CEILING + run
    single_spec = _flop_calculator().project_flops(1.0, "qwen3-8b", _total_warcs())["total"]
    cycles = load_entry(REPO, EntryRef(SEC6_CLAIMS, "c22"))()["cycles"]
    return {
        "labeling_flops": labeling,
        "build_flops": labeling,
        "extractor_cycles": cycles,
        "respec_pages_tens_of_millions": respec_pages / 1e7,
        "respec_flops": respec,
        "limitations_respec_pages_tens_of_millions": respec_pages / 1e7,
        "limitations_respec_flops": respec,
        "total_flops": total,
        "single_spec_over_total_exceeds_3000": float(single_spec / total > 3000),
    }
