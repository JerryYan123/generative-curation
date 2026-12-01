# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of §6 (extraction, coverage, diversity, limitations), the §4 extractor numbers it scores, and the
ReScraper comparison of §2 and §6.

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``, from the caches
of ``tab:extraction-main`` (per-page ROUGE-5 counts), ``tab:srs-grid`` (per-document cross counts and the
bootstrap grid), ``tab:hallucination-1k`` (per-page findings) and ``fig:token-counts`` (the topic tally), the
extractor scores of the lpv11 12k split, the URL-coverage counts and the ReScraper run outputs.
"""

import ast
import functools
import json
import re
import statistics
from pathlib import Path

from generative_curation.metrics.extraction import PageScores, load_page_scores, system_recall, system_rouge
from generative_curation.metrics.hallucination import Finding, load_findings, share_percent
from generative_curation.metrics.rouge import mean_score, rouge_score
from generative_curation.metrics.srs import documents, load_cells, srs

HERE = Path(__file__).parent
CACHE = HERE / "cache"
DEVSET = CACHE / "tab2" / "devset_page_scores.json.gz"
WEBMAINBENCH = CACHE / "tab2" / "webmainbench_page_scores.json.gz"
ASSEMBLED = CACHE / "tab2" / "sep19_assembled" / "extraction_main_table.md"
RESCRAPER_DEVSET_TABLE = CACHE / "tab2" / "rescraper" / "devset_table_all_rows_goldmd.md"
RESCRAPER_WMB_LOG = CACHE / "tab2" / "rescraper" / "webmainbench_run_summary.txt"
SRS_CELLS = CACHE / "tab3" / "srs_cross_counts.json"
SRS_GRID = CACHE / "tab3" / "srs_grid.json"
RESCRAPER_SRS = CACHE / "tab3" / "rescraper_srs_gpu.json"
FINDINGS = CACHE / "tab4" / "page_findings.json"
FINDINGS_TABLE = CACHE / "tab4" / "table4_hallucination_with_rescraper.md"
TOPICS = CACHE / "fig6_rerun" / "topic_share_tally_rerun.json"  # fig:token-counts (Dec-1)
# URL overlap of the rerun corpora (.cache/gc_rerun/url_overlap.py, Iris job of 2026-11-30): share of the reproduced
# DCLM's and FineWeb-Edu's documents whose exact URL is among GC-Cascade's kept documents.
URL_OVERLAP = CACHE / "claims_dec1" / "url_overlap" / "result.json"
SPLITS = CACHE / "claim21" / "lpv11_12k_manifest.json"
EXTRACTOR_SCORES = CACHE / "claim22" / "rouge5_regenerated.json"
EXTRACTOR_BUILDS = CACHE / "claim22" / "rouge5.json"

RESCRAPER = "ReScraper (Qwen3-0.6B)"
QWEN, GPT_OSS, GLM, FORK = "Qwen3-8B Distill", "GPT-OSS-120B", "GLM-5.3", "Resiliparse (Our fork)"
TRAFILATURA, RESILIPARSE, MINERU = "Trafilatura", "Resiliparse", "MinerU-HTML"
GC_EXTRACTORS = (QWEN, GPT_OSS, GLM, FORK)
BASELINE_EXTRACTORS = (TRAFILATURA, RESILIPARSE, MINERU)
DEVSET_SYSTEMS = (*BASELINE_EXTRACTORS, RESCRAPER, *GC_EXTRACTORS)
RECALLS = {"attr": "WHO", "code": "CODE", "math": "MATH", "table": "TABLE"}
# WebMainBench F1 of the systems whose per-page runs were lost, from the frozen Sep-19 assembled table.
ASSEMBLED_ROWS = {
    "trafilatura": TRAFILATURA,
    "resiliparse": RESILIPARSE,
    "GC Cascade (ours)": FORK,
    "MinerU-HTML": MINERU,
}
SRS_GENERATORS = ("qwen3-8b-sft", "gpt-oss-120b", "glm-5.3")
WRAP_PROMPTS = ("WRAP Q/A", "WRAP easy", "WRAP medium", "WRAP hard")
SPEC = "our spec"
SRS_TRAFILATURA, SRS_RESILIPARSE, SRS_FORK = "trafilatura", "upstream resiliparse", "resiliparse fork 0177 (ours)"
SRS_RESCRAPER = "ReScraper (H200) | own output"
# "Rephrasing often raises cross-doc repetition": a WRAP rewrite at under 1.5x its spec extraction (GPT-OSS-120B
# Hard, 1.07x) is the one that barely raises it.
OFTEN_RATIO = 1.5
HALLUCINATION_ARMS = {
    "cascade": "GC Cascade",
    "qwen": QWEN,
    "gpt_oss": GPT_OSS,
    "glm": GLM,
    "rescraper": "ReScraper (0.6B)",
}
LLM_EXTRACTION_ARMS = ("qwen", "gpt_oss", "glm")
TEST_SPLIT = "test"
BASELINE_BUILD, FINAL_BUILD = "cython_baseline", "rust_final"
MAJOR_LIMIT_PCT = 2


@functools.cache
def _devset() -> PageScores:
    return load_page_scores(DEVSET)


@functools.cache
def _webmainbench() -> PageScores:
    return load_page_scores(WEBMAINBENCH)


def _assembled_wmb_f1() -> dict[str, float]:
    """WebMainBench F1 of the four systems whose per-page outputs are lost, from the frozen Sep-19 table."""
    values = {}
    for line in ASSEMBLED.read_text().splitlines():
        cells = [c.strip() for c in line.strip("|").split("|")]
        if cells[0] in ASSEMBLED_ROWS:
            values[ASSEMBLED_ROWS[cells[0]]] = float(re.sub(r"[*<>/u]", "", cells[1]))
    return values


def _wmb_f1() -> dict[str, float]:
    scores = _webmainbench()
    return (
        _assembled_wmb_f1()
        | {s: system_rouge(scores, s).f1 for s in scores.systems if s != RESCRAPER}
        | {RESCRAPER: system_rouge(scores, RESCRAPER).f1}
    )


def _with_output(scores: PageScores, system: str) -> list[int]:
    """Indices of the pages where ``system`` produced text."""
    return [i for i in range(len(scores.page_ids)) if i not in scores.systems[system].prediction_blank]


def _subset_rouge(scores: PageScores, system: str, pages: list[int]):
    counts = scores.counts(system)
    return mean_score([rouge_score(counts[i]) for i in pages])


def _srs_cells() -> dict[str, tuple]:
    return load_cells(SRS_CELLS).cells


def _srs(name: str, column: str = SPEC) -> float:
    return srs(_srs_cells()[f"{name} | {column}"])


def _findings():
    return load_findings(FINDINGS).arms


def _rewrites() -> tuple[int, int]:
    """(ReScraper's rewritten pages, rewritten pages with a major finding), from the merged table's notes."""
    text = FINDINGS_TABLE.read_text()
    major, rewritten = re.search(r"(\d+) of the (\d+) `<rewrite>` pages carry a major finding", text).groups()
    return int(rewritten), int(major)


def c13() -> dict[str, float]:
    arms = _findings()
    cascade = share_percent(arms[HALLUCINATION_ARMS["cascade"]], Finding.MAJOR)
    more = sum(share_percent(arms[HALLUCINATION_ARMS[a]], Finding.MAJOR) > cascade for a in LLM_EXTRACTION_ARMS)
    return {"intro_llm_extractors_with_more_major": more, "limitations_llm_extractors_with_more_major": more}


def c21() -> dict[str, float]:
    counts = json.loads(SPLITS.read_text())["counts"]
    return {
        "documents_k": (counts["train"] + counts["dev"] + counts["test"]) / 1000,
        "train_k": counts["train"] / 1000,
        "dev_k": counts["dev"] / 1000,
        "test_k": counts["test"] / 1000,
    }


def c22() -> dict[str, float]:
    scores = json.loads(EXTRACTOR_SCORES.read_text())
    builds = {int(m[1]) for key in json.loads(EXTRACTOR_BUILDS.read_text()) if (m := re.match(r"(\d{4})-", key))}
    return {
        "dev_pages": scores[f"{BASELINE_BUILD} | dev"]["n"],
        "cycles": max(builds),
        "baseline_f1": scores[f"{BASELINE_BUILD} | {TEST_SPLIT}"]["f1"],
        "final_f1": scores[f"{FINAL_BUILD} | {TEST_SPLIT}"]["f1"],
    }


def c38() -> dict[str, float]:
    return {"devset_pages": len(_devset().page_ids), "webmainbench_pages": len(_webmainbench().page_ids)}


def c39() -> dict[str, float]:
    devset = _devset()
    attr = {s: system_recall(devset, s, RECALLS["attr"]) for s in DEVSET_SYSTEMS}
    math = {s: system_recall(devset, s, RECALLS["math"]) for s in DEVSET_SYSTEMS}
    return {
        "trafilatura_attr_pct": 100 * attr[TRAFILATURA],
        "trafilatura_math_pct": 100 * math[TRAFILATURA],
        "mineru_attr_pct": 100 * attr[MINERU],
        "gc_attr_over_90": sum(attr[s] > 0.90 for s in GC_EXTRACTORS),
        "gc_math_over_82": sum(math[s] > 0.82 for s in GC_EXTRACTORS),
    }


def c40() -> dict[str, float]:
    devset = _devset()
    dev_f1 = {s: system_rouge(devset, s).f1 for s in DEVSET_SYSTEMS}
    dev_ranked = sorted(dev_f1, key=dev_f1.get, reverse=True)
    wmb = _wmb_f1()
    wmb_ranked = sorted(wmb, key=wmb.get, reverse=True)
    columns = {
        "f1": {s: system_rouge(devset, s).f1 for s in DEVSET_SYSTEMS},
        "p": {s: system_rouge(devset, s).precision for s in DEVSET_SYSTEMS},
        "r": {s: system_rouge(devset, s).recall for s in DEVSET_SYSTEMS},
        **{name: {s: system_recall(devset, s, category) for s in DEVSET_SYSTEMS} for name, category in RECALLS.items()},
    }
    # A column counts as led by the GC rows when one of them holds its best printed (3-place) value.
    led = sum(
        max(round(column[s], 3) for s in GC_EXTRACTORS) >= max(round(v, 3) for v in column.values())
        for column in columns.values()
    )
    best_gc = max(wmb[s] for s in GC_EXTRACTORS)
    return {
        "devset_leaders": len({dev_ranked[0], dev_ranked[1]} & {FORK, GLM}),
        "glm_devset_rank": dev_ranked.index(GLM) + 1,
        "glm_webmainbench_rank": wmb_ranked.index(GLM) + 1,
        "mineru_webmainbench_rank": wmb_ranked.index(MINERU) + 1,
        "gc_beat_rule_based_on_wmb": sum(wmb[s] > max(wmb[TRAFILATURA], wmb[RESILIPARSE]) for s in GC_EXTRACTORS),
        "caption_devset_columns_led": led,
        "caption_wmb_baselines_beaten": sum(best_gc > wmb[b] for b in BASELINE_EXTRACTORS),
    }


def c41() -> dict[str, float]:
    overlap = json.loads(URL_OVERLAP.read_text())
    tally = json.loads(TOPICS.read_text())
    return {
        "topics": len(tally["topics"]),
        "dclm_pct": 100 * overlap["gc_cascade_contains_dclm"]["exact_doc_share"],
        "fineweb_edu_pct": 100 * overlap["gc_cascade_contains_fineweb_edu"]["exact_doc_share"],
        "gc_llm_dclm_pct": 100 * overlap["gc_llm_contains_dclm"]["exact_doc_share"],
        "gc_llm_fineweb_edu_pct": 100 * overlap["gc_llm_contains_fineweb_edu"]["exact_doc_share"],
    }


def c42() -> dict[str, float]:
    cells = _srs_cells()
    return {
        "pages": len(load_cells(SRS_CELLS).page_ids),
        "wrap_prompts": len({c.split(" | ")[1] for c in cells if c.split(" | ")[1].startswith("WRAP")}),
    }


def c43() -> dict[str, float]:
    grid = json.loads(SRS_GRID.read_text())["cells"]
    rule_based = {name: _srs(name) for name in (SRS_TRAFILATURA, SRS_RESILIPARSE, SRS_FORK)}
    ratios = [_srs(g, prompt) / _srs(g) for g in SRS_GENERATORS for prompt in WRAP_PROMPTS]
    often = [r for r in ratios if r >= OFTEN_RATIO]
    ceiling = rule_based[SRS_RESILIPARSE] + grid[f"{SRS_RESILIPARSE} | {SPEC}"]["sd"]
    ours = [_srs(g) for g in SRS_GENERATORS] + [rule_based[SRS_FORK]]
    return {
        "caption_rule_based": statistics.fmean([rule_based[SRS_TRAFILATURA], rule_based[SRS_RESILIPARSE]]),
        "caption_ratio_min": min(often),
        "caption_ratio_max": max(often),
        "trafilatura": rule_based[SRS_TRAFILATURA],
        "trafilatura_sd": grid[f"{SRS_TRAFILATURA} | {SPEC}"]["sd"],
        "resiliparse": rule_based[SRS_RESILIPARSE],
        "resiliparse_sd": grid[f"{SRS_RESILIPARSE} | {SPEC}"]["sd"],
        "fork": rule_based[SRS_FORK],
        "fork_sd": grid[f"{SRS_FORK} | {SPEC}"]["sd"],
        "ours_within_one_sd_or_below": sum(s <= ceiling for s in ours),
        "rephrase_max_ratio": max(ratios),
    }


def c44() -> dict[str, float]:
    arms = _findings()
    major = {a: share_percent(arms[HALLUCINATION_ARMS[a]], Finding.MAJOR) for a in LLM_EXTRACTION_ARMS}
    return {
        "qwen_major_below_2pct": float(major["qwen"] < MAJOR_LIMIT_PCT),
        "glm_lowest_major_among_llms": float(min(major, key=major.get) == "glm"),
    }


def r1() -> dict[str, float]:
    return {"model_b": _rescraper_model_b()}


def _rescraper_model_b() -> float:
    """Model size in the ReScraper rows' system label of the frozen devset table (``Qwen3-0.6B``)."""
    return float(re.search(r"ReScraper \(Qwen3-([\d.]+)B, H200", RESCRAPER_DEVSET_TABLE.read_text())[1])


def r2() -> dict[str, float]:
    rewritten, _ = _rewrites()
    output = documents(_srs_cells()[SRS_RESCRAPER])
    return {"model_b": _rescraper_model_b(), "copied_majority": float(rewritten / output < 0.5)}


def r3() -> dict[str, float]:
    return {"attr_pct": 100 * system_recall(_devset(), RESCRAPER, RECALLS["attr"])}


def r4() -> dict[str, float]:
    devset = _devset()
    pages = _with_output(devset, RESCRAPER)
    scores = {s: _subset_rouge(devset, s, pages) for s in DEVSET_SYSTEMS}
    precision_rank = sorted(scores, key=lambda s: scores[s].precision, reverse=True)
    return {
        "pages": len(pages),
        "rescraper_precision": scores[RESCRAPER].precision,
        "rescraper_precision_rank": precision_rank.index(RESCRAPER) + 1,
        "glm_precision_first": float(precision_rank[0] == GLM),
        "rescraper_recall": scores[RESCRAPER].recall,
        "mineru_recall": scores[MINERU].recall,
        "qwen_recall": scores[QWEN].recall,
    }


def _wmb_deleted() -> int:
    """Pages ReScraper's model deleted on WebMainBench, summed over the run's four shard logs."""
    return sum(ast.literal_eval(m)["tag<delete>"] for m in re.findall(r"DONE (\{.*\})", RESCRAPER_WMB_LOG.read_text()))


def r5() -> dict[str, float]:
    wmb = _webmainbench()
    pages = _with_output(wmb, RESCRAPER)
    rescraper, qwen = _subset_rouge(wmb, RESCRAPER, pages), _subset_rouge(wmb, QWEN, pages)
    return {
        "deleted_pct": 100 * _wmb_deleted() / len(wmb.page_ids),
        "rescraper_precision": rescraper.precision,
        "qwen_precision": qwen.precision,
        "rescraper_recall": rescraper.recall,
        "qwen_recall": qwen.recall,
    }


def r6() -> dict[str, float]:
    devset, wmb = _devset(), _webmainbench()
    dev_pages, wmb_pages = _with_output(devset, RESCRAPER), _with_output(wmb, RESCRAPER)
    return {
        "devset_empty": len(devset.page_ids) - len(dev_pages),
        "devset_pages": len(devset.page_ids),
        "devset_output_pages": len(dev_pages),
        "devset_output_f1": _subset_rouge(devset, RESCRAPER, dev_pages).f1,
        "devset_output_mineru_f1": _subset_rouge(devset, MINERU, dev_pages).f1,
        "wmb_empty": len(wmb.page_ids) - len(wmb_pages),
        "wmb_pages": len(wmb.page_ids),
        "wmb_deleted": _wmb_deleted(),
        "wmb_output_pages": len(wmb_pages),
        "wmb_output_f1": _subset_rouge(wmb, RESCRAPER, wmb_pages).f1,
        "wmb_output_qwen_f1": _subset_rouge(wmb, QWEN, wmb_pages).f1,
    }


def r7() -> dict[str, float]:
    paired = json.loads(RESCRAPER_SRS.read_text())
    rewritten, major = _rewrites()
    return {
        "rescraper_srs": srs(_srs_cells()[SRS_RESCRAPER]),
        "trafilatura_same_pages_srs": paired["Trafilatura"]["paired_srs"],
        "pages": documents(_srs_cells()[SRS_RESCRAPER]),
        "rewrites_with_major_pct": 100 * major / rewritten,
        "caption_pages": documents(_srs_cells()[SRS_RESCRAPER]),
    }


def r8() -> dict[str, float]:
    rewritten, major = _rewrites()
    output = documents(_srs_cells()[SRS_RESCRAPER])
    pages_with_major = sum(c > 0 for c in _findings()[HALLUCINATION_ARMS["rescraper"]].counts[Finding.MAJOR])
    return {
        "rewrites_with_major": major,
        "rewrites": rewritten,
        "kept_with_major": pages_with_major - major,
        "kept": output - rewritten,
        "caption_pages": len(load_findings(FINDINGS).page_ids),
        "caption_output_pages": output,
    }


def r9() -> dict[str, float]:
    devset, wmb = _devset(), _webmainbench()
    wmb_score, dev_score = system_rouge(wmb, RESCRAPER), system_rouge(devset, RESCRAPER)
    arm = _findings()[HALLUCINATION_ARMS["rescraper"]]
    return {
        "wmb_f1": wmb_score.f1,
        "wmb_p": wmb_score.precision,
        "wmb_r": wmb_score.recall,
        "dev_f1": dev_score.f1,
        "dev_p": dev_score.precision,
        "dev_r": dev_score.recall,
        **{name: system_recall(devset, RESCRAPER, category) for name, category in RECALLS.items()},
        "srs": srs(_srs_cells()[SRS_RESCRAPER]),
        "major_pct": share_percent(arm, Finding.MAJOR),
        "medium_pct": share_percent(arm, Finding.MEDIUM),
        "minor_pct": share_percent(arm, Finding.MINOR),
        "spacing_pct": share_percent(arm, Finding.WHITESPACE),
    }
