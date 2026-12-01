# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of §6 (extraction, coverage, diversity, limitations), the §4 extractor numbers it scores, and the
ReScraper comparison of §2 and §6.

Each function returns the computed value of every printed cell of one claim in ``claims.yaml``, from the caches
of ``tab:extraction-main`` (per-page ROUGE-5 counts), ``tab:srs-grid`` (per-document cross counts and the
bootstrap grid), ``tab:hallucination-1k`` (per-page findings) and ``fig:token-counts`` (the topic tally), the
extractor scores of the lpv11 12k split, the URL-coverage counts and the ReScraper run outputs. ReScraper's text
pages are those with a cross count in its ``tab:srs-grid`` cell; its ``tab:hallucination-1k`` row counts over them.
"""

import functools
import json
import re
import statistics
from pathlib import Path

from generative_curation.metrics.extraction import PageScores, load_page_scores, system_recall, system_rouge
from generative_curation.metrics.hallucination import Finding, load_findings, share_percent
from generative_curation.metrics.srs import documents, load_cells, srs

HERE = Path(__file__).parent
CACHE = HERE / "cache"
DEVSET = CACHE / "tab2" / "devset_page_scores.json.gz"
WEBMAINBENCH = CACHE / "tab2" / "webmainbench_page_scores.json.gz"
ASSEMBLED = CACHE / "tab2" / "sep19_assembled" / "extraction_main_table.md"
RESCRAPER_DEVSET_TABLE = CACHE / "tab2" / "rescraper" / "devset_table_all_rows_goldmd.md"
SRS_CELLS = CACHE / "tab3" / "srs_cross_counts.json"
SRS_GRID = CACHE / "tab3" / "srs_grid.json"
RESCRAPER_SRS = CACHE / "tab3" / "rescraper_srs_gpu.json"
FINDINGS = CACHE / "tab4" / "page_findings.json"
FINDINGS_TABLE = CACHE / "tab4" / "table4_hallucination_with_rescraper.md"
TOPICS = CACHE / "fig6_rerun" / "topic_share_tally_rerun.json"  # fig:token-counts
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
EXISTING_EXTRACTORS = (*BASELINE_EXTRACTORS, RESCRAPER)  # Table 2's "Existing Extractors" group
DEVSET_SYSTEMS = (*EXISTING_EXTRACTORS, *GC_EXTRACTORS)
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
RESCRAPER_SRS_RUN = "ReScraper (H200)"  # its entry in the run's summary (RESCRAPER_SRS)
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
LLM_EXTRACTION_ARMS = ("qwen", "gpt_oss", "glm")  # GC-LLM's extractors
TABLE4_LLM_ARMS = ("rescraper", *LLM_EXTRACTION_ARMS)  # Table 4's "LLM-Based Extraction" group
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


def _rescraper_text_pages() -> list[int]:
    """Indices of the 1,000 judged pages where ReScraper produced text (a cross count in its SRS cell)."""
    cells = load_cells(SRS_CELLS)
    if cells.page_ids != load_findings(FINDINGS).page_ids:
        raise ValueError("the SRS and hallucination caches judge different pages")
    return [i for i, cross in enumerate(cells.cells[SRS_RESCRAPER]) if cross is not None]


def _major_share(arm: str) -> float:
    """An arm's Table 4 major share: ReScraper over its pages with text, every other arm over all pages."""
    if arm == "rescraper":
        return _rescraper_share(Finding.MAJOR)
    return share_percent(_findings()[HALLUCINATION_ARMS[arm]], Finding.MAJOR)


def _rescraper_share(kind: Finding) -> float:
    """Percent of ReScraper's pages with text that carry at least one finding of ``kind`` (its Table 4 row)."""
    per_page = _findings()[HALLUCINATION_ARMS["rescraper"]].counts[kind]
    pages = _rescraper_text_pages()
    if any(per_page[i] for i in set(range(len(per_page))) - set(pages)):
        raise ValueError("a page without ReScraper text carries a finding")
    return 100 * sum(per_page[i] > 0 for i in pages) / len(pages)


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
        "caption_wmb_baselines_beaten": sum(best_gc > wmb[b] for b in EXISTING_EXTRACTORS),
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
    major = {a: _major_share(a) for a in TABLE4_LLM_ARMS}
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
    return {"table2_model_b": _rescraper_model_b(), "table4_model_b": _rescraper_model_b()}


def r3() -> dict[str, float]:
    return {"attr_pct": 100 * system_recall(_devset(), RESCRAPER, RECALLS["attr"])}


def _run_note(pattern: str) -> int:
    """A count from the merged Table 4 run notes."""
    return int(re.search(pattern, FINDINGS_TABLE.read_text())[1])


def r7() -> dict[str, float]:
    cell = _srs_cells()[SRS_RESCRAPER]
    run = json.loads(RESCRAPER_SRS.read_text())[RESCRAPER_SRS_RUN]
    with_text = documents(cell)
    model_kept = _run_note(r"It keeps (\d+) of the 1,000 pages")
    model_deleted = _run_note(r"deleted \d+ instead of (\d+)")
    if run["own_n"] != with_text:
        raise ValueError(f"the SRS summary covers {run['own_n']} ReScraper pages, the cross counts {with_text}")
    return {
        "pages_without_text": len(cell) - with_text,
        "pages": len(cell),
        "srs": srs(cell),
        "srs_sd": run["own_sd"],
        "pages_with_text": with_text,
        "model_deleted": model_deleted,
        "never_output": len(cell) - model_kept - model_deleted,
        "emptied_after_output": model_kept - with_text,
    }


def r8() -> dict[str, float]:
    rewritten, major = _rewrites()
    pages_with_major = sum(c > 0 for c in _findings()[HALLUCINATION_ARMS["rescraper"]].counts[Finding.MAJOR])
    with_text = len(_rescraper_text_pages())
    return {
        "pages_with_text": with_text,
        "rewrites": rewritten,
        "rewrites_again": rewritten,
        "rewrites_with_major": major,
        "pages_with_major": pages_with_major,
        "other_pages_with_major": pages_with_major - major,
        "other_pages": with_text - rewritten,
    }


def r9() -> dict[str, float]:
    devset, wmb = _devset(), _webmainbench()
    wmb_score, dev_score = system_rouge(wmb, RESCRAPER), system_rouge(devset, RESCRAPER)
    return {
        "wmb_f1": wmb_score.f1,
        "wmb_p": wmb_score.precision,
        "wmb_r": wmb_score.recall,
        "dev_f1": dev_score.f1,
        "dev_p": dev_score.precision,
        "dev_r": dev_score.recall,
        **{name: system_recall(devset, RESCRAPER, category) for name, category in RECALLS.items()},
        "major_pct": _rescraper_share(Finding.MAJOR),
        "medium_pct": _rescraper_share(Finding.MEDIUM),
        "minor_pct": _rescraper_share(Finding.MINOR),
        "spacing_pct": _rescraper_share(Finding.WHITESPACE),
    }
