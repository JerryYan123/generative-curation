# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 6 tables: ``tab:extraction-main``, ``tab:srs-grid`` and ``tab:hallucination-1k``.

Each entry computes its printed cells from cached per-page statistics (``generative_curation.metrics``), writes
them at full precision to ``<label>.json``, and returns them for the registry's checks. Cells whose inputs are lost
(nine WebMainBench cells of ``tab:extraction-main``) are carried in the registry as recorded values.

ReScraper deletes 94 of the 1,000 pages. Its ``tab:hallucination-1k`` row is a share of the 906 pages it outputs
text for, the pages whose text is non-empty in its own-output cell of the SRS cache (the same H200 run the judge
read); every other row is a share of all 1,000 pages, a page without output counting as clean.
"""

import json
from pathlib import Path

from generative_curation.metrics.extraction import load_page_scores, system_recall, system_rouge
from generative_curation.metrics.hallucination import ArmFindings, Finding, load_findings, share_percent
from generative_curation.metrics.srs import load_cells, srs

HERE = Path(__file__).parent
CACHE = HERE / "cache"
DEVSET_SCORES = CACHE / "tab2" / "devset_page_scores.json.gz"
WEBMAINBENCH_SCORES = CACHE / "tab2" / "webmainbench_page_scores.json.gz"
SRS_CELLS = CACHE / "tab3" / "srs_cross_counts.json"
PAGE_FINDINGS = CACHE / "tab4" / "page_findings.json"

# Registry row key -> system label in the page-score caches, in table order.
EXTRACTION_ROWS = {
    "trafilatura": "Trafilatura",
    "resiliparse": "Resiliparse",
    "mineru_html": "MinerU-HTML",
    "rescraper": "ReScraper (Qwen3-0.6B)",
    "qwen3_8b": "Qwen3-8B Distill",
    "gpt_oss_120b": "GPT-OSS-120B",
    "glm_5_3": "GLM-5.3",
    "fork": "Resiliparse (Our fork)",
}
# Target-content recall columns -> content_fidelity categories.
RECALL_COLUMNS = {"attr": "WHO", "code": "CODE", "math": "MATH", "table": "TABLE"}

SRS_COLUMNS = {
    "spec": "our spec",
    "wrap_qa": "WRAP Q/A",
    "wrap_easy": "WRAP easy",
    "wrap_medium": "WRAP medium",
    "wrap_hard": "WRAP hard",
}
SRS_GENERATORS = {"qwen3_8b": "qwen3-8b-sft", "gpt_oss_120b": "gpt-oss-120b", "glm_5_3": "glm-5.3"}

HALLUCINATION_ROWS = {
    "trafilatura": "Trafilatura",
    "resiliparse": "Resiliparse",
    "gc_cascade": "GC Cascade",
    "qwen3_8b": "Qwen3-8B Distill",
    "gpt_oss_120b": "GPT-OSS-120B",
    "glm_5_3": "GLM-5.3",
    "rescraper": "ReScraper (0.6B)",
}
# Rows printed as a share of the pages the system outputs text for -> its own-output SRS cell (None = no text).
HALLUCINATION_OUTPUT_PAGES = {"rescraper": "ReScraper (H200) | own output"}
HALLUCINATION_COLUMNS = {
    "major": Finding.MAJOR,
    "medium": Finding.MEDIUM,
    "minor": Finding.MINOR,
    "spacing": Finding.WHITESPACE,
}


def extraction_main(out_dir: Path) -> dict[str, float]:
    devset, webmainbench = load_page_scores(DEVSET_SCORES), load_page_scores(WEBMAINBENCH_SCORES)
    values = {}
    for row, system in EXTRACTION_ROWS.items():
        if system in webmainbench.systems:
            score = system_rouge(webmainbench, system)
            values |= {f"{row}.wmb_f1": score.f1, f"{row}.wmb_p": score.precision, f"{row}.wmb_r": score.recall}
        score = system_rouge(devset, system)
        values |= {f"{row}.dev_f1": score.f1, f"{row}.dev_p": score.precision, f"{row}.dev_r": score.recall}
        for column, category in RECALL_COLUMNS.items():
            values[f"{row}.{column}"] = system_recall(devset, system, category)
    return _written(out_dir / "tab-extraction-main.json", values)


def srs_grid(out_dir: Path) -> dict[str, float]:
    cells = load_cells(SRS_CELLS).cells
    values = {
        f"{row}.{column}": srs(cells[f"{generator} | {cell}"])
        for row, generator in SRS_GENERATORS.items()
        for column, cell in SRS_COLUMNS.items()
    }
    return _written(out_dir / "tab-srs-grid.json", values)


def hallucination_1k(out_dir: Path) -> dict[str, float]:
    judged, srs_cells = load_findings(PAGE_FINDINGS), load_cells(SRS_CELLS)
    if judged.page_ids != srs_cells.page_ids:
        raise ValueError(f"{PAGE_FINDINGS} and {SRS_CELLS} list different pages")
    arms = {row: judged.arms[arm] for row, arm in HALLUCINATION_ROWS.items()}
    for row, cell in HALLUCINATION_OUTPUT_PAGES.items():
        arms[row] = output_pages(arms[row], srs_cells.cells[cell])
    values = {
        f"{row}.{column}": share_percent(findings, kind)
        for row, findings in arms.items()
        for column, kind in HALLUCINATION_COLUMNS.items()
    }
    return _written(out_dir / "tab-hallucination-1k.json", values)


def output_pages(findings: ArmFindings, cross: tuple[int | None, ...]) -> ArmFindings:
    """``findings`` restricted to the pages with output text (a non-None cross count in the arm's SRS cell)."""
    kept = [count is not None for count in cross]
    for kind, per_page in findings.counts.items():
        if any(c > 0 and not keep for c, keep in zip(per_page, kept, strict=True)):
            raise ValueError(f"{findings.source}: a {kind} finding on a page without output text")
    counts = {
        kind: tuple(c for c, keep in zip(per_page, kept, strict=True) if keep)
        for kind, per_page in findings.counts.items()
    }
    return ArmFindings(source=findings.source, counts=counts)


def _written(path: Path, values: dict[str, float]) -> dict[str, float]:
    path.write_text(json.dumps(values, indent=1) + "\n")
    return values
