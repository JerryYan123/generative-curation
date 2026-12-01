# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Section 6 tables' printed cells are the final revision's (Overleaf commit e91ca83), ReScraper rows included.

Each registry ``printed`` text is compared with its cell in the LaTeX block of the final revision, and every body
row of the block is registered. ReScraper's hallucination row is a share of the pages it outputs text for, which
the frozen caches identify.
"""

import re
from pathlib import Path

import pytest

from generative_curation.metrics.hallucination import Finding, load_findings
from generative_curation.metrics.srs import documents, load_cells
from generative_curation.registry import load_registry

REPO = Path(__file__).resolve().parents[1]
BLOCKS = REPO / "references" / "tex" / "blocks"
CACHE = REPO / "sections" / "sec6_analyses" / "cache"
RESCRAPER_SRS_CELL = "ReScraper (H200) | own output"
RESCRAPER_ARM = "ReScraper (0.6B)"
RESCRAPER_OUTPUT_PAGES = 906  # "Of the 906 pages ReScraper extracts"
_MARKUP_RE = re.compile(r"\\(?:textbf|underline)\{([^}]*)\}")
# LaTeX row label -> registry key prefix, per table.
ROWS = {
    "tab:extraction-main": {
        "Trafilatura": "trafilatura",
        "Resiliparse": "resiliparse",
        "MinerU-HTML": "mineru_html",
        "ReScraper (0.6B)": "rescraper",
        "Qwen3-8B Distill": "qwen3_8b",
        "GPT-OSS-120B": "gpt_oss_120b",
        "GLM-5.3": "glm_5_3",
        "Resiliparse (Our fork)": "fork",
    },
    "tab:srs-grid": {
        "Qwen3-8B SFT": "qwen3_8b",
        "GPT-OSS-120B": "gpt_oss_120b",
        "GLM-5.3": "glm_5_3",
    },
    "tab:hallucination-1k": {
        "Trafilatura": "trafilatura",
        "Resiliparse": "resiliparse",
        "GC Cascade": "gc_cascade",
        "ReScraper (0.6B)": "rescraper",
        "Qwen3-8B Distill": "qwen3_8b",
        "GPT-OSS-120B": "gpt_oss_120b",
        "GLM-5.3": "glm_5_3",
    },
}


def _cell(text: str) -> str:
    return _MARKUP_RE.sub(r"\1", text).replace(r"\%", "")


def _body_rows(block: Path) -> dict[str, list[str]]:
    """Row label -> the row's printed cells, markup and percent signs removed (rows of numbers only)."""
    rows = {}
    for line in block.read_text().splitlines():
        label, *cells = (part.strip() for part in line.strip().removesuffix("\\\\").split("&"))
        if cells and re.fullmatch(r"[\d.]+", _cell(cells[0])):
            rows[label] = [_cell(c) for c in cells]
    return rows


def _printed(label: str) -> dict[str, list[str]]:
    by_row: dict[str, list[str]] = {}
    for cell in load_registry(REPO / "registry.yaml").get(label).printed:
        by_row.setdefault(cell.key.split(".")[0], []).append(cell.text)
    return by_row


@pytest.mark.parametrize("label", sorted(ROWS))
def test_printed_cells_are_the_final_revisions_rows(label):
    rows = _body_rows(BLOCKS / f"{label.replace(':', '-')}.tex")
    assert set(rows) == set(ROWS[label])
    assert _printed(label) == {ROWS[label][row]: cells for row, cells in rows.items()}


def test_rescraper_findings_fall_on_the_906_pages_it_outputs():
    cross = load_cells(CACHE / "tab3" / "srs_cross_counts.json").cells[RESCRAPER_SRS_CELL]
    findings = load_findings(CACHE / "tab4" / "page_findings.json").arms[RESCRAPER_ARM]
    assert documents(cross) == RESCRAPER_OUTPUT_PAGES
    for kind in Finding:
        assert all(c == 0 for c, text in zip(findings.counts[kind], cross, strict=True) if text is None)
