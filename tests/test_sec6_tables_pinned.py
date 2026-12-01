# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Section 6 tables' printed cells are the paper's: Dec-1 for every row, Nov-3 for the ReScraper row.

The Dec-1 paper dropped the ReScraper rows of these three tables; the registry keeps them, checked against the
Nov-3 export. Each registry ``printed`` text is compared with its cell in the LaTeX block it is pinned to, and the
two versions of each table are shown to differ only in that row.
"""

import re
from pathlib import Path

import pytest

from generative_curation.registry import load_registry

REPO = Path(__file__).resolve().parents[1]
DEC1_BLOCKS = REPO / "references" / "tex" / "blocks"
NOV3_BLOCKS = REPO / "sections" / "sec6_analyses" / "cache" / "reference" / "nov3"
RESCRAPER = "rescraper"
NOT_REPORTED = "---"
_MARKUP_RE = re.compile(r"\\(?:textbf|underline)\{([^}]*)\}")
# LaTeX row label -> registry key prefix, per table.
ROWS = {
    "tab:extraction-main": {
        "Trafilatura": "trafilatura",
        "Resiliparse": "resiliparse",
        "MinerU-HTML": "mineru_html",
        "Qwen3-8B Distill": "qwen3_8b",
        "GPT-OSS-120B": "gpt_oss_120b",
        "GLM-5.3": "glm_5_3",
        "Resiliparse (Our fork)": "fork",
        r"ReScraper (Qwen3-0.6B)$^\ast$": RESCRAPER,
    },
    "tab:srs-grid": {
        "Qwen3-8B SFT": "qwen3_8b",
        "GPT-OSS-120B": "gpt_oss_120b",
        "GLM-5.3": "glm_5_3",
        r"ReScraper (0.6B)$^\dagger$": RESCRAPER,
    },
    "tab:hallucination-1k": {
        "Trafilatura": "trafilatura",
        "Resiliparse": "resiliparse",
        "GC Cascade": "gc_cascade",
        "Qwen3-8B Distill": "qwen3_8b",
        "GPT-OSS-120B": "gpt_oss_120b",
        "GLM-5.3": "glm_5_3",
        "ReScraper (0.6B)": RESCRAPER,
    },
}


def _cells(block: Path, labels: dict[str, str]) -> dict[str, list[str]]:
    """Registry key prefix -> the row's printed cells, markup and percent signs removed."""
    rows = {}
    for line in block.read_text().splitlines():
        label, *cells = (part.strip() for part in line.removesuffix("\\\\").strip().rstrip("\\").split("&"))
        if label in labels:
            rows[labels[label]] = [_MARKUP_RE.sub(r"\1", c).replace(r"\%", "") for c in cells]
    return rows


def _printed(label: str) -> dict[str, list[str]]:
    by_row: dict[str, list[str]] = {}
    for cell in load_registry(REPO / "registry.yaml").get(label).printed:
        by_row.setdefault(cell.key.split(".")[0], []).append(cell.text)
    return by_row


@pytest.mark.parametrize("label", sorted(ROWS))
def test_printed_cells_match_dec1_and_the_nov3_rescraper_row(label):
    block = label.replace(":", "-") + ".tex"
    dec1, nov3 = _cells(DEC1_BLOCKS / block, ROWS[label]), _cells(NOV3_BLOCKS / block, ROWS[label])
    printed = _printed(label)
    assert RESCRAPER not in dec1
    assert {row: cells for row, cells in nov3.items() if row != RESCRAPER} == dec1
    assert printed[RESCRAPER] == [c for c in nov3[RESCRAPER] if c != NOT_REPORTED]
    assert {row: cells for row, cells in printed.items() if row != RESCRAPER} == dec1
