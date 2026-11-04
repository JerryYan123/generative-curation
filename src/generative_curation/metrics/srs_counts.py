# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 for ``tab:srs-grid``: per-document SRS cross counts for every cell, from the intersect-1k texts.

The cells are the ones the as-paper ``srs_grid.py`` builds (vendored, imported unmodified with its input paths
pointed at ``--intersect1k``): the three generators under our spec and the four WRAP styles, and the three
rule-based extractors. Two more come from ``rescraper_srs_gpu.py``: ReScraper's own output (the authors' stack on
an H200) and Trafilatura on the pages ReScraper outputs. Every cell's score must equal its published 3-place value
(``srs_grid.json``, ``rescraper_srs_gpu.json``) before anything is written.

    python -m generative_curation.metrics.srs_counts --intersect1k INTERSECT1K_DIR --out srs_cross_counts.json
"""

import argparse
import gzip
import json
import logging
from pathlib import Path

from generative_curation.metrics.srs import SrsCells, cross_counts, srs, write_cells
from generative_curation.metrics.vendored_code import vendored_module

logger = logging.getLogger(__name__)

SPEC = "our spec"
RESCRAPER = "ReScraper (H200)"
RESCRAPER_CELL = f"{RESCRAPER} | own output"
TRAFILATURA_PAIRED_CELL = f"trafilatura | {RESCRAPER} pages"


def build_texts(intersect1k: Path) -> tuple[list[str], dict[str, dict[str, str]]]:
    """The sample's page ids and every cell's non-empty texts, keyed ``"<row> | <column>"``."""
    srs_grid = vendored_module("srs_grid")
    srs_grid.EXTRACT_ROOT = intersect1k / "extract"
    srs_grid.WRAP_ROOT = intersect1k / "wrap"
    with gzip.open(intersect1k / "input" / "sample_with_resiliparse.jsonl.gz", "rt") as fh:
        rows = [json.loads(line) for line in fh]
    cells = {f"{row} | {col}": texts for (row, col), texts in srs_grid.build_cells(rows).items()}
    rescraper = {i: t for i, t in srs_grid.load_extract("rescraper_gpu").items() if t and t.strip()}
    cells[RESCRAPER_CELL] = rescraper
    cells[TRAFILATURA_PAIRED_CELL] = {i: t for i, t in cells[f"trafilatura | {SPEC}"].items() if i in rescraper}
    return [r["warc_record_id"] for r in rows], cells


def published_scores(intersect1k: Path) -> dict[str, float]:
    """The 3-place scores the paper's tables were printed from."""
    grid = json.loads((intersect1k / "srs_grid.json").read_text())["cells"]
    paired = json.loads((intersect1k / "rescraper_srs_gpu.json").read_text())
    return {
        **{cell: entry["srs"] for cell, entry in grid.items()},
        RESCRAPER_CELL: paired[RESCRAPER]["own_srs"],
        TRAFILATURA_PAIRED_CELL: paired["Trafilatura"]["paired_srs"],
    }


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--intersect1k", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    page_ids, texts = build_texts(args.intersect1k)
    expected = published_scores(args.intersect1k)
    cells = {}
    for name, cell in texts.items():
        counts = cross_counts(cell)
        cells[name] = tuple(counts.get(page) for page in page_ids)
        score = srs(cells[name])
        logger.info("%-48s n=%4d srs=%.6f published %.3f", name, len(cell), score, expected[name])
        if round(score, 3) != expected[name]:
            raise SystemExit(f"{name}: {score!r} does not round to the published {expected[name]}")
    write_cells(args.out, SrsCells(page_ids=tuple(page_ids), cells=cells))
    logger.info("wrote %s (%d cells)", args.out, len(cells))


if __name__ == "__main__":
    main()
