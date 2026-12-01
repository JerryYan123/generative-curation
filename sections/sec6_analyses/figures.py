# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 6 figures: ``fig:token-counts`` (WebOrganizer topic composition and size of each corpus).

The paper's figure was drawn for the rerun corpora by ``.cache/gc_rerun/plot_fig6_rerun.py`` (Marin rerun snapshot
``54891ca34f``) at 2026-11-30T15:09Z: it patches the paper script ``plot_topic_share_panel.py`` (corpora, labels,
store regions, output paths) and draws with that script's own functions. Both run unmodified here, from a
scratch tree laid out like the Marin checkout, with the script's relative output directory under it, so the
rerun finds the tally it wrote (``topic_share_tally_rerun.json``) where it reads it. Two Marin imports are
stood in for: ``rigging``'s filesystem, which only ``--refresh`` uses, and ``crop_pdf_to_ink``. The paper's file
was cropped by that run (pdfcrop 1.40 at 2026-11-30T15:09:24Z); the stand-in crops the same way, with that instant
as ``SOURCE_DATE_EPOCH`` so the wrapper is the same from run to run (its dates are written in UTC and its /ID
differs, so it is not the paper's byte for byte). Without pdfcrop the PDF stays uncropped; its decoded streams
still all occur in the paper's crop.

The printed shares and totals are computed with the script's own ``group_rows`` over the rerun's corpora, so
they are checked on machines without Arial too, where the drawing itself (label fitting measures Arial) cannot be.
"""

import contextlib
import json
import logging
import runpy
import shutil
import types
from collections.abc import Iterator
from pathlib import Path

from generative_curation.pretraining.asrun import SWEEPS, marin_modules, scratch_tree
from generative_curation.provenance import run_script, stub_module
from generative_curation.render.crop import PDFCROP, pdfcrop

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
RERUN = HERE / "vendored" / "rerun_20261201"
RERUN_SCRIPT = RERUN / "plot_fig6_rerun.py"
PANEL_SCRIPT = RERUN / "plot_topic_share_panel.py"
TALLY = HERE / "cache" / "fig6_rerun" / "topic_share_tally_rerun.json"
PANEL_MODULE = f"{SWEEPS}.plot_topic_share_panel"
# Where the rerun script sits in the Marin checkout, and where it reads its tally and writes its figures
# (relative to the working directory it runs from, the checkout root).
SCRIPT_IN_TREE = ".cache/gc_rerun/plot_fig6_rerun.py"
FIGURES_IN_TREE = Path("scratch") / "plots" / "topic_share_rerun"
TOKEN_COUNTS_OUTPUTS = ("topic_share_panel_sns.pdf", "topic_share_panel_sns.png")
PAPER_CROP_EPOCH = 1796051364  # 2026-11-30T15:09:24Z, the paper file's crop time
GROUP_KEYS = {
    "Science, Health & Education": "science",
    "Code & Hardware": "code",
    "Humanities & Civic": "humanities",
    "Business & Industry": "business",
    "Leisure & Lifestyle": "leisure",
    "Adult": "adult",
}


def token_counts(out_dir: Path) -> dict[str, float]:
    out_dir = out_dir.resolve()  # the rerun script runs from the scratch checkout's root
    files = {SCRIPT_IN_TREE: RERUN_SCRIPT, str(FIGURES_IN_TREE / TALLY.name): TALLY}
    with scratch_tree(files) as tree, panel_module(), contextlib.chdir(tree):
        run_script(tree / SCRIPT_IN_TREE)
        for name in TOKEN_COUNTS_OUTPUTS:
            shutil.move(tree / FIGURES_IN_TREE / name, out_dir / name)
    return token_count_values(json.loads(TALLY.read_text()))


def token_count_values(tally: dict) -> dict[str, float]:
    """Each rerun corpus's group shares (percent) and total (billions of tokens), as the figure draws them."""
    with panel_module() as panel:
        corpora = runpy.run_path(str(RERUN_SCRIPT), run_name="gencur_plot_fig6_rerun")["CORPORA"]
        names = [name for name, _, _ in panel.GROUPS]
        if names != list(GROUP_KEYS):
            raise ValueError(f"the script's topic groups changed: {names}")
        panel.CORPUS_LABELS = {corpus: label for corpus, (label, _) in corpora.items()}
        rows = panel.group_rows(tally)
    values = {}
    for corpus, billions, total in rows:
        for name, value in zip(names, billions, strict=True):
            values[f"{corpus}.{GROUP_KEYS[name]}"] = value / total * 100
        values[f"{corpus}.total"] = total
    return values


@contextlib.contextmanager
def panel_module() -> Iterator[types.ModuleType]:
    """The paper's topic-share script, executed under its Marin name with the Marin stand-ins installed."""
    stand_ins = [
        stub_module("rigging.filesystem.factory", filesystem=_no_gcs),
        stub_module(f"{SWEEPS}.plot_loss_vs_tokens_by_size", crop_pdf_to_ink=crop_pdf_to_ink),
    ]
    with marin_modules(stand_ins, [(PANEL_MODULE, PANEL_SCRIPT)]) as modules:
        yield modules[PANEL_MODULE]


def crop_pdf_to_ink(path: Path) -> None:
    """Stand-in for Marin's ``crop_pdf_to_ink``: pdfcrop with zero margins, in place, when pdfcrop is installed."""
    if shutil.which(PDFCROP) is None:
        logger.warning("pdfcrop is not installed; %s stays uncropped", path.name)
        return
    cropped = path.with_suffix(".cropped.pdf")
    pdfcrop(path, cropped, source_date_epoch=PAPER_CROP_EPOCH)
    cropped.replace(path)


def _no_gcs(*_args, **_kwargs):
    raise RuntimeError("Tier 0 reads the cached tally; re-reading the store artifacts is Tier 1")
