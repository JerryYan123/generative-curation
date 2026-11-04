# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 6 figures: ``fig:token-counts`` (WebOrganizer topic composition and size of each corpus).

The as-run script (Marin ``d3ebceb6bc``, vendored) runs unmodified from a scratch copy laid out like the Marin
tree, so it finds the cached tally where it writes its figures. Two Marin imports are stood in for: ``rigging``'s
filesystem, which only ``--refresh`` uses, and ``crop_pdf_to_ink``. The paper's file was cropped by hand with
pdfcrop 1.40 at 2026-09-26T10:49:27Z; the stand-in crops the same way, with that instant as ``SOURCE_DATE_EPOCH`` so
the wrapper is the same from run to run (its dates are written in UTC and its /ID differs, so it is not the paper's
byte for byte). Without pdfcrop the PDF stays uncropped; its decoded streams still all occur in the paper's crop.

The printed shares and totals are computed with the script's own ``group_rows``, so they are checked on machines
without Arial too, where the drawing itself (label fitting measures Arial) cannot be.
"""

import importlib.util
import json
import logging
import shutil
import tempfile
import types
from pathlib import Path

from generative_curation.provenance import run_script, stub_module, stub_modules
from generative_curation.render.crop import PDFCROP, pdfcrop

logger = logging.getLogger(__name__)

HERE = Path(__file__).parent
SCRIPT = HERE / "vendored" / "plot_topic_share_panel.py"
TALLY = HERE / "cache" / "fig6" / "topic_share_tally.json"
# Where the script looks for its tally and writes its figures, relative to the Marin checkout it sits in.
SCRIPT_IN_TREE = Path("experiments") / "scaling_law_sweeps" / SCRIPT.name
FIGURES_IN_TREE = Path("scratch") / "plots" / "olmo_bpb_10k" / "paper"
TOKEN_COUNTS_OUTPUTS = ("topic_share_panel_sns.pdf", "topic_share_panel_sns.png")
PAPER_CROP_EPOCH = 1790419767  # 2026-09-26T10:49:27Z, the paper file's crop time
GROUP_KEYS = {
    "Science, Health & Education": "science",
    "Code & Hardware": "code",
    "Humanities & Civic": "humanities",
    "Business & Industry": "business",
    "Leisure & Lifestyle": "leisure",
    "Adult": "adult",
}


def token_counts(out_dir: Path) -> dict[str, float]:
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        script, figures = work / SCRIPT_IN_TREE, work / FIGURES_IN_TREE
        script.parent.mkdir(parents=True)
        figures.mkdir(parents=True)
        shutil.copyfile(SCRIPT, script)
        shutil.copyfile(TALLY, figures / TALLY.name)
        run_script(script, stubs=_marin_stubs())
        for name in TOKEN_COUNTS_OUTPUTS:
            shutil.move(figures / name, out_dir / name)
    return token_count_values(json.loads(TALLY.read_text()))


def token_count_values(tally: dict) -> dict[str, float]:
    """Each corpus's group shares (percent) and total (billions of tokens), as the script draws them."""
    module = _script_module()
    names = [name for name, _, _ in module.GROUPS]
    if names != list(GROUP_KEYS):
        raise ValueError(f"the script's topic groups changed: {names}")
    values = {}
    for corpus, billions, total in module.group_rows(tally):
        for name, value in zip(names, billions, strict=True):
            values[f"{corpus}.{GROUP_KEYS[name]}"] = value / total * 100
        values[f"{corpus}.total"] = total
    return values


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


def _marin_stubs() -> dict[str, types.ModuleType]:
    return {
        "rigging.filesystem": stub_module("rigging.filesystem", filesystem=_no_gcs),
        "experiments.scaling_law_sweeps.plot_loss_vs_tokens_by_size": stub_module(
            "experiments.scaling_law_sweeps.plot_loss_vs_tokens_by_size", crop_pdf_to_ink=crop_pdf_to_ink
        ),
    }


def _script_module() -> types.ModuleType:
    """The vendored script imported as a module (its ``main`` not run), with the Marin stand-ins."""
    spec = importlib.util.spec_from_file_location("gencur_plot_topic_share_panel", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    with stub_modules(_marin_stubs()):
        spec.loader.exec_module(module)
    return module
