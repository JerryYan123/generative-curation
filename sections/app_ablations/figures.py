# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Appendix figures ``fig:filter-ablation`` and ``fig:extractor-ablation`` (Data Curation Ablations).

Both were drawn in one run of the author's ``scratch/filter_extract_ablation/plot_split.py`` (2026-11-14 16:16:10
PST) from the frozen Olmix-51 records of the 2026-11-03 GCS scan; the corpora are the old-dedup GC arms. The
script runs here unmodified on the same records. It imports the paper's rcParams and three helpers of
``plot_olmixexact_bpb_by_size.py``, which is executed from its vendored copy; its legend labels read each arm's
pool size from the curation plan, parsed from its vendored copy, and the record loader is a stand-in that the
helpers never call.
"""

import shutil
import tempfile
from pathlib import Path

from generative_curation.pretraining.asrun import (
    SWEEPS,
    CurationMethod,
    constant,
    marin_modules,
    no_network,
    pool_tokens,
)
from generative_curation.provenance import run_script, stub_module

HERE = Path(__file__).parent
VENDORED = HERE / "vendored"
SCRIPT = VENDORED / "plot_split.py"
RECORDS = HERE / "cache" / "records" / "olmix51_records_2026-11-03.json"
FILTER_ABLATION = "olmixexact_olmix51_bpb_by_size_filter_ablation_cascade_extractor"
EXTRACTOR_ABLATION = "olmixexact_olmix51_bpb_by_size_extract_ablation_llm_filter"
FIGURE_SUFFIXES = (".pdf", ".png")


def filter_ablation(out_dir: Path) -> None:
    _render(FILTER_ABLATION, out_dir)


def extractor_ablation(out_dir: Path) -> None:
    _render(EXTRACTOR_ABLATION, out_dir)


def _render(stem: str, out_dir: Path) -> None:
    """Run the script (it draws both figures) and keep ``stem``'s PDF and PNG."""
    stand_ins = [
        stub_module(
            f"{SWEEPS}.curation_plan",
            METHODS={m: CurationMethod(t) for m, t in pool_tokens(VENDORED / "curation_plan.py").items()},
        ),
        stub_module(
            f"{SWEEPS}.plot_loss_vs_tokens_by_size",
            PAPER_RCPARAMS=constant(VENDORED / "plot_loss_vs_tokens_by_size.py", "PAPER_RCPARAMS"),
        ),
        stub_module(f"{SWEEPS}.plot_olmo_bpb_by_size_10k", _load_records=no_network),
    ]
    vendored = [(f"{SWEEPS}.plot_olmixexact_bpb_by_size", VENDORED / "plot_olmixexact_bpb_by_size.py")]
    with tempfile.TemporaryDirectory(prefix="gencur-") as scratch, marin_modules(stand_ins, vendored):
        run_script(SCRIPT, [str(RECORDS), scratch])
        for suffix in FIGURE_SUFFIXES:
            shutil.move(Path(scratch) / f"{stem}{suffix}", out_dir / f"{stem}{suffix}")
