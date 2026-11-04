# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Best MMLU choice log-probability per target domain (``fig:domain-comparison-1b``, ``fig:domain-comparison-157``).

The as-run ``plot_domain_comparison_bars --layout split`` draws both figures from Marin's MMLU rollup, a CSV
that ``consolidate_model_evals`` rewrites as evaluations land. The cache freezes, per figure, the rows of runs
whose per-run ``results.json`` existed at the render time (``rollup_asof``); the script then reads that file
where it would read the live rollup. Its output is cropped with pdfcrop, as in the paper, when this machine
has the paper's pdfcrop and Ghostscript.
"""

import csv
import gzip
import io
import shutil
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

from generative_curation.pretraining.asrun import (
    SWEEPS,
    TAG,
    constant,
    marin_modules,
    paper_style_stand_in,
    scratch_tree,
)
from generative_curation.provenance import run_script, stub_module

BARS_SCRIPT = "plot_domain_comparison_bars.py"
MMLU_LOADER = TAG / "plot_domain_v2_mmlu.py"
# Where the bar script writes, relative to its checkout.
CULTURAL_TARGET = "scratch/plots/cultural_target"
SPLIT_LAYOUT = ("--layout", "split")
RESULTS_JSON = "results.json"
SHOT_DIR = "/5shot/"


def rollup_asof(rollup: Iterable[list[str]], listing: Iterable[list[str]], cutoff: str) -> Iterator[list[str]]:
    """The rollup's header and the rows of runs whose ``5shot/<run>/results.json`` existed at ``cutoff``.

    ``listing`` rows are GCS listings (bucket, name, size, generation, metageneration, time_created, ...,
    a tenth field ``soft`` for soft-deleted objects). A run evaluated in several regions counts from its
    earliest copy; a run with no listed results is dropped.
    """
    when = datetime.fromisoformat(cutoff)
    created: dict[str, datetime] = {}
    for row in listing:
        name = row[1]
        if not name.endswith(f"/{RESULTS_JSON}") or SHOT_DIR not in name or row[9] == "soft":
            continue
        run = name.split("/")[-2]
        stamp = datetime.fromisoformat(row[5])
        created[run] = min(created.get(run, stamp), stamp)
    rows = iter(rollup)
    yield next(rows)
    for row in rows:
        if row[0] in created and created[row[0]] <= when:
            yield row


def write_rollup(rows: Iterable[list[str]], path: Path) -> None:
    """Write rows as a reproducible gzip (no timestamp in the header), newline-terminated like the frozen files."""
    text = io.StringIO()
    csv.writer(text, lineterminator="\n").writerows(rows)
    path.write_bytes(gzip.compress(text.getvalue().encode(), compresslevel=9, mtime=0))


def render_domain_bars(rollup: Path, out_dir: Path) -> None:
    """Run the as-run split-layout bar script on a frozen rollup; writes ``domain_comparison_bars_{157m,1b}``."""
    script = f"experiments/scaling_law_sweeps/{BARS_SCRIPT}"
    vendored = [
        (f"{SWEEPS}.olmo_bpb.mmlu_olmes", TAG / "mmlu_olmes.py"),
        (f"{SWEEPS}.plot_domain_v2_mmlu", MMLU_LOADER),
        (f"{SWEEPS}.make_domain_comparison_table", TAG / "make_domain_comparison_table.py"),
    ]
    with scratch_tree({script: TAG / BARS_SCRIPT}) as tree:
        stand_ins = [paper_style_stand_in(), _rollup_filesystem(rollup)]
        with marin_modules(stand_ins, vendored):
            run_script(tree / script, SPLIT_LAYOUT)
        for figure in (tree / CULTURAL_TARGET).iterdir():
            shutil.move(figure, out_dir / figure.name)


def _rollup_filesystem(rollup: Path):
    """``fsspec`` serving only the rollup object, from the frozen gzip."""
    key = constant(MMLU_LOADER, "ROLLUP")

    class RollupFilesystem:
        @contextmanager
        def open(self, path: str, mode: str = "r"):
            if path != key or mode != "r":
                raise FileNotFoundError(path)
            with gzip.open(rollup, "rt", newline="") as fh:
                yield fh

    return stub_module("fsspec", filesystem=lambda *_args, **_kwargs: RollupFilesystem())
