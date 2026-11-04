# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""157M models on data curated from 100 WARCs with five strategies (``fig:scaling_pool_results``).

The as-paper ``plot_warc_scaling_method_comparison.py`` (Marin 84077cbfd2) runs unmodified on the frozen run
summaries. It imports three helpers from ``plot_curation_isoflop``, a module that also pulls in Marin's
scaling-law stack; the stand-in executes the helpers' own source lines (74-230 of that file at Marin
d3ebceb6bc, vendored byte for byte) under the module's ``from __future__ import annotations``.
"""

import __future__

import json
import logging
import types
from pathlib import Path

from generative_curation.pretraining.asrun import SWEEPS, marin_modules
from generative_curation.provenance import run_script, stub_module

VENDORED = Path(__file__).parent / "vendored"
SCRIPT = VENDORED / "84077cbfd2" / "plot_warc_scaling_method_comparison.py"
HELPERS = VENDORED / "d3ebceb6bc" / "plot_curation_isoflop_lines_74_230.py"
HELPERS_MODULE = f"{SWEEPS}.plot_curation_isoflop"
# The paper's command line (2026-05-26 02:33:10 PDT); background shading is the script's default.
PAPER_ARGS = ("--n-warcs", "100", "--hidden-size", "512")


def render_scaling_pool(summaries: Path, out_dir: Path) -> None:
    argv = [*PAPER_ARGS, "--results-prefix", str(summaries), "--output-dir", str(out_dir)]
    with marin_modules([_helpers()]):
        run_script(SCRIPT, argv)


def _helpers() -> types.ModuleType:
    # The names the excerpt uses from the module's own imports (fsspec only serves gs:// prefixes).
    module = stub_module(
        HELPERS_MODULE, json=json, logging=logging, Path=Path, logger=logging.getLogger(HELPERS_MODULE)
    )
    code = compile(
        HELPERS.read_text(), str(HELPERS), "exec", flags=__future__.annotations.compiler_flag, dont_inherit=True
    )
    exec(code, module.__dict__)
    return module
