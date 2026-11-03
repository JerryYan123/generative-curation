# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fig:scaling_pool_results fixture: the as-paper WARC-scaling comparison, unmodified, on its 38 run summaries.

The script imports three helpers from ``plot_curation_isoflop``, a module that also pulls in Marin's
scaling-law stack. The stand-in executes the helpers' own source lines (74-230 of that file at Marin
d3ebceb6bc, vendored byte for byte) under the module's ``from __future__ import annotations``. The
summaries are the render-time snapshot, trimmed to the fields the script reads.
"""

import __future__

import json
import logging
import types
from pathlib import Path

from generative_curation.provenance import run_script, stub_module

HERE = Path(__file__).parent
SCRIPT = HERE / "vendored" / "plot_warc_scaling_method_comparison.py"
HELPERS = HERE / "vendored" / "plot_curation_isoflop_lines_74_230.py"
SUMMARIES = HERE / "summaries"
HELPERS_MODULE = "experiments.scaling_law_sweeps.plot_curation_isoflop"
# The paper's command line (2026-05-26 02:33:10 PDT); background shading is the script's default.
ARGV = ("--n-warcs", "100", "--hidden-size", "512")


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


def render(out_dir: Path) -> None:
    argv = [*ARGV, "--results-prefix", str(SUMMARIES), "--output-dir", str(out_dir)]
    run_script(SCRIPT, argv, stubs={HELPERS_MODULE: _helpers()})
