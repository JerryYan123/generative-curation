# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fig:cascade fixture: the as-paper cascade trade-off script, unmodified, on its cached planner series.

The script reads ``planner_series.json`` from its own directory and writes its figures next to it, so it
runs from a scratch copy. ``COST=pipeline`` and ``XBREAK=0`` select the variant the paper printed.
"""

import shutil
import tempfile
from pathlib import Path

from generative_curation.provenance import run_script

HERE = Path(__file__).parent
SCRIPT = HERE / "vendored" / "gc_cascade_f1_vs_throughput.py"
SERIES = HERE / "planner_series.json"
VARIANT = {"COST": "pipeline", "XBREAK": "0"}
OUTPUTS = ("gc_cascade_f1_vs_throughput_pipeline.pdf", "gc_cascade_f1_vs_throughput_pipeline.png")


def render(out_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        shutil.copyfile(SCRIPT, work / SCRIPT.name)
        shutil.copyfile(SERIES, work / SERIES.name)
        run_script(work / SCRIPT.name, env=VARIANT)
        for name in OUTPUTS:
            shutil.move(work / name, out_dir / name)
