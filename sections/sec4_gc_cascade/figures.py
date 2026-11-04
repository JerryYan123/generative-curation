# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 4 figures: ``fig:cascade`` (keep/filter agreement F1 against relative throughput).

The as-paper script runs unmodified on the frozen planner series. It reads ``planner_series.json`` from its own
directory and writes its figures next to it, so it runs from a scratch copy; ``COST=pipeline`` and ``XBREAK=0``
select the variant the paper printed (end-to-end cost, extraction included; no broken x-axis).
"""

import shutil
import tempfile
from pathlib import Path

from generative_curation.provenance import run_script

HERE = Path(__file__).parent
SCRIPT = HERE / "vendored" / "gc_cascade_f1_vs_throughput.py"
SERIES = HERE / "cache" / "planner" / "planner_series.json"
PAPER_VARIANT = {"COST": "pipeline", "XBREAK": "0"}
CASCADE_OUTPUTS = ("gc_cascade_f1_vs_throughput_pipeline.pdf", "gc_cascade_f1_vs_throughput_pipeline.png")


def cascade(out_dir: Path) -> None:
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        shutil.copyfile(SCRIPT, work / SCRIPT.name)
        shutil.copyfile(SERIES, work / SERIES.name)
        run_script(work / SCRIPT.name, env=PAPER_VARIANT)
        for name in CASCADE_OUTPUTS:
            shutil.move(work / name, out_dir / name)
