# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 3 appendix figure ``fig:gc-llm-harness``: the GC-LLM harness diagram.

A hand-made Keynote illustration; nothing in it is computed, so it ships as exported.
"""

import shutil
from pathlib import Path

HARNESS = Path(__file__).parent / "cache" / "assets" / "GC-LLM-Harness.pdf"


def gc_llm_harness(out_dir: Path) -> None:
    shutil.copyfile(HARNESS, out_dir / HARNESS.name)
