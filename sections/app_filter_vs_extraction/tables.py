# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Appendix tables ``tab:fx-design`` (the five corpora) and ``tab:fx-contrasts`` (matched-cell contrasts).

``tab:fx-design`` ships as printed; its token counts are checked against the as-run curation plan.
``tab:fx-contrasts`` is computed from the frozen Olmix-51 and Uncheatable Eval records as the appendix's
``analyze.py`` computes it (``cache/scripts/analyze.py``), at full precision.
"""

import json
import shutil
from pathlib import Path

from generative_curation.pretraining.filter_extract import contrasts, corpus_tokens

CACHE = Path(__file__).parent / "cache"
DESIGN = CACHE / "reference" / "tab-fx-design.tex"
SUITES = {
    "olmix": (CACHE / "records" / "olmix51_records_2026-11-03.json", "olmix51_bpb"),
    "uncheatable": (CACHE / "records" / "uncheatable_records_2026-11-02_clean.json", "uncheatable_macro_bpb"),
}


def fx_design(out_dir: Path) -> dict[str, float]:
    shutil.copyfile(DESIGN, out_dir / DESIGN.name)
    return {f"tokens_B:{arm}": tokens for arm, tokens in corpus_tokens().items()}


def fx_contrasts(_out_dir: Path) -> dict[str, float]:
    values = {}
    for suite, (records, metric) in SUITES.items():
        for key, value in contrasts(json.loads(records.read_text()), metric).items():
            values[f"{suite}:{key}"] = value
    return values
