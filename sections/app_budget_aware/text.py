# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Budget-aware appendix equations ``eq:full-law``, ``eq:deff-sat`` and ``eq:deff``, shipped as printed.

The law the equations state is the as-paper script's ``_predict_optionB``, which ``tab:scaling-fit-params``
and ``fig:winner_regions`` evaluate.
"""

import shutil
from pathlib import Path

REFERENCE = Path(__file__).parent / "cache" / "reference"


def full_law(out_dir: Path) -> None:
    _copy("eq-full-law.tex", out_dir)


def deff_sat(out_dir: Path) -> None:
    _copy("eq-deff-sat.tex", out_dir)


def deff(out_dir: Path) -> None:
    _copy("eq-deff.tex", out_dir)


def _copy(name: str, out_dir: Path) -> None:
    shutil.copyfile(REFERENCE / name, out_dir / name)
