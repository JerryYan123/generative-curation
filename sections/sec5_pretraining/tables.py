# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Appendix table ``tab:adamh-formulas``: the AdamH recipe, read from the as-run ``completed_adamh.py``."""

from pathlib import Path

from generative_curation.pretraining.adamh import recipe


def adamh_formulas(_out_dir: Path) -> dict[str, float]:
    return recipe()
