# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Budget-aware appendix table ``tab:scaling-fit-params``: the fitted Option-B law, its per-spec R² and RMSE.

The parameters are the frozen V3 fit; R² and RMSE are computed over the 299-run gold CSV with the as-paper
script's ``load_gold`` and ``_predict_optionB``, as its ``main`` logs them.
"""

from pathlib import Path

from generative_curation.scaling_law.option_b import fit_table

CACHE = Path(__file__).parent / "cache"
GOLD_CSV = CACHE / "fit" / "warc_scaling_streamlined.csv"
FIT_PARAMS = CACHE / "fit" / "fit_params_V3.json"


def scaling_fit_params(_out_dir: Path) -> dict[str, float]:
    return fit_table(GOLD_CSV, FIT_PARAMS)
