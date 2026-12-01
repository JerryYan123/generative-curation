# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Appendix table ``tab:alt-baseline-tokens``: each released dataset filtered to the pool against its reproduction.

The arm pairs are ``alt_baselines.py``'s own (``RELEASED``, ``CURRENT``, ``COUNTERPART``), and each token count is
the corpus's pool size in the rerun's curation plan (``_D_OBS_DEFAULTS``, read from each cache's
``train/.stats.json``), as the driver's "tokens on the pool" report prints them; Kept is their ratio. The caption's
synthetic counts are the released slice's ``kind=synthetic`` Llama 3 content tokens (``nemotron_token_dist``'s
``tokens_tenk.json``) and the reproduction's organic+synthetic pool size minus its organic-only one.
"""

import json
from pathlib import Path

from generative_curation.natural_alt.rerun import ALT_DRIVER, VENDORED, pool_tokens, static_constant
from generative_curation.pretraining.asrun import constant

CACHE = Path(__file__).parent / "cache"
ALT = VENDORED / ALT_DRIVER
# Released arm label of alt_baselines.py -> the table row's key.
ROWS = {
    "DCLM-baseline": "dclm",
    "Nemotron-CC": "nemotron_cc",
    "FineWeb": "fineweb",
    "FineWeb-Edu": "fineweb_edu",
    "Atlantic-CC": "atlantic_cc",
}
NEMOTRON_TALLY = CACHE / "nemotron" / "tokens_tenk.json"
SYNTHETIC_KIND = "|synthetic"
NEMOTRON_ORGANIC, NEMOTRON_FULL = "nemotron_repro_org_10k", "nemotron_repro_full_10k"
BILLION = 1e9


def alt_baseline_tokens(_out_dir: Path) -> dict[str, float]:
    released_arms = static_constant(ALT, "RELEASED", "SFX")
    current_arms = static_constant(ALT, "CURRENT", "SFX")
    counterpart = constant(ALT, "COUNTERPART")
    tokens = pool_tokens()
    values = {}
    for label, key in ROWS.items():
        released = tokens[released_arms[label][0]]
        reproduced = tokens[current_arms[counterpart[label]][0]]
        values[f"{key}.released"] = released / BILLION
        values[f"{key}.reproduced"] = reproduced / BILLION
        values[f"{key}.kept"] = 100 * released / reproduced
    by_kind = json.loads(NEMOTRON_TALLY.read_text())["by_quality_kind_tokens"]
    synthetic = sum(n for kind, n in by_kind.items() if kind.endswith(SYNTHETIC_KIND))
    values["nemotron_cc.synthetic_released"] = synthetic / BILLION
    values["nemotron_cc.synthetic_reproduced"] = (tokens[NEMOTRON_FULL] - tokens[NEMOTRON_ORGANIC]) / BILLION
    return values
