# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Claims of the introduction (and the abstract and conclusion) about Atlantic-CC's size.

Atlantic-CC's size is the token count of its tokenized cache (GC-Cascade with c075 dedup and decon v4 over the
8,582,115 WARCs of Common Crawl), as Marin's index of tokenized-cache statistics records it.
"""

import json
from pathlib import Path

HERE = Path(__file__).parent
TOKEN_INDEX = HERE / "cache" / "claims_dec1" / "tokenized_stats_index_20261102.json"
ATLANTIC_CC = "us-central2/lpv11_fastpipe_v2_1_fused_c075_decon_8582115warcs-046835b/train"
TRILLION = 1e12


def _atlantic_cc_t() -> float:
    return json.loads(TOKEN_INDEX.read_text())[ATLANTIC_CC] / TRILLION


def c06() -> dict[str, float]:
    return {"abstract_tokens_t": _atlantic_cc_t(), "intro_tokens_t": _atlantic_cc_t()}


def c46() -> dict[str, float]:
    return {"tokens_t": _atlantic_cc_t()}
