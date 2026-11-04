# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 6 metrics: extraction quality (ROUGE-5, target-content recall), self-repetition, and hallucination shares.

Tier 0 modules (``rouge``, ``extraction``, ``srs``, ``hallucination``) aggregate cached per-page statistics with
the standard library only. Tier 1 modules (``extraction_scoring``, ``srs_counts``, ``hallucination_merge``)
rebuild those statistics from text and judge runs with the as-paper code in ``vendored/``.
"""
