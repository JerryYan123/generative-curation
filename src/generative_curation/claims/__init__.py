# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Shared helpers for the claim entries in ``sections/<section>/claims.py``.

A claim entry takes no arguments and returns ``{printed key: value}``; ``gencur claims`` prints each value under
the cell's rounding rule and compares it with the paper's text. Two conventions recur across the sections:

* A word the text uses as a quantity ("all budgets", "every domain", "five datasets", "eight models") is a
  count: the printed text is the count the word asserts, the entry returns the count the data give.
* A comparison word without a count ("matches", "lower than") is a predicate cell printed ``1``; the entry
  returns 1 when the data satisfy it and 0 otherwise, and the claim's evidence names the test.
"""
