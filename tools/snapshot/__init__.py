# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Maintainer-only: rebuild the GCS- and W&B-derived files of the frozen bundle from the live stores.

Not part of the installed package and never run in CI: it needs Google application-default credentials and a
W&B key. Each family keeps only what existed at its cutoff (GCS ``timeCreated``, W&B ``created_at`` and summary
``_timestamp``), restricted to the paper's run names, applies the explicit overrides in ``patches.yaml``, and
writes the files under an output folder at their bundle paths. ``verify`` then compares them with the bundle.

    PYTHONPATH=src:. python -m tools.snapshot rebuild [--family F ...] --out DIR
    PYTHONPATH=src:. python -m tools.snapshot verify --out DIR
"""
