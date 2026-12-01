# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1/2 recompute families as Iris job specs.

A family is one as-run Marin entry point plus the cells it runs over, declared in
``sections/<section>/configs/<family>.yaml`` (schema: :mod:`generative_curation.bridge.families`). Each
family names the as-run Marin tree it runs (``marin``): ``paper-asrun`` (``third_party/marin``, the paper's
original runs) or ``rerun-asrun-20261201`` (``third_party/marin-rerun``, the c075 corpora, the reproduced
baselines and their runs). Jobs are submitted from that checkout with today's ``iris`` CLI, so the bundle is the
pinned tree. Pins, regions, buckets, the W&B entity and the output root come from the site file (``site.yaml``
here by default). ``gencur recompute ID --tier N
--dry-run`` prints every job of every family that recomputes ID at tier N.
"""
