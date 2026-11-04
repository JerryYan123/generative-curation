# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the as-run training child (run_curation_train_standalone) unmodified, with its outputs under ROOT.

Runs inside the pinned Marin checkout (it is passed to ``python -c``).

The child derives its checkpoint dir from region_tracker.resolve_checkpoint_prefix (the region's bucket
root); this wrapper returns ROOT instead, so checkpoints, the DONE marker, and the HF export land under it.
argv: ROOT then the child's own arguments.
"""

import sys

from experiments.scaling_law_sweeps import region_tracker, run_curation_train_standalone

root = sys.argv[1]
region_tracker.resolve_checkpoint_prefix = lambda *args, **kwargs: root
run_curation_train_standalone.main(sys.argv[2:])
