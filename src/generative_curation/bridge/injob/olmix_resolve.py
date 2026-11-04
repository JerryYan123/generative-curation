# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Re-solve one stored Olmix fit with the as-run solver and compare with the stored and vendored mixtures.

Runs inside the pinned Marin checkout (it is passed to ``python -c``) and writes a JSON report.

argv: SOLVE_JSON MANIFEST_JSON VENDORED_JSON OUT_JSON (gs:// or local paths)
"""

import json
import sys

import fsspec
import numpy as np
from experiments.data_mixing.olmix_fit import solve_with_natural_reinsertion
from experiments.data_mixing.olmix_plan import read_manifest

solve_path, manifest_path, vendored_path, out_path = sys.argv[1:5]
with fsspec.open(solve_path, "rt") as f:
    solve = json.load(f)
manifest = read_manifest(manifest_path)
with open(vendored_path) as f:
    vendored = json.load(f)

domains = list(manifest.domains)
tasks = solve["tasks"]
live_set = set(solve["interaction_matrix"][tasks[0]])
live = [i for i, d in enumerate(domains) if d in live_set]
assert sorted(domains[i] for i in range(len(domains)) if i not in set(live)) == sorted(solve["dead_domains"])
params = np.array([[solve["log_c"][t], *(solve["interaction_matrix"][t][domains[i]] for i in live)] for t in tasks])
tokens = np.array([manifest.tokens[d] for d in domains], dtype=float)
natural = tokens / tokens.sum()
result = solve_with_natural_reinsertion(
    params=params,
    domains=domains,
    live=live,
    tokens=tokens,
    natural=natural,
    requested_tokens=solve["requested_tokens"],
    repetition_factor=solve["repetition_factor"],
    kl_reg=solve["kl_reg"],
)
mix = dict(zip(domains, result["mixture"].tolist(), strict=True))
stored = solve["mixture"]
weights = vendored["weights"]
report = {
    "solve": solve_path,
    "vendored": vendored_path,
    "n_domains": len(domains),
    "n_live": len(live),
    "n_tasks": len(tasks),
    "max_abs_diff_vs_stored_solve": max(abs(mix[d] - stored[d]) for d in domains),
    "max_abs_diff_vs_vendored": max(abs(mix[d] - weights[d]) for d in domains),
    "max_abs_diff_stored_vs_vendored": max(abs(stored[d] - weights[d]) for d in domains),
    "natural_max_abs_diff_vs_stored": max(abs(natural[i] - solve["natural"][d]) for i, d in enumerate(domains)),
    "objective_loss_term": [result["objective_loss_term"], solve["objective_loss_term"]],
    "objective_kl_term": [result["objective_kl_term"], solve["objective_kl_term"]],
    "mixture": mix,
}
with fsspec.open(out_path, "wt") as f:
    json.dump(report, f, indent=1, sort_keys=True)
print(json.dumps({k: v for k, v in report.items() if k != "mixture"}, indent=1))
