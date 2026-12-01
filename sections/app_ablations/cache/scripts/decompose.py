"""Path decompositions on cells shared by all three corpora (the split adds exactly by construction)."""
import json
import sys
from collections import defaultdict

import numpy as np

SUF = "_mix_olmixexact_lambda0p01"
rows = json.load(open(sys.argv[1])); metric = sys.argv[2]
cell = defaultdict(dict)
for r in rows:
    if metric in r["bpb"] and r["hidden_dim"] in (512, 1536, 2432):
        cell[(r["hidden_dim"], r["budget"])][r["method"].removesuffix(SUF)] = r["bpb"][metric]
R, U, C, F, L = "resiliparse_10k", "lpv11_fastpipe_v2_upstreamrs_10k", "lpv11_fastpipe_v2_10k", "lpv11_forkrs_10k", "lpv11_10k"
for name, (a, mid, b) in {"GC-LLM -> (LLM filt + fork) -> GC-Cascade": (L, F, C),
                          "Resiliparse -> (cascade + Resiliparse) -> GC-Cascade": (R, U, C)}.items():
    print(f"== {metric}: {name}")
    for d in (512, 1536, 2432, None):
        ks = [k for k, v in cell.items() if all(x in v for x in (a, mid, b)) and (d is None or k[0] == d)]
        s1 = np.array([cell[k][a] - cell[k][mid] for k in ks]); s2 = np.array([cell[k][mid] - cell[k][b] for k in ks])
        print(f"  {('d'+str(d)) if d else 'all':6s} n={len(ks):2d} step1={s1.mean():+.4f} step2={s2.mean():+.4f} total={(s1+s2).mean():+.4f} "
              f"share1={s1.mean()/(s1+s2).mean():.2f}")
