"""Filter-vs-extraction ablation stats from the frozen olmix51 records snapshot."""
import json
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

SUF = "_mix_olmixexact_lambda0p01"
ARMS = {  # key: (filter, extractor)
    "resiliparse_10k": ("none", "upstream"),
    "lpv11_fastpipe_v2_upstreamrs_10k": ("cascade", "upstream"),
    "lpv11_fastpipe_v2_10k": ("cascade", "fork"),
    "lpv11_forkrs_10k": ("llm", "fork"),
    "lpv11_10k": ("llm", "llm"),
    "dclm_10k": ("dclm", "dclm"),
    "nemotron_full_10k": ("nemotron", "nemotron"),
}
SHORT = {"resiliparse_10k": "R", "lpv11_fastpipe_v2_upstreamrs_10k": "U", "lpv11_fastpipe_v2_10k": "C",
         "lpv11_forkrs_10k": "F", "lpv11_10k": "L", "dclm_10k": "D", "nemotron_full_10k": "N"}
metric = sys.argv[2] if len(sys.argv) > 2 else "olmix51_bpb"
dims_keep = None if len(sys.argv) <= 3 else {int(d) for d in sys.argv[3].split(",")}
rows = json.load(open(sys.argv[1]))
cell = defaultdict(dict)  # (dim, budget) -> arm -> (bpb, tokens)
params = {}
for r in rows:
    m = r["method"].removesuffix(SUF)
    if m not in ARMS or metric not in r["bpb"]:
        continue
    if dims_keep and r["hidden_dim"] not in dims_keep:
        continue
    cell[(r["hidden_dim"], r["budget"])][m] = (r["bpb"][metric], r["tokens"])
    params[r["hidden_dim"]] = r["total_params"]

dims = sorted({d for d, _ in cell})
print("metric", metric, "dims", dims, {d: f"{params[d]/1e6:.0f}M" for d in dims})
print("\n== cells per arm per dim ==")
for m in ARMS:
    print(f"{SHORT[m]} {m:36s}", {d: sum(1 for (dd, b), v in cell.items() if dd == d and m in v) for d in dims})

print("\n== best observed (min) per dim ==")
best = {}
for m in ARMS:
    out = []
    for d in dims:
        vals = [(v[m][0], b, v[m][1]) for (dd, b), v in cell.items() if dd == d and m in v]
        if vals:
            mn = min(vals)
            best[(m, d)] = mn[0]
            out.append(f"d{d}: {mn[0]:.4f} @{mn[1]} ({mn[2]/1e9:.1f}B tok, n={len(vals)})")
    print(f"{SHORT[m]} ", " | ".join(out))

def paired(a, b, label, by_dim=True):
    keys = sorted(k for k, v in cell.items() if a in v and b in v)
    if not keys:
        print(label, "no matched cells"); return
    da = np.array([cell[k][a][0] - cell[k][b][0] for k in keys])
    w = stats.wilcoxon(da) if len(da) > 5 else None
    t = stats.ttest_1samp(da, 0)
    print(f"\n{label}: {SHORT[a]}-{SHORT[b]} n={len(da)} mean={da.mean():+.4f} median={np.median(da):+.4f} sd={da.std(ddof=1):.4f} "
          f"{SHORT[b]} better {int((da > 0).sum())}/{len(da)}  wilcoxon p={w.pvalue if w else float('nan'):.2g} t p={t.pvalue:.2g}  "
          f"rel={np.mean([ (cell[k][a][0]-cell[k][b][0])/cell[k][a][0] for k in keys])*100:+.2f}%")
    if by_dim:
        for d in dims:
            dd = np.array([cell[k][a][0] - cell[k][b][0] for k in keys if k[0] == d])
            if len(dd):
                print(f"   d{d}: n={len(dd)} mean={dd.mean():+.4f} {SHORT[b]} better {int((dd>0).sum())}/{len(dd)}")
    ld = np.log([k[0] for k in keys]); lb = np.log([float(k[1]) for k in keys])
    print(f"   corr(delta, log width) r={stats.pearsonr(da, ld)[0]:+.3f} p={stats.pearsonr(da, ld)[1]:.2g}; "
          f"corr(delta, log budget) r={stats.pearsonr(da, lb)[0]:+.3f} p={stats.pearsonr(da, lb)[1]:.2g}")

R, U, C, F, L = "resiliparse_10k", "lpv11_fastpipe_v2_upstreamrs_10k", "lpv11_fastpipe_v2_10k", "lpv11_forkrs_10k", "lpv11_10k"
paired(R, U, "FILTER at all (upstream extr fixed): none vs cascade")
paired(R, C, "none+upstream vs cascade+fork")
paired(R, F, "none+upstream vs llm+fork")
paired(R, L, "none+upstream vs llm+llm")
paired(F, C, "FILTER choice (fork extr fixed): llm vs cascade")
paired(L, F, "EXTRACTION llm vs fork (llm filter fixed)")
paired(U, C, "EXTRACTOR upstream vs fork (cascade filter fixed)")
paired(L, C, "GC-LLM vs GC-Cascade (both)")
