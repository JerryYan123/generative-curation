# Filtering vs. extraction: recomputing the inputs

## Tier 1

1. Evaluate the missing cells with olmo_bpb (TPU, about 16 min per checkpoint on a v4-8): cascade filter +
   Resiliparse at 3e20-d512 and 2e20/3e20/9e20 at d1536 and d2432; LLM filter + our fork at 3e20-d512/d1536.
2. Re-dump the records with `cache/scripts/dump_records.py` (the as-run loader over every region), and the
   Uncheatable records from a fresh W&B pull, dropping the diverged GC-Cascade cell 2e+19-d512-L6-B128.
3. Rerun `fig:fx-curves` and `tab:fx-contrasts` on them; `cache/scripts/analyze.py` and `decompose.py` print the
   same statistics at 4 decimals plus the Wilcoxon tests and path decompositions the prose cites.

## Tier 2

Rebuild the two new corpora: refetch each document's WARC record from Common Crawl by record ID and extract it
with upstream Resiliparse (GC-Cascade's 79.6M documents) or our fork (GC-LLM's 80.7M documents), drop pages under
50 characters, keep the parents' labels and Olmix weights, tokenize; then retrain both arms on the 157M/998M/2.9B
grid (about 6e21 FLOPs). Training is statistical.
