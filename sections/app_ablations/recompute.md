# Data curation ablations: recomputing the inputs

`gencur recompute fig:filter-ablation --tier 1|2 --dry-run` prints the registry's plan and the bridge families
(`configs/`, and Section 5's), all at the `paper-asrun` Marin pin.

## Tier 1

1. Re-evaluate the plotted checkpoints with olmo_bpb (TPU, about 16 min per checkpoint on a v4-8): 26 Resiliparse,
   25 GC-Cascade, 26 GC-LLM and 23 LLM Filter + Cascade Extractor runs at 157M, 998M and 2.9B parameters.
   Families `olmo-bpb` (Resiliparse, GC-Cascade and GC-LLM, `sections/sec5_pretraining/configs/`) and
   `fx-olmo-bpb` (LLM Filter + Cascade Extractor).
2. Re-dump the records with `cache/scripts/dump_records.py` (the as-run loader over every region).
3. Redraw both figures with `vendored/plot_split.py RECORDS OUT_DIR`. `cache/scripts/analyze.py` prints the
   matched-cell averages the appendix cites (LLM filter to cascade filter, LLM extraction to our fork) at 4 decimals.

The records were frozen while two LLM Filter + Cascade Extractor evaluations (3e20 FLOPs at 157M and 998M) had not
landed; re-evaluating would add those cells.

## Tier 2

Rebuild the LLM Filter + Cascade Extractor corpus: refetch each document GC-LLM keeps after deduplication from
Common Crawl by WARC record ID, extract it with the fork, drop pages under 50 characters, keep GC-LLM's labels and
Olmix weights, tokenize; then retrain the arm on the 157M/998M/2.9B grid (about 3e21 FLOPs). The other three arms
are Section 5's old-dedup grid cells. Training is statistical.

| Step | Family | Runner |
|---|---|---|
| Re-extracted corpus | `fx-corpora` | archival: the generators are frozen in `cache/scripts/`, not in the Marin tree |
| LLM Filter + Cascade Extractor arm | `fx-train` (23 cells), then `fx-olmo-bpb` | Iris |
| No Filter, Cascade Filter, LLM Extractor arms | `train-grid` cells, then `olmo-bpb` | Iris |
| Their corpora | `corpus-baselines` (Resiliparse extraction), `corpus-gc-cascade`, `corpus-gc-llm`, `corpus-dedup`, `corpus-decon`, `corpus-tokenize`; grid stores `grid-label` | Iris, with the blockers each prints |
