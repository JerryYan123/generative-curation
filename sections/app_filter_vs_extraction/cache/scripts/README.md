# Filter vs. extraction ablation (paper Appendix I)

Inputs frozen 2026-11-03 for `appendix/filter_vs_extraction.tex`.

- `olmix51_records_2026-11-03.json`: every olmixexact olmix51 bpb record, from `dump_records.py` (GCS scan of `metadata/olmo_bpb_results`).
- `uncheatable_records_2026-11-02_clean.json`: W&B Uncheatable macro bpb (`scratch/plots/olmo_bpb_10k/paper/wandb_uncheatable_olmixexact_cache.json`, 2026-11-02), minus the diverged GC-Cascade cell `2e+19-d512-L6-B128`.

Arms: `resiliparse_10k` (no filter + Resiliparse), `lpv11_fastpipe_v2_upstreamrs_10k` (cascade + Resiliparse), `lpv11_fastpipe_v2_10k` (GC-Cascade), `lpv11_forkrs_10k` (LLM filter + fork), `lpv11_10k` (GC-LLM), all `_mix_olmixexact_lambda0p01`.

## Reproduce

From the marin repo root:

```bash
# Table 10 + prose stats (paper sizes only)
.venv/bin/python -I scratch/filter_extract_ablation/analyze.py scratch/filter_extract_ablation/olmix51_records_2026-11-03.json olmix51_bpb 512,1536,2432
.venv/bin/python -I scratch/filter_extract_ablation/analyze.py scratch/filter_extract_ablation/uncheatable_records_2026-11-02_clean.json uncheatable_macro_bpb 512,1536,2432
# Path decomposition on shared cells (1% / 70% / 88%)
.venv/bin/python -I scratch/filter_extract_ablation/decompose.py scratch/filter_extract_ablation/olmix51_records_2026-11-03.json olmix51_bpb
# Figure 9
S=_mix_olmixexact_lambda0p01 R=resiliparse_10k$S U=lpv11_fastpipe_v2_upstreamrs_10k$S C=lpv11_fastpipe_v2_10k$S F=lpv11_forkrs_10k$S L=lpv11_10k$S
uv run python scratch/filter_extract_ablation/plot_from_snapshot.py scratch/filter_extract_ablation/olmix51_records_2026-11-03.json \
  --output-dir scratch/filter_extract_ablation --suffix _filter_extract_ablation --dims 512 1536 2432 \
  --methods $R $C $U $F $L \
  --relabel "$R=Resiliparse (no filter)" "$U=Cascade filter + Resiliparse" "$C=GC-Cascade (cascade filter + our fork)" "$F=LLM filter + our fork" "$L=GC-LLM (LLM filter + LLM extraction)" \
  --recolor "$U=#006d2c" "$F=#74c476" --linestyle "$R=:" "$U=:" "$C=-" "$F=-" "$L=--" \
  --marker "$R=v" "$U=v" "$C=o" "$F=o" "$L=s" --legend-ncol 2 --legend-size 20 --fig-height 6.4
```

## Open gap

These cells finished training (`completed_at` set) but have no olmix51 eval, so the Olmix rows use fewer cells. Uncheatable already covers them.

- cascade + Resiliparse: `3e+20-d512`, `{2e+20,3e+20,9e+20}-d1536`, `{2e+20,3e+20,9e+20}-d2432` (plus three d1024 cells outside the paper's sizes)
- LLM filter + fork: `3e+20-d512`, `3e+20-d1536`

After the evals land, re-run `dump_records.py`, then the commands above, and update the Olmix numbers in the appendix.
