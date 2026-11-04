# Section 5: pretraining comparison and its appendices

Redraws the pretraining figures and the AdamH table from frozen evaluation results, with the Marin plotting
scripts that drew the paper's files (vendored byte for byte in `src/generative_curation/pretraining/vendored/`).
The filtering-vs-extraction appendix has its own section, `app_filter_vs_extraction`.

```bash
gencur verify --section sec5_pretraining --offline
```

| Artifact | Command | Level | Inputs (`cache/`) |
|---|---|---|---|
| `fig:main-results` | `gencur figure fig:main-results --check` | byte | `fig_main_results_nov3/olmix51_records_2026-11-03.json` |
| `fig:domain-comparison-1b` | `gencur figure fig:domain-comparison-1b --check` | stream | `mmlu/rollup_asof_2026-11-02T0256Z.csv.gz` |
| `fig:main-results-uncheatable` | `gencur figure fig:main-results-uncheatable --check` | byte | `paper_snapshot/wandb/uncheatable_cache_asof_2026-09-25T082305Z.json` |
| `fig:domain-comparison-157` | `gencur figure fig:domain-comparison-157 --check` | stream | `mmlu/rollup_asof_2026-09-26T1050Z.csv.gz` |
| `fig:single_spec` | `gencur figure fig:single_spec --check` | byte | `paper_snapshot/olmo_bpb_results/`, `paper_snapshot/run_summaries/` (as of 2026-09-26T09:59:54Z) |
| `tab:adamh-formulas` | `gencur table tab:adamh-formulas --check` | values | the as-run `completed_adamh.py` |

- The two bar figures are pdfcrop wrappers. Their drawing is checked stream for stream; the wrapper is rebuilt
  only where pdfcrop 1.40 and Ghostscript 9.55.0 are installed (`gencur env check`).
- `cache/wandb/uncheatable_cache_2026-11-02.json` is a later W&B snapshot. It renders the 2026-11-02 refresh of
  `fig:main-results-uncheatable` (`figures.py:main_results_uncheatable_refreshed`), which the paper does not print.

Tier 1 and 2: [recompute.md](recompute.md).
