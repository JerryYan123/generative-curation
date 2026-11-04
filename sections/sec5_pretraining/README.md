# Section 5: pretraining comparison, Appendices F-H and J

Redraws the pretraining figures and the AdamH table from frozen evaluation results, with the Marin plotting
scripts that drew the paper's files (vendored byte for byte in `src/generative_curation/pretraining/vendored/`).
The filtering-vs-extraction appendix has its own section, `app_filter_vs_extraction`.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:main-results` | `gencur figure fig:main-results --check` | byte | `olmo-bpb`, `olmix-resolve` / `train-grid`, `olmix-swarm`, `olmix-fit`, corpus families, `seed-spotcheck` |
| `fig:domain-comparison-1b` | `gencur figure fig:domain-comparison-1b --check` | stream | `mmlu` / `train-domain-grid` |
| `fig:main-results-uncheatable` | `gencur figure fig:main-results-uncheatable --check` | byte | snapshot `sec5_wandb` / `train-grid` |
| `fig:domain-comparison-157` | `gencur figure fig:domain-comparison-157 --check` | stream | `mmlu` / `train-domain-grid` |
| `fig:single_spec` | `gencur figure fig:single_spec --check` | byte | snapshot `sec5_paper_snapshot`, or `olmo-bpb` / `train-grid` and corpus families |
| `tab:adamh-formulas` | `gencur table tab:adamh-formulas --check` | values | none (configuration constants) |

`gencur verify --section sec5_pretraining --offline` checks all six; `gencur claims --section sec5_pretraining
--offline` checks the section's 25 claims.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `fig_main_results_nov3/olmix51_records_2026-11-03.json`
(`fig:main-results`); `mmlu/rollup_asof_2026-11-02T0256Z.csv.gz` and `mmlu/rollup_asof_2026-09-26T1050Z.csv.gz`
(the 1B and 157M bar figures); `paper_snapshot/wandb/uncheatable_cache_asof_2026-09-25T082305Z.json`
(`fig:main-results-uncheatable`); `paper_snapshot/olmo_bpb_results/` and `paper_snapshot/run_summaries/` as of
2026-09-26T09:59:54Z (`fig:single_spec`). `tab:adamh-formulas` reads the as-run `completed_adamh.py`.

- The two bar figures are pdfcrop wrappers. Their drawing is checked stream for stream; the wrapper is rebuilt
  only where pdfcrop 1.40 and Ghostscript 9.55.0 are installed (`gencur env check`).
- `cache/wandb/uncheatable_cache_2026-11-02.json` is a later W&B snapshot. It renders the 2026-11-02 refresh of
  `fig:main-results-uncheatable` (`figures.py:main_results_uncheatable_refreshed`), which the paper does not print.

"Snapshot" names a `tools/snapshot` family (maintainers); other names are bridge families
(`sections/*/configs/<family>.yaml`). Commands and compute: [recompute.md](recompute.md).
