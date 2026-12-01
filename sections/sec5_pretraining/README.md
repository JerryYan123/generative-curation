# Section 5: pretraining comparison, Appendices F-H and J

Redraws the pretraining figures and the AdamH table from frozen evaluation results, with the Marin plotting
scripts that drew the paper's files (vendored byte for byte in `src/generative_curation/pretraining/vendored/`).
The five figures show the c075 rerun: the DCLM and Nemotron-CC (full and organic) reproductions on the same
10,364 WARCs, and the Resiliparse, GC-LLM and GC-Cascade corpora with the shipped c075 dedup. They were drawn by
the as-run scripts of Marin `54891ca34f` (`vendored/rerun_20261201/`) between 2026-11-28 and 2026-11-30.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:main-results` | `gencur figure fig:main-results --check` | byte | `olmo-bpb`, `olmix-resolve` / `train-grid`, `olmix-swarm`, `olmix-fit`, corpus families, `seed-spotcheck` |
| `fig:domain-comparison-1b` | `gencur figure fig:domain-comparison-1b --check` | stream | `mmlu-rerun` (and `mmlu` for FineWeb-Edu natural) / `train-domain-grid-rerun` |
| `fig:main-results-uncheatable` | `gencur figure fig:main-results-uncheatable --check` | byte | completion-record reads / `train-grid` |
| `fig:domain-comparison-157` | `gencur figure fig:domain-comparison-157 --check` | stream | `mmlu-rerun` (and `mmlu` for FineWeb-Edu natural) / `train-domain-grid-rerun` |
| `fig:single_spec` | `gencur figure fig:single_spec --check` | byte | `olmo-bpb` / `train-grid` and corpus families |
| `tab:adamh-formulas` | `gencur table tab:adamh-formulas --check` | values | none (configuration constants) |

`gencur verify --section sec5_pretraining --offline` checks all six; `gencur claims --section sec5_pretraining
--offline` checks the section's claims.

**Inputs** (`cache/rerun_dec1/`, pinned in `cache/MANIFEST.tsv`):

- `olmix51_records_asof_2026-11-28T051329Z.json` (`fig:main-results`) and
  `olmix51_records_asof_2026-11-30T154939Z.json` (`fig:single_spec`): the rows the as-run olmo_bpb loader returned
  at each render, rebuilt by running it on the GCS `results.json` files and run summaries listed in
  `olmo_bpb_gcs_listing.tsv`. Every listed object was created before the first render.
- `uncheatable_gcs_records_rerun_rerun_final.json` (`fig:main-results-uncheatable`): the points the render itself
  wrote and plotted, the final-step Uncheatable macro BPB and tokens of each run's completion record.
- `mmlu_rollup_asof_2026-11-30T155738Z.csv.gz` (both bar figures): the rows of the rerun's MMLU arms and the
  FineWeb-Edu natural runs in the rollup generation that was live at the render (written 2026-11-28 04:16Z).

`tab:adamh-formulas` reads the as-run `completed_adamh.py`.

- The two bar figures are pdfcrop wrappers. Their drawing is checked stream for stream; the wrapper is rebuilt
  only where pdfcrop 1.40 and Ghostscript 9.55.0 are installed (`gencur env check`). The rerun's wrapper draws
  each size twice; the paper prints the variant that takes the best over the budgets every arm has.
- The other cache directories (`fig_main_results_nov3/`, `paper_snapshot/`, `mmlu/`, `wandb/`) hold the inputs of
  the earlier revision, which the claims read.

"Snapshot" names a `tools/snapshot` family (maintainers); other names are bridge families
(`sections/*/configs/<family>.yaml`). Commands and compute: [recompute.md](recompute.md).
