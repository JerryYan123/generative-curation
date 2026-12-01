# Appendix L: alternative baseline reproduction

Redraws the three figures with the released baselines filtered to the pool, and recomputes the token table, from the
numbers each was drawn from, with the c075 rerun's as-run code (Marin `54891ca34f`, vendored byte for byte in
`src/generative_curation/natural_alt/vendored/rerun_20261201/`).

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `tab:alt-baseline-tokens` | `gencur table tab:alt-baseline-tokens --check` | values: 17 cells | each cache's `train/.stats.json`, `nemotron_token_dist.py` / corpus builds |
| `fig:alt-baselines-olmix` | `gencur figure fig:alt-baselines-olmix --check` | byte | the as-run loader on GCS as of the render, or `olmo-bpb` / `train-grid` (released DCLM and Nemotron-CC arms), `alt-train-released`, `alt-eval-released` |
| `fig:alt-baselines-uncheatable` | `gencur figure fig:alt-baselines-uncheatable --check` | byte | training completion records, or `alt-uncheatable` / `train-grid` (released DCLM and Nemotron-CC arms), `alt-train-released` |
| `fig:alt-baselines-natural` | `gencur figure fig:alt-baselines-natural --check` | byte | the drivers' `--refresh` snapshots, or olmo_bpb / `alt-train-released`, `train-natural-rerun` |

`gencur verify --section app_alt_baselines --offline` checks all four.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`):

- `olmix_records/`: the olmo_bpb records `plot_olmixexact_bpb_by_size` loaded at 2026-11-30 15:54:45Z (the as-run
  loader on GCS with later objects hidden; `alt_olmix51_gcs_listing.tsv` lists every object read).
- `olmo_bpb_10k_paper/`: the Uncheatable Eval records `plot_fig11_rerun.py` cached for the five arms.
- `alt_baselines/`: `alt_baselines.py`'s snapshots of the released arms. The natural figure also reads
  `sections/app_natural_mix/cache/natural_mix_rerun/`.
- `nemotron/tokens_tenk.json`: Llama 3 tokens per quality and kind of the released Nemotron-CC slice (the caption's
  synthetic count).

The table's other counts are each corpus's pool size in the rerun's `curation_plan.py`, paired as `alt_baselines.py`
pairs them. Before drawing the natural figure the driver prints the comparisons the appendix text reports; the render
keeps them as `alt_baselines_report.txt`, next to the rows it plots (`alt_baselines_natural_olmix51_merged.csv`).
The renders carry the names the paper gave the copies.

Tier 2 names are bridge families (`sections/*/configs/<family>.yaml`).
