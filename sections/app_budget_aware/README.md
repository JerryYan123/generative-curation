# Appendix L: budget-aware specs

Redraws the 100-WARC comparison and the winner regions, and prints the fitted law, from the frozen run
summaries, gold CSV, fit and bootstrap, with the as-paper Marin scripts (`src/generative_curation/scaling_law/`).

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:scaling_pool_results` | `gencur figure fig:scaling_pool_results --check` | byte | snapshot `appk_fig10` / `train-warc-scaling` |
| `fig:winner_regions` | `gencur figure fig:winner_regions --check` | byte | `recompute.py refit`, `bootstrap-*` / `train-warc-scaling` |
| `tab:scaling-fit-params` | `gencur table tab:scaling-fit-params --check` | values | `recompute.py refit` / `train-warc-scaling` |
| `eq:full-law`, `eq:deff-sat`, `eq:deff` | `gencur text eq:full-law --check` (and the others) | copy | none / none |

`gencur verify --section app_budget_aware --offline` checks all six; `gencur claims --section app_budget_aware
--offline` checks the appendix's 4 claims.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `fig10/summaries_asof_2026-05-26T093310Z/` (the 100-WARC
runs), `fit/warc_scaling_streamlined.csv` (the gold CSV), `fit/fit_params_V3.json` (the fit),
`fit/optionB_bootstrap_B100.npz` (the bootstrap) and `reference/eq-*.tex`. The fit is loaded from its frozen
parameters; refitting is Tier 1, bit-exact on macOS arm64 only.

"Snapshot" names a `tools/snapshot` family (maintainers), `recompute.py X` a subcommand of this section's
`recompute.py`, and `train-warc-scaling` a bridge family (`configs/train-warc-scaling.yaml`). Commands and
compute: [recompute.md](recompute.md).
