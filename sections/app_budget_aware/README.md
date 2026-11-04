# Appendix: budget-aware specs

Redraws the 100-WARC comparison and the winner regions, and prints the fitted law, from the frozen run
summaries, gold CSV, fit and bootstrap, with the as-paper Marin scripts (`src/generative_curation/scaling_law/`).

```bash
gencur verify --section app_budget_aware --offline
```

| Artifact | Command | Level | Inputs (`cache/`) |
|---|---|---|---|
| `fig:scaling_pool_results` | `gencur figure fig:scaling_pool_results --check` | byte | `fig10/summaries_asof_2026-05-26T093310Z/` |
| `fig:winner_regions` | `gencur figure fig:winner_regions --check` | byte | `fit/warc_scaling_streamlined.csv`, `fit/fit_params_V3.json`, `fit/optionB_bootstrap_B100.npz` |
| `tab:scaling-fit-params` | `gencur table tab:scaling-fit-params --check` | values | `fit/warc_scaling_streamlined.csv`, `fit/fit_params_V3.json` |
| `eq:full-law`, `eq:deff-sat`, `eq:deff` | `gencur text eq:full-law --check` (and the others) | copy | `reference/eq-*.tex` |

The fit is loaded from its frozen parameters; refitting is Tier 1. Tier 1 and 2: [recompute.md](recompute.md).
