# Appendix: domain-specific continued pretraining

Reproduces `tab:domain_specific` (continued pretraining of Qwen3 0.6B, 8B and 14B base models on GC-LLM and on
Resiliparse data, for code, math and medicine) and ships the three domain specs the study used, which the paper
does not print.

| Artifact | Command | Checked at |
|---|---|---|
| `tab:domain_specific` | `gencur table tab:domain_specific --check` | values: 26 of 27 scores and gains and all 6 token counts computed; the 14B Math GC-LLM gain is carried as data |
| `specs:domain_specific` | `gencur text specs:domain_specific --check` | copy; the texts are in `specs/` |

All at once: `gencur verify --section app_domain_cpt --offline`.

**Inputs.** `cache/tab9/` (`cache/MANIFEST.tsv`): the May run summaries (`may_summaries/`) and the evaluation
results they point to (`may_results/`), the earlier Ray-era evaluation results (`ray_era/`), and the 14B
HumanEval base samples (`humaneval/`). The entry runs the as-run table builder
(`vendored/build_domain_specific_table.py`) on the May files and reads the 0.6B and 14B Code and Math cells from
the run directories pinned in `tables.py`. It also writes `domain_specific_cells.csv`: every cell with its runs,
raw scores, gain convention and sources. The specs are string constants of the vendored experiment files.

Recomputing from GCS or from scratch: [recompute.md](recompute.md).
