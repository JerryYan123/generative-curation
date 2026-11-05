# Section 5: recomputing the inputs

`gencur recompute <id> --tier 1|2 --dry-run` prints each artifact's plan and its bridge families
(`configs/<family>.yaml`). TPU work runs on Iris from the pinned as-run Marin (`third_party/marin`,
`gencur/paper-asrun`); the snapshot rebuilds are small GCS and W&B reads (`tools/snapshot`, maintainers).

## Tier 1: intermediates to cache

| Input | How | Command | Compute |
|---|---|---|---|
| Olmix-51 records (`fig:main-results`) | olmo_bpb re-evaluation of each plotted checkpoint (`experiments/scaling_law_sweeps/olmo_bpb/run_olmo_bpb_eval.py`), then the as-run loader `plot_olmo_bpb_by_size_10k._load_records` dumped as records | family `olmo-bpb` | about 16 min per checkpoint on a v4-8; exact on the same TPU type |
| Olmix mixtures (each arm) | re-solve each mixture from its stored fit with the as-run solve, compared with the stored solve and the vendored mixture file the arm trained on | family `olmix-resolve` | a small CPU job per mixture |
| Paper snapshot (`fig:single_spec`) | GCS `metadata/olmo_bpb_results/*/results.json` with `timeCreated <= 2026-09-26T09:59:54Z` plus the run summaries; `pretraining.olmo_bpb.snapshot_records` applies the as-run rules | snapshot `sec5_paper_snapshot`; or family `olmo-bpb` | seconds of small reads |
| W&B Uncheatable snapshot (`fig:main-results-uncheatable`) | runs with `created_at` and summary `_timestamp <= 2026-09-25T08:23:05Z`, the script's `_pull_wandb` rule, lpv11 9e20-d1536 pinned to run `-h6f`, tokens joined from the run summaries | snapshot `sec5_wandb` (the 2026-11-02 refresh: `sec5_wandb_refresh_1102`) | seconds of W&B metadata |
| MMLU rollups (`fig:domain-comparison-*`) | `consolidate_model_evals` on the per-run `5shot/<run>/results.json`, then `pretraining.domain_bars.rollup_asof` at the render time (listing: `cache/mmlu/results_json_listing.tsv`) | snapshot `sec5_mmlu_rollup`; family `mmlu` re-runs the evaluations | CPU; the per-run files are about 228 MB each, so consolidate on Iris |

Uncheatable Eval was scored inside each training run, so there is no as-run evaluator to rerun on a checkpoint
(family `uncheatable`, archival); its Tier 1 is the W&B snapshot. The claims snapshot is rebuilt last, from the
files above, by the snapshot family `sec5_claims_snapshot`.

## Tier 2: from scratch

Retrain the main grid (8 arms x 25 cells: 157M x 11, 998M x 8, 2.9B x 6 budgets, plus the 998M 2e21 cells),
the MMLU domain arms and the Olmix swarms with `run_curation_train_standalone.py` and the AdamH recipe of
`tab:adamh-formulas`: about 6.7e22 FLOPs in all (main grid about 2.9e22, domain arms about 2.3e22, swarms about
1e22). Results are statistical (TPU nondeterminism and mixed TPU types).

| Step | Families |
|---|---|
| Corpora | `corpus-gc-llm`, `corpus-gc-cascade`, `corpus-baselines`, then `corpus-dedup`, `corpus-decon`, `corpus-tokenize`, and `grid-label` (`sections/sec6_analyses/configs/`) |
| Mixtures | `olmix-swarm`, then `olmix-fit` |
| Training | `train-grid` (then `olmo-bpb`), `train-domain-grid` (then `mmlu`) |
| Seed spot-check | `seed-spotcheck`, then `seed-spotcheck-eval` |

Several of these families carry a blocker, which the dry run prints. For example, the dedup drivers and
`grid-label` write the paper's own paths and need an output root first, the baseline pipelines fail at the pin on
fork modules that later diverged, and `olmix-fit` needs its objective flags checked per cell. The
cheapest spot check is a 157M arm at the lowest budgets: `seed-spotcheck` specifies DCLM, GC-LLM and GC-Cascade at
157M x {1e17, 3e17, 9e17} with seeds 0-3 on v4-8. It ran on 2026-11-05; its summary is
`cache/seed_spotcheck/seed_spotcheck_2026-11-05.json`, written by

```
python sections/sec5_pretraining/recompute.py seed-spotcheck --root ROOT --out FILE
```

where `ROOT` is the site's output root. Its 70 result files are kept in layer 2 [L2-090, L2-091], in the same
layout; the checkpoints stay under the run's temporary prefix and expire with it.
