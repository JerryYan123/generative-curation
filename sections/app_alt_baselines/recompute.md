# Alternative baseline reproduction: recomputing the inputs

`gencur recompute <id> --tier 1|2 --dry-run` prints each artifact's plan and its bridge families. The released
baselines' runs (DCLM-baseline, Nemotron-CC, FineWeb, FineWeb-Edu, each released dataset filtered to the pool's
10,364 WARCs) ran from the `paper-asrun` Marin pin; Atlantic-CC (released) and the c075 arms ran from
`rerun-asrun-20261201`.

## Tier 1

| Input | Family | Notes |
|---|---|---|
| `tab:alt-baseline-tokens` | none (CPU) | each cache's `train/.stats.json`; `nemotron_token_dist.py` over the released Nemotron-CC slice |
| Olmix-51 records of `fig:alt-baselines-olmix` | `olmo-bpb` (released DCLM-baseline and Nemotron-CC arms, paper pin), `olmo-bpb-rerun` (c075 arms) | olmo_bpb re-evaluation of each plotted checkpoint, then the as-run loader |
| Uncheatable records of `fig:alt-baselines-uncheatable` | `alt-uncheatable` (archival) | the training completion records; scored inside each training run |
| Natural records of `fig:alt-baselines-natural` | `alt-olmo-bpb` (released naturals and FineWeb's and FineWeb-Edu's Olmix arms), `natural-olmo-bpb` (Atlantic-CC and the c075 arms) | olmo_bpb re-evaluation of each plotted checkpoint |

## Tier 2

| Step | Families |
|---|---|
| Released slices | `corpus-baselines` (DCLM-baseline, Nemotron-CC, FineWeb-Edu filtered to the pool, paper pin; it carries a blocker), `alt-corpus-atlantic` (Atlantic-CC (released) filtered to the pool, rerun pin) |
| Reproduced corpora (the table's other column) | `corpus-repro-dclm`, `corpus-repro-fineweb`, `corpus-repro-nemotron`, `corpus-gc-cascade-c075` (`sections/sec5_pretraining/configs/`) |
| Released Olmix arms | `train-grid` cells (DCLM-baseline, Nemotron-CC), `alt-train-released` (FineWeb, FineWeb-Edu), with their swarms and fits (`olmix-swarm`, `olmix-fit`); then `olmo-bpb` / `alt-eval-released` |
| Released natural arms | `alt-train-released` (DCLM-baseline, Nemotron-CC, FineWeb, FineWeb-Edu), `train-natural-rerun` (Atlantic-CC), then `alt-eval-released`, `train-eval-rerun` |

All training is statistical. The as-run planner gives the paper-pin cells exactly the arguments of the paper's runs
(the grid is frozen), so `alt-train-released` and `train-grid` are generated with it.
