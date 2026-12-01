# Impact of data mixing: recomputing the inputs

`gencur recompute fig:natural-mix --tier 1|2 --dry-run` prints the registry's plan and its bridge families. Every
natural run here ran from the `rerun-asrun-20261201` Marin pin (`third_party/marin-rerun`).

## Tier 1

- **Snapshots:** `natural_mix_rerun.py --refresh` (in the rerun pin's `.cache/gc_rerun/`) re-pulls
  `natural_olmix51_points_rerun.csv` and the Uncheatable Eval records from GCS and W&B; keep only the objects and
  runs that existed at 2026-11-30T14:07:29Z to reproduce the frozen files.
- **Re-evaluation:** family `natural-olmo-bpb` (`configs/`) runs olmo_bpb (the 60 OLMo Base-Easy bpb tasks) on each
  of the 200 plotted checkpoints (eight corpora x 25 cells) in its own region, about 16 min per checkpoint on a
  v4-8; exact on the TPU type that ran the original. It also covers Atlantic-CC (released)'s 24 natural runs of
  `fig:alt-baselines-natural`.

## Tier 2

Retrain the eight natural arms with `train-natural-rerun`, then evaluate them with `train-eval-rerun` (both in
`sections/sec5_pretraining/configs/`): 25 cells per arm, about 3.75e21 FLOPs per arm, statistical. The corpora come
from the families listed in `sections/sec5_pretraining/recompute.md`; the training cells read the paper's
tokenized caches (GC-LLM's natural arm reads its grid store at each cell's natural share).
