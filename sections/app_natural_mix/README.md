# Appendix H: impact of data mixing

Redraws the natural-mix figure (every corpus trained on its natural distribution, without Olmix) from the snapshots
its driver froze, with the c075 rerun's as-run code (Marin `54891ca34f`, vendored byte for byte in
`src/generative_curation/natural_alt/vendored/rerun_20261201/`).

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:natural-mix` | `gencur figure fig:natural-mix --check` | byte | the driver's `--refresh` snapshot, or an olmo_bpb re-evaluation / `train-natural-rerun`, `train-eval-rerun` |

`gencur verify --section app_natural_mix --offline` checks it.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `natural_mix_rerun/`, the driver's snapshot directory as of
2026-11-30. The figure reads `natural_olmix51_points_rerun.csv` (the plotted points); the driver also reads
`natural_uncheatable_rerun.json` to draw an Uncheatable Eval figure the paper does not print. The Olmix mix-arm
snapshots `mix_olmix51_points_rerun.csv` and `mix_uncheatable_rerun.json` feed `app_alt_baselines`.

- The paper's file is the render of `natural_mix_rerun.py --refresh` (14:07Z), which pulled GCS and W&B into the
  two snapshots and drew from them. Without the flag the driver reads the same snapshots and draws the same bytes.

Tier 2 names are bridge families (`sections/*/configs/<family>.yaml`).
