# Section 1: recomputing the inputs

`gencur recompute fig:headline-figure --tier 1|2 --dry-run` prints the registry's plan.

## `fig:headline-figure`

- **Tier 1** (CPU, seconds; about 420 small GCS reads). Rebuild the panel's points cache,
  `cache/fig1b_panel/points_cache_uncheatable_macro_loss.json`: the W&B Uncheatable runs of the six arms (see
  `sections/sec5_pretraining/recompute.md`), each joined with `eval/uncheatable_eval/macro_loss` from its GCS run
  summary (`plot_olmixexact_min_bpb_vs_corpus._scan_points` in the vendored panel script, seconds of small reads);
  then redraw the panel and paste it into `small-rephraser/Figure1-v6.key` by hand. No `recompute.py` subcommand or
  `tools/snapshot` family rebuilds the points cache: it is the output of a local script run over the W&B cache.
- **Tier 2.** The panel's points are the minima of the six arms' training grids: retrain as in Section 5 (about
  3e22 FLOPs for the six arms), with the bridge family `train-grid` (`sections/sec5_pretraining/configs/`) after the
  corpus families.

## `fig:curation-examples`

Nothing to recompute: Figure 2 is a Keynote export.
