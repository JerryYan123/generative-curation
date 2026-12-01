# Section 1: recomputing the inputs

`gencur recompute fig:headline-figure --tier 1|2 --dry-run` prints the registry's plan.

## `fig:headline-figure`

- **Tier 1** (CPU, seconds; about 175 small GCS reads). Rebuild the panel's points cache,
  `cache/fig1_panel_rerun/points_cache_uncheatable_macro_loss_rerun.json`: the W&B runs of the seven rerun arms
  (names matching `curation-.*olmixexact.*-expFM_natural-`), each joined with `eval/uncheatable_eval/macro_loss`
  from its run summary under `gs://marin-us-central1/metadata/data_curation_10k_natural_results/`
  (`plot_fig1_rerun._scan` in the vendored script, which `--refresh` runs). Keep what existed at the
  2026-11-28T05:22Z render. Then redraw the panel and paste it into the Keynote composite by hand. No `recompute.py`
  subcommand or `tools/snapshot` family rebuilds the points cache: it is the output of a local script run.
- **Tier 2.** The panel's points are the minima of the seven rerun arms' training grids: retrain as in Section 5,
  with the bridge families of the rerun grid (`sections/sec5_pretraining/configs/`) after the corpus families.

## `fig:curation-examples`

Nothing to recompute: Figure 2 is a Keynote export.
