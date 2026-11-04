# Section 1: recomputing the inputs

- **Tier 1.** Rebuild the panel's points cache: the W&B Uncheatable runs of the six arms (see
  `sections/sec5_pretraining/recompute.md`), each joined with `eval/uncheatable_eval/macro_loss` from its GCS
  run summary (`plot_olmixexact_min_bpb_vs_corpus._scan_points`, seconds of small reads); then redraw the panel
  and paste it into `small-rephraser/Figure1-v6.key` by hand.
- **Tier 2.** The panel's points are the minima of the six arms' training grids: retrain as in Section 5 (about
  3e22 FLOPs for the six arms). Figure 2 has nothing to recompute.
