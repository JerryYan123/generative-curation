# Section 1: introduction

Ships the two Keynote figures as exported, and redraws Figure 1's scatter panel from its frozen points cache.
The section's claims are the corpus sizes stated in the abstract, the introduction and the conclusion.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:headline-figure` | `gencur figure fig:headline-figure --check` | copy (the composite); the panel re-renders byte for byte and its 7 markers are checked as values | points cache from W&B and GCS / `train-grid` and the corpus families |
| `fig:curation-examples` | `gencur figure fig:curation-examples --check` | copy | none / none |

`gencur verify --section sec1_intro --offline` checks both; `gencur claims --section sec1_intro --offline` checks
the section's claims.

**Figure 1's panel.** `Figure1-v8` pastes in the seven-arm panel (the rerun corpora, with Nemotron-CC (org)) that
`.cache/gc_rerun/plot_fig1_rerun.py` drew on 2026-11-28 with the panel script's own `render`. Both scripts, from the
rerun snapshot (Marin `54891ca34f`), ship in `vendored/rerun_20261201/` and run unmodified on the frozen points
cache.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `assets/Figure1-v8.pdf` and `assets/Figure2_v3.pdf` as
exported, and `fig1_panel_rerun/points_cache_uncheatable_macro_loss_rerun.json`, the panel's points, written by
the run that drew the panel. The panel reference is that run's PDF (`cache/reference/`).

Tier 2 names are bridge families (`sections/*/configs/<family>.yaml`); commands and compute:
[recompute.md](recompute.md).
