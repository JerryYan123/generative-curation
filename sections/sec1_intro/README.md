# Section 1: introduction

Ships the two Keynote figures as exported, and redraws Figure 1's scatter panel from its frozen points cache.
The section's claims are the corpus sizes stated in the abstract, the introduction and the conclusion.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:headline-figure` | `gencur figure fig:headline-figure --check` | copy (the composite); the panel re-renders byte for byte and its 6 markers are checked as values | points cache from W&B and GCS / `train-grid` and the corpus families |
| `fig:curation-examples` | `gencur figure fig:curation-examples --check` | copy | none / none |

`gencur verify --section sec1_intro --offline` checks both; `gencur claims --section sec1_intro --offline` checks
the section's 2 claims.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `assets/Figure1-v6.pdf` and `assets/Figure2_v2.pdf` as
exported, and `fig1b_panel/points_cache_uncheatable_macro_loss.json`, the panel's points. The panel reference is
the 2026-10-29 render pasted into Figure 1 (`cache/reference/`).

Tier 2 names are bridge families (`sections/*/configs/<family>.yaml`); commands and compute:
[recompute.md](recompute.md).
