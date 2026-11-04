# Section 1: introduction

Ships the two Keynote figures as exported, and redraws Figure 1's scatter panel from its frozen points cache.

```bash
gencur verify --section sec1_intro --offline
```

| Artifact | Command | Level | Inputs (`cache/`) |
|---|---|---|---|
| `fig:headline-figure` | `gencur figure fig:headline-figure --check` | copy (composite); the panel re-renders byte for byte and its 6 markers are checked as values | `assets/Figure1-v6.pdf`, `fig1b_panel/points_cache_uncheatable_macro_loss.json` |
| `fig:curation-examples` | `gencur figure fig:curation-examples --check` | copy | `assets/Figure2_v2.pdf` |

The panel reference is the 2026-10-29 render pasted into Figure 1 (`cache/reference/`). Tier 1 and 2:
[recompute.md](recompute.md).
