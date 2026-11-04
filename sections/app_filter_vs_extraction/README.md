# Appendix I: filtering vs. extraction

Redraws the five-corpus figure and recomputes the matched-cell contrasts from the appendix's frozen records.
The appendix's own scripts and README are frozen in `cache/scripts/`.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:fx-curves` | `gencur figure fig:fx-curves --check` | byte | `fx-olmo-bpb`, then `cache/scripts/dump_records.py` / `fx-corpora`, `fx-train` |
| `tab:fx-design` | `gencur table tab:fx-design --check` | copy, and its 5 token counts as values | token counts from each cache's `train/.stats.json` / `fx-corpora`, `fx-train` |
| `tab:fx-contrasts` | `gencur table tab:fx-contrasts --check` | values: 72 cells | `fx-olmo-bpb` / `fx-corpora`, `fx-train` |

`gencur verify --section app_filter_vs_extraction --offline` checks all three; `gencur claims --section
app_filter_vs_extraction --offline` checks the appendix's 12 claims.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `records/olmix51_records_2026-11-03.json` (the figure and
the Olmix-51 contrasts), `records/uncheatable_records_2026-11-02_clean.json` (the Uncheatable Eval contrasts) and
`reference/tab-fx-design.tex`. The records were frozen with eight Olmix evaluations still missing; their Tier 1
evaluation would add cells.

Tier 1 and 2 names are bridge families (`sections/*/configs/<family>.yaml`); commands and compute:
[recompute.md](recompute.md).
