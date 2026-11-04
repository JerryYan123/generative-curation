# Appendix: filtering vs. extraction

Redraws the five-corpus figure and recomputes the matched-cell contrasts from the appendix's frozen records.
The appendix's own scripts and README are frozen in `cache/scripts/`.

```bash
gencur verify --section app_filter_vs_extraction --offline
```

| Artifact | Command | Level | Inputs (`cache/`) |
|---|---|---|---|
| `fig:fx-curves` | `gencur figure fig:fx-curves --check` | byte | `records/olmix51_records_2026-11-03.json` |
| `tab:fx-design` | `gencur table tab:fx-design --check` | copy, and its 5 token counts as values | `reference/tab-fx-design.tex` |
| `tab:fx-contrasts` | `gencur table tab:fx-contrasts --check` | values | `records/olmix51_records_2026-11-03.json`, `records/uncheatable_records_2026-11-02_clean.json` |

- `tab:fx-contrasts` reports 3 of its 72 cells as DIFF. Two were typed from `analyze.py`'s 4-decimal output
  (0.1375, 0.0815), one unit above the 3-decimal rounding of the full value; one is -0.000335, printed as an
  unsigned 0.000.
- The inputs are not final: eight Olmix evaluations had not landed when the records were frozen (see
  `registry.yaml`).

Tier 1 and 2: [recompute.md](recompute.md).
