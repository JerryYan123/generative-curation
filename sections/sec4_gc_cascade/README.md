# Section 4: the classifier cascade (GC-Cascade), Appendix E

Reproduces Figure 3 (keep/filter agreement F1 against relative throughput) and the two Appendix E sweep tables from
the planner's cached series. Each artifact is checked byte for byte against the paper's own file.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:cascade` | `gencur figure fig:cascade --check` | byte (PDF and PNG) | `recompute.py planner` / `planner-matrix`, `classifier-rescore`, `classifier-train` |
| `tab:arch-sweep` | `gencur table tab:arch-sweep --check` | byte (the LaTeX table block) | `recompute.py planner` / as `fig:cascade`, plus `arch-benchmark` |
| `tab:config-sweep` | `gencur table tab:config-sweep --check` | byte (the LaTeX table block) | `recompute.py planner` / as `fig:cascade` |

`gencur verify --section sec4_gc_cascade --offline` checks all three; `gencur claims --section sec4_gc_cascade
--offline` checks the section's 17 claims.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`):
- `planner/planner_series.json`: the planner's output over the 99,996-page evaluation sample (F1 and throughput of
  every configuration, the deployed cascade and the GC-LLM anchor). It feeds all three artifacts.
- `fasttext_metrics/`: the five FastText training summaries (page and WARC-file counts of `tab:config-sweep`).
- `reference/`: the two table blocks of `appendix/cascade_sweep.tex` in the final revision (Overleaf commit
  e91ca83), the byte references.

**Code.** Figure 3 is the as-paper plotting script, unmodified (`vendored/`), run by `figures.py`. The tables were
typed by hand for the paper; `generative_curation.cascade.sweep` generates their rows, and `templates/` holds the
LaTeX around them.

`recompute.py X` is a subcommand of this section's `recompute.py`; other names are bridge families
(`configs/<family>.yaml`). Commands and compute: [recompute.md](recompute.md).
