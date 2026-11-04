# Section 4: the classifier cascade (GC-Cascade), Appendix E

Reproduces Figure 3 (keep/filter agreement F1 against relative throughput) and the two Appendix E sweep tables from
the planner's cached series. Each artifact is checked byte for byte against the paper's own file.

| Artifact | Command | Checked at |
|---|---|---|
| `fig:cascade` | `gencur figure fig:cascade --check` | byte (PDF and PNG) |
| `tab:arch-sweep` | `gencur table tab:arch-sweep --check` | byte (the LaTeX table block) |
| `tab:config-sweep` | `gencur table tab:config-sweep --check` | byte (the LaTeX table block) |

`gencur verify --section sec4_gc_cascade --offline` runs all three.

**Code.** Figure 3 is the as-paper plotting script, unmodified (`vendored/`), run by `figures.py`. The tables were
typed by hand for the paper; `generative_curation.cascade.sweep` generates their rows, and `templates/` holds the
LaTeX around them.

**Inputs** (`cache/`, each file pinned in `cache/MANIFEST.tsv`):
- `planner/planner_series.json`: the planner's output over the 99,996-page evaluation sample (F1 and throughput of
  every configuration, the deployed cascade and the GC-LLM anchor). It feeds all three artifacts.
- `fasttext_metrics/`: the five FastText training summaries (page and WARC-file counts of `tab:config-sweep`).
- `reference/`: the two table blocks of the paper's `appendix/cascade_sweep.tex`, the byte references.

Rebuilding the series and what it is made from: [recompute.md](recompute.md).
