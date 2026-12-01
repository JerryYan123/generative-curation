# Section 6: analyses

Reproduces the extraction-quality, topic-coverage, diversity and hallucination results of Section 6 from cached
per-page statistics. Every cell, the ReScraper rows included, is checked against the final revision (Overleaf commit
e91ca83, `references/tex/blocks/`); `tests/test_sec6_tables_pinned.py` ties each printed value to its row.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `tab:extraction-main` | `gencur table tab:extraction-main --check` | values: 71 cells computed, 9 recorded | `metrics.extraction_scoring devset`, `webmainbench` / `wmb-qwen-extract`, `extraction-external` |
| `fig:token-counts` | `gencur figure fig:token-counts --check` | stream (PDF), byte (PNG), and its 49 printed labels | re-tally from `cache/fig6_rerun/sources/` / `grid-label-rerun` |
| `tab:srs-grid` | `gencur table tab:srs-grid --check` | values: 15 cells | `metrics.srs_counts`, `recompute.py tab3-bootstrap` / `extraction-external` |
| `tab:hallucination-1k` | `gencur table tab:hallucination-1k --check` | values: 28 cells | `metrics.hallucination_merge` / `extraction-external` |

`gencur verify --section sec6_analyses --offline` checks all four; `gencur claims --section sec6_analyses
--offline` checks the section's 19 claims (Tier 1: `recompute.py claim22*`, `claim41`).

**How each reproduces.**
- `tab:extraction-main`: every cell is a mean over pages of cached ROUGE-5 n-gram counts and target-content recalls
  (`generative_curation.metrics.extraction`). Devset cells round twice, as the paper's assembler did (4 places,
  then 3). The nine WebMainBench cells of Trafilatura, Resiliparse and the fork are recorded from the assembled
  table of 2026-09-19: their per-page outputs were lost with a scratchpad.
- `fig:token-counts`: drawn for the rerun corpora (8 rows) by `.cache/gc_rerun/plot_fig6_rerun.py`, which patches
  the paper script `plot_topic_share_panel.py` (both from the rerun snapshot, Marin `54891ca34f`,
  `vendored/rerun_20261201/`). Both run unmodified on the tally that run wrote, and the PDF is cropped with pdfcrop as
  that run cropped it. The crop wrapper's dates and `/ID` cannot match the paper's, so the PDF is checked stream by
  stream; the PNG twin is byte-identical. Label fitting measures the macOS Arial: without it the figure drops to its
  printed values.
- `tab:srs-grid`: per-cell means of log(1 + cross-document 4-gram count) from cached per-document counts. The
  table has no ReScraper row; ReScraper's score on the 906 pages it outputs is a sentence of the text (a claim).
- `tab:hallucination-1k`: shares of the 1,000 pages with at least one judge finding of each kind. ReScraper deletes
  94 pages, and its row is a share of the 906 pages it outputs text for: the pages whose text is non-empty in its
  own-output cell of `tab3/srs_cross_counts.json`, from the same run the judge read.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `tab2/` per-page scores for the devset (412 pages, 8 systems)
and WebMainBench (7,809 pages, 4 systems), the 2026-09-19 assembled table and the ReScraper score files; `tab3/`
per-document cross counts for 20 cells and the published scores; `tab4/` per-page judge findings for 7 arms;
`fig6_rerun/` the rerun's topic tally and the 8 store artifacts it sums (`fig6/` holds the tally of the earlier
corpora, read by a claim).

`metrics.X` is `python -m generative_curation.metrics.X`, `recompute.py X` a subcommand of this section's
`recompute.py`, and other names are bridge families (`sections/*/configs/<family>.yaml`). Commands and compute:
[recompute.md](recompute.md).
