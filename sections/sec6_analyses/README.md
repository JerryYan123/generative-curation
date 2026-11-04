# Section 6: analyses

Reproduces the extraction-quality, topic-coverage, diversity and hallucination results of Section 6 from cached
per-page statistics, including the ReScraper rows.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `tab:extraction-main` | `gencur table tab:extraction-main --check` | values: 68 cells computed, 12 recorded | `metrics.extraction_scoring devset`, `webmainbench` / `wmb-qwen-extract`, `extraction-external` |
| `fig:token-counts` | `gencur figure fig:token-counts --check` | stream (PDF), byte (PNG), and its 43 printed labels | re-tally from `cache/fig6/sources/` / `grid-label` |
| `tab:srs-grid` | `gencur table tab:srs-grid --check` | values: 16 cells | `metrics.srs_counts`, `recompute.py tab3-bootstrap` / `extraction-external` |
| `tab:hallucination-1k` | `gencur table tab:hallucination-1k --check` | values: 28 cells | `metrics.hallucination_merge` / `extraction-external` |

`gencur verify --section sec6_analyses --offline` checks all four; `gencur claims --section sec6_analyses
--offline` checks the section's 19 claims (Tier 1: `recompute.py claim22*`, `claim41`).

**How each reproduces.**
- `tab:extraction-main`: every cell is a mean over pages of cached ROUGE-5 n-gram counts and target-content recalls
  (`generative_curation.metrics.extraction`). Devset cells round twice, as the paper's assembler did (4 places,
  then 3). The twelve WebMainBench cells of Trafilatura, Resiliparse, MinerU-HTML and the fork are recorded from
  the assembled table of 2026-09-19: their per-page outputs were lost with a scratchpad or exist only on another
  cluster.
- `fig:token-counts`: the as-run script (Marin `d3ebceb6bc`, `vendored/`) on the cached tally, cropped with pdfcrop
  as the paper's file was (with pdfcrop 1.40). The crop wrapper's dates, `/ID` and file name cannot match the paper's, so the PDF is
  checked stream by stream. Label fitting measures the macOS Arial: without it the figure drops to its printed
  values.
- `tab:srs-grid`: per-cell means of log(1 + cross-document 4-gram count) from cached per-document counts.
- `tab:hallucination-1k`: shares of the 1,000 pages with at least one judge finding of each kind.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `tab2/` per-page scores for the devset (412 pages, 8 systems)
and WebMainBench (7,809 pages, 4 systems), the 2026-09-19 assembled table and the ReScraper score files; `tab3/`
per-document cross counts for 20 cells and the published scores; `tab4/` per-page judge findings for 7 arms;
`fig6/` the topic tally and the 8 store artifacts it sums.

`metrics.X` is `python -m generative_curation.metrics.X`, `recompute.py X` a subcommand of this section's
`recompute.py`, and other names are bridge families (`sections/*/configs/<family>.yaml`). Commands and compute:
[recompute.md](recompute.md).
