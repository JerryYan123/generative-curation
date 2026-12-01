# Appendix J: data curation ablations

Redraws the filter and extractor ablation figures from the frozen Olmix-51 records, with the script that drew
them. Both stay on the old-dedup corpora: Resiliparse (no filter), GC-Cascade (cascade filter and extractor),
GC-LLM (LLM filter and extractor), and GC-LLM's documents re-extracted with the Cascade Extractor (LLM filter).

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `fig:filter-ablation` | `gencur figure fig:filter-ablation --check` | byte (PDF and PNG) | olmo_bpb re-evaluation, then `cache/scripts/dump_records.py` / rebuild and retrain the re-extracted arm |
| `fig:extractor-ablation` | `gencur figure fig:extractor-ablation --check` | byte (PDF and PNG) | as `fig:filter-ablation` |

`gencur verify --section app_ablations --offline` checks both.

**Code.** `vendored/plot_split.py` is the author's script (2026-11-14), which draws both figures in one run; it
imports the paper's rcParams and three helpers of `plot_olmixexact_bpb_by_size.py`, vendored from the rerun snapshot
(Marin `54891ca34f`) with the curation plan its legend labels read.

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `records/olmix51_records_2026-11-03.json`, every Olmix-51
record of the arms from the 2026-11-03 GCS scan. `scripts/` holds the scratch folder's dump script, README and the
contrast scripts (`analyze.py`, `decompose.py`) behind the appendix's averages; byte copies.

Commands and compute: [recompute.md](recompute.md).
