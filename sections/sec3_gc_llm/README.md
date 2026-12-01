# Section 3: the LLM curator (GC-LLM), Appendices A-D

Reproduces the curator comparison table, the GC-LLM harness figure and guardrails table, and the judge prompts,
distillation recipe and final specs of Appendices A-D, from the frozen cache and the as-run code.

| Artifact | Command | Expect | Tier 1 / Tier 2 |
|---|---|---|---|
| `tab:extraction-benchmark` | `gencur table tab:extraction-benchmark --check` | byte, plus each of its 68 printed values | `benchmarks.rescore article`, `custom` / `benchmark-rejudge` |
| `fig:gc-llm-harness` | `gencur figure fig:gc-llm-harness --check` | copy (a Keynote diagram) | none / none |
| `tab:guardrails` | `gencur table tab:guardrails --check` | copy (Appendix B, "GC-LLM Harness", with the figure block); every row is checked against the as-run guard set | none / `corpus-gc-llm` |
| `appendix:judge` | `gencur text appendix:judge --check` | byte; boxes generated from the judges' DSPy signatures | none / `benchmark-rejudge` |
| `appendix:spec` | `gencur text appendix:spec --check` | byte; listings generated from the curator's prompt files | none / `corpus-gc-llm` |
| `appendix:distillation` | `gencur text appendix:distillation --check` | copy | inputs in `cache/appB/` / `teacher-data`, `sft-distill` |

`gencur verify --section sec3_gc_llm --offline` checks all six; `gencur claims --section sec3_gc_llm --offline`
checks the section's 11 claims (Tier 1: `recompute.py c16-*`, `c50-*`).

**Inputs** (`cache/`, pinned in `cache/MANIFEST.tsv`): `tab1/` holds the two subset metric CSVs the table is built
from, `assets/` the harness diagram as exported; `appB/` and `devset/` feed the claims.

**Code.** As-run code ships byte for byte, each file pinned by sha256 in `registry.yaml`:
`src/generative_curation/curator/vendored/` (the GC-LLM curator: Marin's `experiments/baseline_collection/pipelines/`
and `extraction_specs.py` at tag `lpv11-8m-as-run`, imported under their as-run module names by
`generative_curation.curator.asrun`), `src/generative_curation/judges/vendored/` (the three DSPy judges and the
hallucination pre-filter), `src/generative_curation/benchmarks/vendored/` (the analyzers that score the two benchmark
subsets) and `vendored/` (Appendices B and C as printed). `templates/` holds the hand-written LaTeX around
generated parts.

`recompute.py X` is a subcommand of this section's `recompute.py`, `benchmarks.rescore` is
`python -m generative_curation.benchmarks.rescore`, and other names are bridge families
(`sections/*/configs/<family>.yaml`). Commands and compute: [recompute.md](recompute.md).
