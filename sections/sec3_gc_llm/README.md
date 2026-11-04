# Section 3: the LLM curator (GC-LLM), Appendices A-D

Reproduces the curator comparison table, the guardrails table, and the judge prompts, distillation recipe and
final specs of Appendices A-D, from the frozen cache and the as-run code.

| Artifact | Command | Checked at |
|---|---|---|
| `tab:extraction-benchmark` | `gencur table tab:extraction-benchmark --check` | byte, plus each of its 68 printed values |
| `tab:guardrails` | `gencur table tab:guardrails --check` | copy; every row is checked against the as-run guard set |
| `appendix:judge` | `gencur text appendix:judge --check` | byte; boxes generated from the judges' DSPy signatures |
| `appendix:spec` | `gencur text appendix:spec --check` | byte; listings generated from the curator's prompt files |
| `appendix:distillation` | `gencur text appendix:distillation --check` | copy |

All at once: `gencur verify --section sec3_gc_llm --offline`.

**Inputs.** `cache/tab1/` holds the two subset metric CSVs the table is built from (`cache/MANIFEST.tsv`);
`cache/appB/` and `cache/devset/` feed the section's claims. As-run code ships byte for byte, each file pinned by
sha256 in `registry.yaml`:

- `src/generative_curation/curator/vendored/`: the GC-LLM curator (Marin's `experiments/baseline_collection/pipelines/`
  and `extraction_specs.py` at tag `lpv11-8m-as-run`), imported under its as-run module names by
  `generative_curation.curator.asrun`;
- `src/generative_curation/judges/vendored/`: the three DSPy judges and the hallucination pre-filter;
- `src/generative_curation/benchmarks/vendored/`: the analyzers that score the two benchmark subsets (Tier 1);
- `vendored/`: Appendices B and C as printed. `templates/` holds the hand-written LaTeX around generated parts.

Recomputing from intermediates or from scratch: [recompute.md](recompute.md).
