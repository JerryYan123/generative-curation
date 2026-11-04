# Recomputing Section 3

Commands run from the repository root. Judge and API runs cost money: describe them to the maintainer and get
approval for each before running one. Bridge families named below live in `configs/<family>.yaml` (or in the
section named); `gencur recompute ID --tier 2 --family F --dry-run` prints them.

## `tab:extraction-benchmark`

**Tier 1 (CPU, exact).** Re-score both subsets from the per-page results with the vendored analyzers:

```bash
python -m generative_curation.benchmarks.rescore article --jsonl-dir ZYTE_JSONL_DIR --out OUT/article
python -m generative_curation.benchmarks.rescore custom --results-dir CUSTOM_RESULTS_DIR --out OUT/custom
```

- `ZYTE_JSONL_DIR`: the per-page Zyte extractions, `article_extraction_*.jsonl.gz` (48 files, 26 MB).
- `CUSTOM_RESULTS_DIR`: the custom-benchmark judge results, `<config>/trial0/<spec>/<page>.json` (63 configs,
  169 MB).
- Both are Tier 1 inputs (layer-2 manifest), not in the repo. The subsets are read from the frozen summaries.
- Expected: the Zyte `subset_metrics.csv` is byte-identical to the frozen one. The CP and SA means are exact, and
  their standard deviations agree to within 0.004: the analyzer iterates a set of (spec, page) pairs, so the
  bootstrap order follows Python's hash seed. Both checks passed on 2026-11-03 (under a minute each).

**Tier 2 (statistical; API spend; family `benchmark-rejudge`, external).** Re-extract the 181 Zyte pages and the
50 custom-benchmark pages under its 11 specs with each of the 12 systems (vLLM for the six Qwen3 models, Together
for GPT-OSS-20B/120B and Kimi-K2.5, OpenAI for GPT-5.1), then re-judge content preservation and spec adherence
with `gemini-3-flash-preview` through the vendored judges (dspy 3.1.0, litellm 1.80.16; the `judges` extra): about
11,000 judge calls, about $200-300. Hosted models and the preview judge may change or disappear.

## `tab:guardrails`, `appendix:judge`, `appendix:spec`

Nothing to recompute: the text is static or generated from the vendored code at Tier 0. Their Tier 2 is running
the curator itself: `curator.asrun.module("two_stage").run_two_stage` with the `llm_pipeline_v1_1` pipeline
(filter spec, d5 extraction specs, `GUARDS_V1_1`) and an inference engine (`offline_chat`). The production corpus
ran it on TPUs through Marin's `run_extract_standalone.py` and `launch_adaptive.py` at the as-run tag
(`third_party/marin`); the bridge family is `corpus-gc-llm` (`sections/sec5_pretraining/configs/`). The judges'
Tier 2 is `benchmark-rejudge`, as for `tab:extraction-benchmark`.

## `appendix:distillation`

**Tier 1 (CPU).** The recipe's inputs are frozen in `cache/appB/`: the 40-instruction pool, the sampled
three-instruction combinations and their paraphrases, the spec-bench results behind the adherence curve, the SFT
run metadata and the tokenized-cache ledgers. small-rephraser's `scripts/sample_training_specs.py --tiers 3:1000
--filter_budget 200 --seed 42` regenerates `orig_specs/sample.csv` byte for byte (it imports the spec-bench
runner, which needs dspy). The SFT run metadata and the cache ledgers are rebuilt from W&B and GCS by the
`tools/snapshot` families `wandb_records` and `gcs_copies` (maintainers).

**Tier 2 (statistical).** Regenerate the GPT-OSS-120B teacher data (family `teacher-data`, external) and retrain
the three students with Marin's SFT configs (8B at `bcf51c20ff`, 0.6B/1.7B at `c4183f10e5`; family `sft-distill`,
archival): about 1,900 v5p chip-hours, plus the teacher generation (about $2,000 of API in the original run).

## Claims

Two claims have their own Tier 1 subcommands in `recompute.py` (parity records in `.cache/recompute/results/`):

- **C16**, LLM calls per kept document. The lpv11 run wrote a timing sidecar per batch of 250 documents, spread over
  the regional buckets. The paper's sample of 499 completed WARCs is lost, so the command draws a fresh one with a
  recorded seed. `c16-sample` prints the sample's digest (GCS metadata only); `c16-job --region R --sample-sha256
  SHA --dest gs://...` runs one Iris CPU job per region holding sidecars (in-region reads); `c16-calls --job-dir
  JOB_DIR` combines every region's output locally. Needs the `gcs` extra.
- **C50**, the distillation data's token counts. `c50-job --chat-template gs://... --dest gs://...` (an Iris CPU
  job) counts the Qwen3 tokens of the assistant turns of the SFT dataset, split at `</think>`, over all rows and
  over the rows the SFT kept; `c50-tokens --counts c50_counts.json` compares them locally. Needs the `t1-tokens`
  extra.
