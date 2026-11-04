# Recomputing the domain-specific appendix

## `tab:domain_specific`

**Tier 1 (re-collect from GCS; exact while no evaluation is re-run into the same directories).**

- May cells: run the vendored builder against live GCS (it needs `fsspec` and `gcsfs`):
  `python sections/app_domain_cpt/vendored/build_domain_specific_table.py --no-diff --json-out cells.json`.
  It reads the run summaries under `gs://marin-us-central1/metadata/*sft_base*` and the results they point to in
  `gs://marin-us-east5/`. Add the training summaries of `metadata/medical_sft_base_results/` (with the size read
  from the run name, as `tables.training_summaries` does) to get the 0.6B medical cells. The medical
  `results.json` objects are about 17 MB each, so run this in us-east5 rather than on a laptop.
- Ray-era cells: read `gs://marin-us-central1/evaluation/lm_evaluation_harness/<run>/` for the runs in
  `tables.RAY_ERA_RUNS` (latest `results_*.json` per task).
- Compare the collected files with `cache/tab9/` (MANIFEST sha256; the medical `results.json` in the cache keep
  only their scalar metrics). About 320 small reads, minutes.

The 14B HumanEval base samples in `cache/tab9/humaneval/` support re-grading pass@1 with the markdown fences
stripped; that executes model-written code, so run it only in a sandbox.

**Tier 2 (statistical; archival code).** Re-extract each domain's URL pool with the Qwen3-8B curator under its
spec (`specs/`), tokenize, run the learning-rate and batch-size sweeps per (model, domain, curation) cell, and
evaluate (HumanEval and MBPP; Minerva Math and GSM8K Platinum; MMLU clinical knowledge and college medicine).
About 5e21 FLOPs. The training code is Marin's `experiments/rephraser/` at the as-run tag; the Ray-era runs
behind the 0.6B and 14B Code and Math cells used the removed executor and do not run without a port.

## `specs:domain_specific`

Nothing to recompute: each spec is a string constant of its vendored experiment file.
