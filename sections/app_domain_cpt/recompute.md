# Recomputing the domain-specific appendix

## `tab:domain_specific`

**Tier 1 (re-collect from GCS; exact while no evaluation is re-run into the same directories).** `recompute.py`
runs the whole re-collection in three steps (the `gcs` extra):

```bash
# 1. locally, object metadata only: the live md5, generation and timeCreated of every source against the cache
python sections/app_domain_cpt/recompute.py tab11-metadata
# 2. an Iris CPU job in us-east5, where the medical objects live: download every source, trim, hash, rebuild
python sections/app_domain_cpt/recompute.py tab11-job --dest gs://marin-us-east5/tmp/ttl=14d/gencur_repro/<you>/tab11-recollect
# 3. locally, with the job's outputs copied to JOB_DIR: compare hashes and cells with the cache
python sections/app_domain_cpt/recompute.py tab11-recollect --job-dir JOB_DIR
```

Steps 1 and 3 write `tab11_metadata.json` and `tab11_recollect.json` to `.cache/recompute/results/`. What they
read:

- May cells: the vendored builder against live GCS (it needs `fsspec` and `gcsfs`):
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

**Tier 2 (statistical; archival code; family `domain-cpt`).** Re-extract each domain's URL pool with the Qwen3-8B
curator under its spec (`specs/`), tokenize, run the learning-rate and batch-size sweeps per (model, domain,
curation) cell, and evaluate (HumanEval and MBPP; Minerva Math and GSM8K Platinum; MMLU clinical knowledge and
college medicine). About 5e21 FLOPs. The training code is Marin's `experiments/rephraser/` at the as-run tag; the
Ray-era runs behind the 0.6B and 14B Code and Math cells used the removed executor and do not run without a port.
The family ships as commit pointers and configs; it has no jobs to submit.

## `specs:domain_specific`

Nothing to recompute: each spec is a string constant of its vendored experiment file. Its Tier 2 is the
re-extraction above (`domain-cpt`).
