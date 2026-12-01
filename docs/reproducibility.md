# Reproducibility

What "reproduces" means for each figure, table, text artifact and claim of the paper, the commands for each tier,
and what each tier costs. [render-env.md](render-env.md) lists the render pins, [data.md](data.md) the cached
inputs and [provenance.md](provenance.md) the code they ran with.

## Tiers

| Tier | Rebuilds | From | Runs on | Exact? |
|---|---|---|---|---|
| 0 | every artifact and claim | the cache in the repo (`sections/*/cache/`, `references/`) | any machine with the Tier 0 environment; no network | at each artifact's `expect` level |
| 1 | the cached numbers | stored intermediates: predictions, judge runs, sidecars, the planner matrix, checkpoints | CPU: a laptop or an Iris CPU job. TPU: Iris | exact on CPU, exact on the same TPU type, or within a stated tolerance |
| 2 | the intermediates | public Common Crawl WARCs, Hugging Face models, APIs | Iris TPUs; APIs and external GPUs for some rows | exact for deterministic CPU stages, statistical after any LLM, classifier or training run |

The registry (`registry.yaml` and `sections/<section>/registry.yaml`) holds each artifact's Tier 1 and Tier 2
plan as text; `gencur recompute ID --tier N --dry-run` prints it. Each section's `recompute.md` gives the exact
commands per input.

## Exactness levels

Each artifact names one level (`expect` in the registry):

| Level | Check |
|---|---|
| `byte` | the output's md5 equals the paper's file (a figure PDF or PNG, or a LaTeX block) |
| `stream` | every decoded PDF content stream of the output occurs in the paper's file; a PNG's pixels equal the paper's. Used for the figures the paper wrapped with pdfcrop, whose wrapper carries pdfTeX's dates and `/ID` |
| `values` | each printed value equals the computed one under the paper's rounding rule: `half_even`, `half_up`, `floor`, `ceil`, `trunc`, or `double` (rounded to an intermediate number of decimals first) |
| `copy` | a static asset or text shipped as is, md5-checked |
| `recorded` | the printed value is carried as data, with its evidence, because its generator or input is lost |

Before rendering, every input is checked against its `MANIFEST.tsv` row (size and sha256), every vendored file
against its pinned sha256, and every reference file against its pinned md5. Two facts about the machine can lower
what is checked, and the result line says so:

- An artifact drawn with a pinned font this machine lacks (the macOS Arial of `fig:token-counts`) is checked at
  `values`.
- A machine whose zlib differs from the paper machine's (Linux) compresses PDFs and PNGs differently. A `byte`
  output then passes when its decoded content equals the reference: PDF streams, Info and `/ID`; PNG pixels and
  text chunks.

## Statuses

| Status | Meaning |
|---|---|
| `PASS` | every check passed at the artifact's level |
| `RECORDED` | nothing differs, and at least one printed value is carried as data |
| `DIFF` | a check differs: a computed value prints differently from the paper's text, an output's bytes or streams differ, the render failed, or an input, vendored file or reference does not match its pin |

`gencur verify` and `gencur claims` print one line per artifact or claim and one indented line per check, with the
computed value, the printed text, the rule and the distance from the nearest rounding boundary. They exit 0 when
everything is `PASS` or `RECORDED`, 1 on any `DIFF`, and 2 on a usage error. For bundle `2026-12-01.2`:

- `gencur verify --offline`: 36 artifacts; 34 PASS, 2 RECORDED.
- `gencur claims --offline`: 92 claims; 72 PASS, 8 RECORDED, 12 DIFF.

To see what differs, run `gencur claims --section S` or `gencur verify --id ID`.

## Tier 0: cache to artifact

```bash
uv sync
uv run gencur verify --offline                       # all artifacts; --section S, --id ID, --out DIR, --report FILE
uv run gencur claims --offline                       # all claims; or one: gencur claims C25
uv run gencur figure fig:cascade --out out/ --check  # one artifact (also: gencur table ..., gencur text ...)
uv run gencur list                                   # the registry
uv run gencur env check                              # this machine against the render pins
uv run pytest                                        # the test suite
```

`--offline` refuses every network connection while rendering. `gencur verify` writes its renders to a temporary
directory unless `--out` is given; `gencur figure` writes to `out/<label>` by default, with `:` as `-`
(`out/fig-cascade`).

**Cost.** On a laptop CPU: `gencur verify --offline` takes about 15 s at 0.6 GB peak RSS, `gencur claims --offline`
a few seconds, and the test suite (296 tests) about 15 s. No network, no accelerator.

## Tier 1: intermediates to cache

Tier 1 inputs are not in the repo. They sit in a private GCS layer (maintainers only; [data.md](data.md)), on
GCS next to the paper's runs, or in the as-run source repositories. Each command compares what it rebuilds with
the Tier 0 cache and writes a parity record, `.cache/recompute/results/<family>.json`, in which every check is
`exact`, `tolerance` (with its bound and the reason for it) or `diff`.

**CPU commands**, from the repo root:

| Section | Commands | Extras |
|---|---|---|
| `sec3_gc_llm` | `python -m generative_curation.benchmarks.rescore article\|custom`; `python sections/sec3_gc_llm/recompute.py c16-sample\|c16-job\|c16-calls\|c50-job\|c50-tokens` | `gcs`, `t1-tokens` |
| `sec4_gc_cascade` | `python sections/sec4_gc_cascade/recompute.py planner` | Node v23.11.0 |
| `sec6_analyses` | `python -m generative_curation.metrics.extraction_scoring devset\|webmainbench`; `python -m generative_curation.metrics.srs_counts`; `python -m generative_curation.metrics.hallucination_merge`; `python sections/sec6_analyses/recompute.py tab3-bootstrap\|claim22-extract\|claim22-score\|claim22\|claim41` | `t1-cpu` |
| `app_domain_cpt` | `python sections/app_domain_cpt/recompute.py tab11-metadata\|tab11-job\|tab11-recollect` | `gcs` |
| `app_budget_aware` | `python sections/app_budget_aware/recompute.py refit\|bootstrap-seeds\|bootstrap-run\|bootstrap-compare\|dump-parse` | none |

Install an extra with `uv sync --extra t1-cpu` (also `t1-tokens`, `gcs`), and run the commands with `uv run`.
`claim22-extract` runs in a separate resiliparse 1.0.9 environment. The `*-job` subcommands are Iris CPU jobs
that read GCS in the region holding the data; the subcommand after them compares the job's output locally.
Arguments and inputs per artifact are in each section's `recompute.md`.

**TPU re-evaluations** run on Iris through the bridge (below): families `olmo-bpb-rerun`, `mmlu-rerun` and
`natural-olmo-bpb` for the c075 corpora and the reproduced baselines; `olmo-bpb`, `mmlu`, `alt-olmo-bpb` and
`fx-olmo-bpb` for the Single-Spec arm, the released-data baselines and the ablation arms; `olmix-resolve` is a CPU
re-solve of each mixture. Uncheatable Eval was scored inside training, so its Tier 1 is the training completion
records (`uncheatable`, `alt-uncheatable`).

**Snapshot rebuild (maintainers).** `tools/snapshot` rebuilds the GCS- and W&B-derived cache files from the live
stores, keeping only what existed at each file's cutoff, and compares them byte for byte with the cache
([data.md](data.md#rebuilding-the-cache-maintainers)).

**Results.** Each parity record says which checks are exact, within tolerance or different. Most CPU recomputes are
exact; the known platform and ordering effects are:

- The App L refit (`fig:winner_regions`, `tab:scaling-fit-params`) is bit-equal to the frozen fit on macOS arm64
  with numpy 2.3.5, scipy 1.17.0 and pandas 2.2.2. On Linux x86_64 the basin-hopping fit lands in another basin of
  equal RMSE: pandas' default CSV parser and the floating-point paths differ. `dump-parse` and `--parsed` let
  another machine use the paper machine's parsed values; the fit still moves basin.
- The content-preservation and spec-adherence standard deviations of `tab:extraction-benchmark` agree to within
  0.004. The analyzer iterates a set, so its bootstrap order follows Python's hash seed. The means and Token F1
  are exact.
- Monte-Carlo and resampled quantities carry a stated tolerance in their parity record.

TPU re-evaluations are exact on the TPU type that ran the original (pass `--tpu v4-8` to pin it): a re-run
olmo_bpb evaluation of a paper checkpoint matched 120 of 120 values bit for bit on v4-8. Another TPU type can move
a value near a rounding boundary.

**Cost.** CPU commands take seconds to about 25 min on one core and under 1.2 GB of RAM; the App L B=100
bootstrap is about 5 CPU-hours. olmo_bpb is about 16 min per checkpoint on a v4-8 (150 checkpoints for
`fig:main-results`, 200 for `fig:natural-mix`, plus the single-spec, alt-baselines and ablation arms). MMLU re-runs
about 400 checkpoint evaluations, and the per-run results are about 228 MB each, so they are consolidated on Iris.
GCS reads stay in-region.

## Tier 2: from scratch

Tier 2 regenerates corpora, retrains models and re-runs judges. It runs on Iris from one of the two pinned as-run
Marin trees ([provenance.md](provenance.md#the-submodules)) through the bridge, or outside Iris for API and GPU rows:
`third_party/marin-rerun` for the c075 corpora, the reproduced baselines and their runs, `third_party/marin` for
everything else.
Only the deterministic CPU stages (rule-based filtering, Resiliparse extraction, deduplication, decontamination,
tokenization) can reproduce exactly, and only given identical inputs; everything after an LLM, a classifier or a
training run is statistical.

| Work | Families | Scale |
|---|---|---|
| c075 corpora (Section 5) | `corpus-gc-cascade-c075`, `corpus-gc-llm-c075`, `corpus-resiliparse-c075`; `atlantic-cc-dedup` (external: the same dedup and decon for GC-Cascade with the public `atlantic-cc` package) | CPU dedup and decontamination; their extractions are `corpus-gc-llm` and a `corpus-baselines` cell (GC-LLM about 2.5e5 TPU chip-hours, planner estimate) |
| Reproduced baselines (Section 5) | `corpus-repro-dclm`, `corpus-repro-fineweb`, `corpus-repro-nemotron` | CPU stages, edu and quality classifiers on TPU, Nemotron-CC's synthetic data (207 v5litepod-4 shards, about 26.7B generated tokens) |
| Grid labels and stores (Section 5, `fig:token-counts`) | `grid-label-rerun` | about 1,000 v6e-4 hours of WebOrganizer labelling for the eight corpora |
| Pretraining (Section 5, natural mix) | `train-natural-rerun`, `train-grid-rerun`, `train-domain-grid-rerun`, then `train-eval-rerun`, `mmlu-eval-rerun`; swarms and fits `olmix-swarm-rerun`, `olmix-fit-rerun` | natural arms 3.3e22 FLOPs (225 cells), general arms 2.6e22 (175), MMLU-domain arms 2.7e22 (378), seven swarms about 7.7e21 |
| Released-data baselines (alt-baselines appendix) | `corpus-baselines`, `alt-corpus-atlantic`, `alt-train-released`, `alt-eval-released`; the released DCLM-baseline and Nemotron-CC Olmix arms are `train-grid` cells | released arms 2.2e22 FLOPs (150 cells) |
| Single-Spec (High Quality) | `corpus-gc-llm`, `corpus-dedup`, `corpus-decon`, `corpus-tokenize`, `grid-label`, `olmix-swarm`, `olmix-fit`, `train-grid` | its 37 cells and swarm |
| Classifier cascade (Section 4) | `classifier-train`, `classifier-rescore`, `planner-matrix`, `arch-benchmark` | about 1,988 v6e and 572 v4 chip-hours to retrain; TPU minutes per model to re-score |
| Curator distillation (Section 3) | `teacher-data`, `sft-distill` | about 1,900 v5p chip-hours of SFT, plus the teacher data (about $2,000 of API in the original run) |
| Judges (Sections 3 and 6) | `benchmark-rejudge`, `extraction-external` | about 11,000 judge calls (about $200-300) for `tab:extraction-benchmark`; about $82 for `tab:hallucination-1k` |
| Ablation corpus and arm | `fx-corpora` (archival), `fx-train`; the other three arms are `train-grid` cells | CPU re-extraction of about 80.7M documents; 3.1e21 FLOPs (23 cells) |
| App K continued pretraining | `domain-cpt` | about 5e21 FLOPs; archival code |
| App L WARC-scaling grid | `train-warc-scaling` | 1.01e22 FLOPs for the 299 fit runs; 2.3e20 FLOPs for the 38 runs of `fig:scaling_pool_results` |
| Seed spot-check | `seed-spotcheck`, `seed-spotcheck-eval` | 35 runs: DCLM, GC-LLM and GC-Cascade at 157M x {1e17, 3e17, 9e17} FLOPs, seeds 0-3, on v4-8 in us-central2; about 1.6e19 FLOPs, 130 v4 chip-hours of training plus 50 of evaluation, about 90 GB of temporary storage |

The seed spot-check measures run-to-run spread on the cheapest grid cells. It ran on 2026-11-05, and
`python sections/sec5_pretraining/recompute.py seed-spotcheck --root ROOT --out FILE` summarizes it
(`sections/sec5_pretraining/cache/seed_spotcheck/`):

- Across the 4 seeds of a cell, the SD is 0.002-0.022 for Olmix-51 bpb, 0.0004-0.012 for Paloma macro bpb and
  0.003-0.035 for Uncheatable macro loss.
- Every gap between an arm and DCLM in the paper's runs has the sign of the 4-seed mean gap, except GC-LLM at 9e17
  on Olmix-51 (paper -0.004, seed mean +0.001; both inside the seed noise).
- Seed 0 reproduces the paper's DCLM runs bit for bit (same TPU type and region). The paper's GC-LLM and
  GC-Cascade runs used other TPU types; seed 0 differs from them by at most 0.022 in Olmix-51 bpb, the size of
  the largest seed SD.

Before it, a spike reproduced one 157M training cell (all 61 evaluation metrics bit-equal to the paper's run), one
olmo_bpb evaluation and one Olmix re-solve bit for bit, so the stack is deterministic given the seed, TPU type and
data.

API spend and paid GPU time need the maintainer's approval for each run.

## The Iris bridge

Each section's `configs/<family>.yaml` names its Marin pin (`marin`), an as-run entry point in that tree, the
artifacts it recomputes, the tier, its resources and one cell per job. `src/generative_curation/bridge/site.yaml`
maps each pin to its ref and submodule checkout (`paper-asrun`: `third_party/marin`; `rerun-asrun-20261201`:
`third_party/marin-rerun`) and sets the cluster, the per-region buckets, the W&B project and the output root,
`{bucket}/tmp/ttl=30d/gencur_repro/<family>/`; pass `--site FILE` to use another.

```bash
uv run gencur recompute fig:main-results --tier 1 --dry-run                  # the plan and every family's jobs
uv run gencur recompute fig:main-results --tier 1 --family olmo-bpb-rerun --dry-run
```

The dry run prints the registry's plan and compute estimate, then each family's Marin pin and checkout, its entry
point, what its output is compared with, its `BLOCKER` if any, and one `iris job run` command per cell. Submitting is not wired in: without
`--dry-run` the command exits 2. To run a family, copy its printed commands and run them from the repo root,
with the family's submodule checked out ([provenance.md](provenance.md#the-submodules)) and `HF_TOKEN` and
`WANDB_API_KEY` set. Jobs read and write in their cell's region.

A family's `runner` is `iris` (it has cells), `external` (APIs, external GPUs or a laptop; nothing to submit) or
`archival` (its code is Ray-era or lost and does not run from the pinned tree; it ships as pointers and configs).

**Blockers.** A family's `blocker` field states what still stops it from running as specified: a driver that
would write into the paper's own paths, a cell list that still needs expanding, an input that must first be staged
in-region, or an approval. The dry run prints it above the jobs; resolve it before submitting any of them. The test
suite checks that every family without a blocker writes only under its output root.

## Without Iris

`gencur launch` runs one cell of a recompute family on the current machine: a TPU VM, a GPU host or a CPU box. It
runs the same command the family's Iris job would run, from the same pinned Marin checkout, after the same
environment sync (`uv sync --frozen --all-packages --no-dev --extra tpu|gpu|cpu`), with every output under
`--output-root`:

```bash
git submodule update --init --depth 1 --filter=blob:none third_party/marin-rerun
uv run gencur launch train-natural-rerun dclm-nat-1e17-d512-b8 --accelerator tpu --tpu-type v4-8 \
    --output-root gs://YOUR-BUCKET/gencur --wandb-mode offline_no_sync --setup --dry-run   # drop --dry-run to run
```

The cell names are those of `sections/*/configs/<family>.yaml`. The as-run code is not edited. A small
`sitecustomize` (`src/generative_curation/launch/shim/`) adjusts only what does not hold off Iris:

| Option | Effect |
|---|---|
| `--data-root DIR` | reads the cell's inputs from `DIR` instead of the region's bucket; `DIR` holds the same `tokenized/...` paths (training caches and the Paloma, Uncheatable Eval and LIMA validation caches) |
| `--accelerator gpu\|cpu` | turns the training child's TPU request into a GPU or CPU one and skips the GCS region guards |
| `--tpu-type` | the TPU slice, which the child reads from `TPU_TYPE` (it assumes `v4-8` otherwise) |
| `--wandb-mode` | replaces the command's W&B mode, e.g. `offline_no_sync` without a W&B key |

On a TPU VM in the paper's region with access to its buckets, nothing else changes: the run reads the paper's
caches and writes under the output root. `HF_TOKEN` must be set for the gated Llama 3 tokenizer.

On a GPU host, `--extra gpu` installs the pinned `jax[cuda13]` wheels, which ship the CUDA runtime, cuDNN and NCCL as
Python packages, so the only system requirement is an NVIDIA driver recent enough for CUDA 13 (580 or newer). The
first sync downloads several GB; set `UV_CACHE_DIR` and `UV_LINK_MODE=hardlink` on a scratch disk to keep one copy.

**Checked.** `train-natural-rerun dclm-nat-1e17-d512-b8` (157M parameters, 1e17 FLOPs) launched this way on a v4-8 in
us-central2 reproduced the paper's run bit for bit: all 60 final evaluation metrics, including Paloma macro loss
4.44950008 and Uncheatable Eval macro loss 4.65091609, and the 143,491,072 tokens trained.

**Hosts without the paper's caches.** Three opt-in options train a cell's model, optimizer and budget on other data,
so such a run does not reproduce a paper number: `--train-cache DIR` replaces a natural cell's training component
with a Levanter cache, `--no-validation` drops the validation sets, and `--tokenizer NAME` swaps in a tokenizer with
the same vocabulary (`marin-community/marin-tokenizer` is a public copy of the Llama 3 tokenizer). Build a cache from
text files with the Marin checkout's environment:

```bash
cd third_party/marin-rerun && uv sync --frozen --all-packages --no-dev --extra gpu
.venv/bin/python ../../src/generative_curation/launch/build_cache.py --input '/data/raw/*.parquet' \
    --cache-dir /data/marin/tokenized/my_corpus --tokenizer marin-community/marin-tokenizer
cd ../.. && uv run gencur launch train-natural-rerun cascade-nat-1e17-d512-b8 --accelerator gpu \
    --output-root /data/out --data-root /data/marin --train-cache /data/marin/tokenized/my_corpus --no-validation \
    --tokenizer marin-community/marin-tokenizer --wandb-mode offline_no_sync --allow-missing-secrets
```

**Checked on a GPU.** This recipe ran `cascade-nat-1e17-d512-b8` on one NVIDIA RTX A6000 (48 GB) with the public
[Atlantic-CC sample](https://huggingface.co/datasets/marin-community/Atlantic-CC-Sample) (75,330 documents) as the
corpus. The cache built in 6 minutes, and all 4,379 steps (143,491,072 tokens) trained in 74 minutes, ending with a
checkpoint and a Hugging Face export under the output root. Without validation sets the as-run child has no final
evaluation to record, so it logs an error and writes no results summary or `DONE` marker; the checkpoint and the
export are the run's outputs.

The same recipe on a v4-8 TPU, inside an Iris job, built a byte-identical cache and trained on the same batches in
12 minutes. The two runs' training losses differ by 0.0003 at step 0 and by 0.007 per step on average afterwards,
against a typical step-to-step change of 0.30; only 9 of 4,379 steps differ by more than 0.05, each an isolated
batch. Over the last 500 steps the mean loss is 3.3531 on the GPU and 3.3560 on the TPU, 0.09% apart.
