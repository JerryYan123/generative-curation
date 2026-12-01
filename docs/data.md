# Data

Three layers of inputs, one per tier:

| Layer | Holds | Where | Size |
|---|---|---|---|
| Tier 0 cache | every input of every artifact and claim, plus the paper's own files | in the repo: `sections/<section>/cache/` and `references/` | about 26 MB |
| Layer 2 | the Tier 1 intermediates: per-page predictions and scores, judge runs, sidecars, the planner matrix, backed-up scripts | a private GCS layer; its manifest is maintainer-only | 91 rows |
| Tier 2 inputs | checkpoints, grid stores, classifier checkpoints and training shards, tokenized caches | the paper's own GCS paths, named in `sections/*/configs/*.yaml` and `sections/*/recompute.md` | TB scale |

Nothing is on Hugging Face or in GitHub release assets. Tier 0 needs no network.

## The Tier 0 cache

Each section's inputs live under `sections/<section>/cache/`, with one `MANIFEST.tsv` at the cache root. The
paper's own files live under `references/`, with their own `MANIFEST.tsv`:

- `references/img/`: the figure PDFs of the paper, with PNG twins under `img/png/`;
- `references/tex/`: LaTeX from the paper's source, as `sections/`, `appendix/` and `blocks/` (the table and figure
  blocks the byte checks compare with).

They come from the export snapshot of the paper's source that the registry's `paper` block names (version `nov3`,
snapshot `20261103T1247`). Each output in the registry is pinned by the md5 of the paper's file, and its
`reference` path points at that file here.

An artifact's `inputs` in the registry name cache files or directories. Before rendering, each one is checked
against the nearest `MANIFEST.tsv` at or above it: a file must be listed with its exact size and sha256; a
directory must hold exactly the files its manifest lists under it.

### `MANIFEST.tsv`

Tab-separated, one row per file, sorted by path, under this header (`generative_curation.cache` reads and writes
the format). Provenance fields that do not apply are empty.

| Column | Content |
|---|---|
| `path` | the file, relative to the manifest's directory |
| `bytes` | its size |
| `sha256` | its sha256 |
| `source_uri` | where it came from (forms below) |
| `gcs_generation` | the GCS object generation that was read |
| `gcs_time_created` | the GCS object's `timeCreated` |
| `wandb_run_id` | the W&B run (or runs) read |
| `wandb_created_at` | the W&B run's `created_at` |
| `local_mtime` | a local file's modification time |
| `git_state` | a local file's git state: a commit, or `untracked` |
| `asof` | the snapshot cutoff: only objects or runs that existed at that time were kept |
| `tool` | what produced the file |
| `tool_commit` | the commit of that tool |
| `used_by` | the LaTeX labels and claim ids that read the file, separated by `; ` |

`source_uri` takes one of these forms:

- `gs://bucket/path` for a GCS object, read at the recorded generation;
- `wandb:entity/project` for W&B run metadata (the runs in `wandb_run_id`);
- `github:`, `hf:` for a GitHub comment or a Hugging Face file;
- `<alias>:path`, where the alias is a source named in `BUNDLE.json`: `nov3-export` (the paper's source export),
  `marin` (the as-run Marin tree), `small-rephraser`, `chatnoir-resiliparse` (the extractor fork) and `downloads`
  (the author's local working files, backed up privately);
- a short description for a file derived from other cache files, such as a GCS listing or a claims snapshot.

### `BUNDLE.json`

At the repo root. It pins the whole Tier 0 bundle:

| Field | Content |
|---|---|
| `bundle_version` | the bundle's version, `2026-11-03.1` |
| `paper_revision` | the paper revision and the export snapshot the references come from |
| `source_aliases` | what each `source_uri` alias stands for |
| `layer2` | where layer 2 lives (`gcs`), its manifest (private, maintainer-only) and its row count |
| `manifests` | the sha256 of every `MANIFEST.tsv`, keyed by path |
| `deferred_labels` | labels whose inputs are not final; empty |

Every manifest's sha256 must equal its pin:

```bash
shasum -a 256 references/MANIFEST.tsv sections/*/cache/MANIFEST.tsv
```

## Layer 2

Tier 1 commands read intermediates that are too large or too sensitive for the repo: per-page extraction outputs,
judge results, the 118 MB planner matrix, timing sidecars and the scripts that never lived in a repository. They
are on a private GCS layer whose manifest is maintainer-only. `recompute.md` files and Tier 1 code cite rows of
that manifest as `L2-NNN`. Commands take those inputs as arguments (`--intersect1k DIR`, `--matrix FILE`, ...), so
they run on any copy with the same bytes.

## Tier 2 inputs

Tier 2 starts from the paper's stored artifacts on GCS, read in their own region. The bridge's family files name
each one per cell: for example, paper checkpoints under
`gs://marin-<region>/checkpoints/isoflop-curation/<run>/hf/step-<N>`, the grid stores under
`datakit/store/<corpus>_10k_gridv1/`, the classifier checkpoints under
`gs://marin-us-east5/checkpoints/modernbert-useful/` and their training shards under
`gs://marin-us-central2/classifiers/useful_fasttext_lpv11/`. Some caches were not backed up, such as the tokenized
100- to 3,000-WARC pools of App L; the families that need them say so in their blocker.

## Section 5 corpora and runs

Section 5 and its appendices train on eight corpora built from the 10,364 WARCs of the DCLM 400M-1x pool. Their
documents, tokenized caches, grid stores, runs and evaluations stay on the project's GCS; this repository ships the
recipes that build them (the bridge families, [reproducibility.md](reproducibility.md#tier-2-from-scratch)), the
as-run code (the `rerun-asrun-20261201` pin, [provenance.md](provenance.md#the-rerun-snapshot)) and, in the Tier 0
cache, the numbers each figure was drawn from. Counts are Llama 3 tokens from each cache's `train/.stats.json`
(GC-LLM: its grid store's total); regions are those that held a copy when the runs finished (November 2026).

| Corpus | Documents | Tokens | Tokenized cache (`gs://marin-<region>/tokenized/`) | Grid store (`datakit/store/`) |
|---|---:|---:|---|---|
| GC-Cascade c075 | 82,344,888 | 103,539,122,178 | `atlantic_cc_400m_1x_v1_10364warcs-eef2f94f0d` (us-central2) | `gc_cascade_c075_10k_gridv1` (us-central1, us-east5, us-east1) |
| GC-LLM c075 | 83,439,514 | 128,306,662,707 | none (grid-only corpus) | `gc_llm_c075_10k_gridv1` (us-central1, us-east5, us-east1) |
| Resiliparse c075 | 320,604,605 | 387,530,349,605 | `resiliparse_c075_decon_10364warcs-eef2f94f0d` (us-central2) | `resiliparse_c075_10k_gridv1` (us-central2) |
| DCLM (reproduced) | 7,121,733 | 9,474,936,557 | `dclm_400m_1x_repro-361714b` (us-central2, us-central1, us-east5) | `dclm_repro_10k_gridv1` (us-central1, us-central2) |
| Nemotron-CC (reproduced, organic + synthetic) | 151,277,213 | 95,246,536,426 | `nemotron_400m_1x_repro_full-04cca83` (us-central2) | `nemotron_repro_full_10k_gridv1` (us-central1, us-east5, us-east1) |
| Nemotron-CC (org) (reproduced) | 86,364,938 | 69,179,291,184 | `nemotron_400m_1x_repro_org-04cca83` (us-central2) | `nemotron_repro_org_10k_gridv1` (us-central1, us-east5, us-east1) |
| FineWeb (reproduced) | 68,911,557 | 44,754,216,144 | `fineweb_400m_1x_repro-6d06210` (us-central2, us-central1, us-east5) | `fineweb_repro_10k_gridv1` (us-central1, us-central2, us-east5, us-east1) |
| FineWeb-Edu (reproduced) | 3,828,939 | 3,894,991,324 | `fineweb_edu_400m_1x_repro-6d06210` (us-central2, us-central1, us-east5) | `fineweb_edu_repro_10k_gridv1` (us-central1, us-east5) |
| Atlantic-CC (released), filtered to the pool | 13,186,688 | 23,475,610,169 | `atlantic_cc_released_10364warcs-eef2f94f0d` (us-east5) | none |

- **Documents.** GC-Cascade c075: `gs://marin-us-central2/documents/atlantic_cc_dclm_pools/400m-1x/` (the Atlantic-CC
  DCLM 400M-1x pool; it equals the HF dataset `commoncrawl/atlantic-cc-400m-1x-v1.0` minus its contaminated split).
  GC-LLM c075 and Resiliparse c075: `deduped_c075_decon-full-val-pooldf1000-codedf100/` under
  `gs://marin-us-central1/documents/baseline_llm_pipeline_v1_1_deduped/10364warcs/` and
  `gs://marin-us-central2/documents/baseline_resiliparse_10k_deduped/10364warcs_random/`. The reproductions'
  flattened exports: `gs://marin-us-east1/documents/dclm_400m_1x_repro/` and
  `gs://marin-us-central1/documents/{fineweb,fineweb_edu,nemotron}_400m_1x_repro/grid_flat*/`
  (`experiments/baseline_collection/grid_corpora.py` at the rerun pin lists each corpus's path).
- **Decontamination reference.** All three c075 corpora were decontaminated against the 8M Atlantic-CC pool's lists
  under `gs://marin-us-central2/documents/baseline_lpv11_fastpipe_v2_1_fused_deduped/8582115warcs/decon_v4/`
  (bloom filter, per-crawl and global drop sets, pool and code document frequencies).
- **Intermediates that expire.** The reproductions' stage outputs live under
  `gs://marin-us-central2/tmp/ttl=30d/{dclm_400m_1x,fineweb,nemotron}_repro/` (Nemotron-CC's synthetic-data stages
  also under `gs://marin-us-west4/tmp/ttl=30d/nemotron_repro/`) and expire in December 2026. The tokenized caches,
  exports and stores above are kept.
- **Runs.** Checkpoints: `gs://marin-<region>/checkpoints/isoflop-curation/<run>/hf/step-<N>`. Training completion
  records (final-step Uncheatable Eval and Paloma, tokens trained):
  `gs://marin-us-central1/metadata/data_curation_10k_natural_results/<run>.json`. olmo_bpb results:
  `gs://marin-<region>/metadata/olmo_bpb_results/<run>/results.json`; MMLU 5-shot:
  `metadata/mmlu_target_models/5shot/<run>/`. Swarms: `metadata/olmix_swarm_results/<corpus>/`, their evaluations
  `metadata/olmix_swarm_{bpb,mmlu}/`, manifests and fits `metadata/olmix/<corpus>/` (fits in us-central1;
  Resiliparse c075 in us-central2). The mixtures the arms trained on are vendored in the rerun pin's
  `experiments/data_mixing/mixtures/`.
- **Tier 0.** The numbers the current figures were drawn from are frozen, with their GCS listings, in
  `sections/sec5_pretraining/cache/rerun_dec1/` (about 0.8 MB), `sections/app_natural_mix/cache/`,
  `sections/app_alt_baselines/cache/`, `sections/app_ablations/cache/`, `sections/sec6_analyses/cache/fig6_rerun/`
  and `sections/sec1_intro/cache/fig1_panel_rerun/`.

None of the corpora is published by this repository. The Single-Spec (High Quality) corpus, the released-data
baselines (DCLM-baseline, Nemotron-CC, FineWeb and FineWeb-Edu filtered to the pool) and the ablation corpora are
the paper's earlier corpora, built from the `paper-asrun` pin.

## Rebuilding the cache (maintainers)

`tools/snapshot/` rebuilds the GCS- and W&B-derived files of the cache from the live stores and compares them
byte for byte with the cache. It is not part of the installed package and never runs in CI. It needs Google
application-default credentials and a W&B key.

```bash
uv sync --group snapshot
PYTHONPATH=src:. uv run python -m tools.snapshot rebuild --out OUT_DIR --wandb-env ENV_FILE   # or --family F ...
PYTHONPATH=src:. uv run python -m tools.snapshot verify --out OUT_DIR
```

`rebuild` writes each file under `OUT_DIR` at its cache path and a parity record per family under
`OUT_DIR/results/`; `verify` re-checks the files of an earlier rebuild. `--wandb-env` names a `.env` file holding
`WANDB_API_KEY` (default: W&B's own login). Each family keeps only what existed at its cutoff (GCS `timeCreated`;
W&B `created_at` and summary `_timestamp`), restricted to the paper's run names, and applies the overrides in
`tools/snapshot/patches.yaml`, each with its evidence.

| Family | Rebuilds |
|---|---|
| `sec5_paper_snapshot` | the olmo_bpb `results.json` files and run summaries of the paper's arms, as of the paper's compile time |
| `sec5_wandb` | the W&B run metadata and the Uncheatable Eval cache behind `fig:main-results-uncheatable` |
| `sec5_wandb_refresh_1102` | the later W&B Uncheatable snapshot of 2026-11-02 |
| `sec5_olmo_bpb_listing` | the metadata listing of olmo_bpb results that claims read |
| `sec5_mmlu_rollup` | the two MMLU rollups, as of their render times |
| `sec5_claims_snapshot` | the claims snapshot derived from the files above; runs last, on the same `--out` |
| `appk_fig10` | the 100-WARC run summaries of `fig:scaling_pool_results`, with the patched HQ 3e19 cell |
| `gcs_copies` | GCS objects frozen as byte copies, each read at its recorded generation |
| `wandb_records` | the W&B records of the three SFT runs and the 25 classifier runs |

A full rebuild reproduced 945 files byte for byte. Not rebuilt: metadata listings taken at copy time (newer objects
make them differ by design), and files that local scripts derived from other cache files.
