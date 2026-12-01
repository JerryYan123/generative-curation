# Section 5: recomputing the inputs

`gencur recompute <id> --tier 1|2 --dry-run` prints each artifact's plan and its bridge families
(`configs/<family>.yaml`). Section 5's figures plot the c075 corpora (GC-Cascade, GC-LLM, Resiliparse) and the
reproduced baselines (DCLM, Nemotron-CC and Nemotron-CC (org), FineWeb, FineWeb-Edu), which ran from the
`rerun-asrun-20261201` Marin pin (`third_party/marin-rerun`); the families named `*-rerun`, `corpus-*-c075` and
`corpus-repro-*` run from it. The Single-Spec (High Quality) arm, the released-data baselines and the ablation arms
ran from the `paper-asrun` pin (`third_party/marin`). The snapshot rebuilds are small GCS and W&B reads
(`tools/snapshot`, maintainers).

## Tier 1: intermediates to cache

| Input | How | Family | Compute |
|---|---|---|---|
| Olmix-51 records (`fig:main-results`, the GC arms of `fig:single_spec`) | olmo_bpb re-evaluation of each plotted checkpoint (`experiments/scaling_law_sweeps/olmo_bpb/run_olmo_bpb_eval.py`), then the as-run loader dumped as records (`cache/rerun_dec1/olmix51_records_*.json`) | `olmo-bpb-rerun` (150 checkpoints) | about 16 min per checkpoint on a v4-8; exact on the same TPU type |
| Single-Spec (High Quality) records | as above | `olmo-bpb` (paper pin) | as above |
| Uncheatable Eval (`fig:main-results-uncheatable`) | re-read each run's completion record, `gs://marin-us-central1/metadata/data_curation_10k_natural_results/<stem>.json`; the evaluation ran inside training, so there is no as-run re-scorer | `uncheatable` (archival) | seconds of small GCS reads |
| MMLU rollup (`fig:domain-comparison-*`) | MMLU 5-shot (`mmlu_sl_verb`) on each domain-arm checkpoint, then `consolidate_model_evals` on Iris (the per-run `results.json` are about 228 MB each); the FineWeb-Edu natural row is the released dataset's | `mmlu-rerun` (378 checkpoints); `mmlu` (paper pin, FineWeb-Edu natural) | about 400 evaluations; exact on the same TPU type |
| Olmix mixtures | re-solve each mixture from its stored fit with the as-run solve (Single-Spec and released arms) | `olmix-resolve` | a small CPU job per mixture |

Each Tier 1 cell evaluates the paper's checkpoint `gs://<bucket>/checkpoints/isoflop-curation/<run>/hf/step-<N>`
in the region of the bucket that holds its evaluation, with `N` the planner's last step, and writes under the
site's output root.

## Tier 2: from scratch

Retrain the 157M/998M/2.9B grid (25 cells per arm: 157M x 11, 998M x 8, 2.9B x 6 budgets) with
`run_curation_train_standalone.py` and the AdamH recipe of `tab:adamh-formulas`. Every training cell runs the
as-run child unmodified (`injob/train_redirected.py` only moves its checkpoint root under the output root), in a
region that holds the arm's training data. Results are statistical (TPU nondeterminism, mixed TPU types).

| Step | Families (rerun pin unless noted) | Scale |
|---|---|---|
| c075 corpora | `corpus-gc-cascade-c075` (rdedup c075, decon v4, tokenize), `corpus-gc-llm-c075` (c075 re-judgement of the GC-LLM extraction's MinHash components, decon v4), `corpus-resiliparse-c075` (c075 dedup of the full Resiliparse extraction, decon v4, tokenize); the GC-LLM extraction itself is `corpus-gc-llm` and the Resiliparse extraction a `corpus-baselines` cell (paper pin) | CPU; the GC-LLM extraction about 2.5e5 TPU chip-hours (planner estimate) |
| Public-package equivalent | `atlantic-cc-dedup` (external): GC-Cascade c075's dedup with `atlantic-cc dedup` (byte-identical in the package's parity check) and its decon with `atlantic-cc decon` | CPU |
| Reproduced baselines | `corpus-repro-dclm`, `corpus-repro-fineweb` (FineWeb and FineWeb-Edu), `corpus-repro-nemotron` (organic, plus 207 synthetic-data shards on v5litepod-4) | CPU and TPU; Nemotron-CC's synthetic data is about 26.7B generated tokens |
| Grid labels and stores | `grid-label-rerun` (eight corpora: tokenize, label, merge, store, verify) | about 1,000 v6e-4 hours of labelling |
| Swarms and fits | `olmix-swarm-rerun` (seven 363-run swarms), `olmix-fit-rerun` (13 fits per corpus: 12 MMLU-domain and the general olmix_exact fit) | about 1.1e21 FLOPs per swarm |
| Natural arms | `train-natural-rerun` (eight corpora, plus Atlantic-CC (released) for the alt-baselines appendix), then `train-eval-rerun` | 225 cells, 3.3e22 FLOPs |
| General Olmix arms | `train-grid-rerun` (seven grid corpora; lambda 0.01, R 30B, k 20), then `train-eval-rerun` | 175 cells, 2.6e22 FLOPs |
| MMLU-domain arms | `train-domain-grid-rerun` (three per corpus; lambda 0.05, R 100B, k 20; 157M and 998M up to 3e20), then `mmlu-eval-rerun` | 378 cells, 2.7e22 FLOPs |
| Single-Spec (High Quality) | `corpus-gc-llm`, `corpus-dedup`, `corpus-decon`, `corpus-tokenize`, `grid-label`, `olmix-swarm`, `olmix-fit`, `train-grid` cells (paper pin) | 37 cells, see the dry run |
| Seed spot-check | `seed-spotcheck`, then `seed-spotcheck-eval` (paper pin) | 35 runs |

Several of these families carry a blocker, which the dry run prints above their jobs. The main ones:

- The reproduction stages write fixed 30-day stage roots (`gs://marin-us-central2/tmp/ttl=30d/<corpus>_repro`)
  that have no prefix flag; the paper's intermediates there expire in December 2026. Some Nemotron-CC steps (prepare,
  the classifier jobs, kenlm, the threshold calibration, the synthetic-data post-processing) are named but not
  specified as cells, because their exact invocations were not recorded.
- The Resiliparse c075 dedup driver writes `{bucket}/documents/<output-name>/`, outside the output root (the cells
  use a fresh name). GC-LLM c075's re-judgement writes in place under its tree, so the paper tree's `normalize/` and
  `fuzzy/` must be copied under the output root first, and its decon needs the 8M pool's reference lists mirrored
  from us-central2 into us-central1.
- Swarm children write `{bucket}/checkpoints/olmix-swarm/<run>-gencur/`, and the swarm evaluators write
  `metadata/olmix_swarm_{bpb,mmlu}/`, the prefixes `run_olmix_fit` reads, so a retrained swarm cannot be evaluated
  and refitted without overwriting the paper's swarm evaluations. `olmix-fit-rerun` refits from the paper's stored
  swarm evaluations instead; its MMLU fits read about 79 GB of per-run outputs, which must be mirrored into the fit
  region first.
- The training and swarm families read the paper's grid stores and tokenized caches, not the ones the corpus
  families rebuild. To train on a refit, vendor it first (`experiments/data_mixing/vendor_olmix_mixture.py`).

The seed spot-check measured run-to-run spread on the cheapest cells of the paper-pin arms (DCLM, GC-LLM and
GC-Cascade before c075) at 157M x {1e17, 3e17, 9e17} with seeds 0-3 on v4-8. It ran on 2026-11-05; its summary is
`cache/seed_spotcheck/seed_spotcheck_2026-11-05.json`, written by

```
python sections/sec5_pretraining/recompute.py seed-spotcheck --root ROOT --out FILE
```

where `ROOT` is the site's output root. Its 70 result files are kept in layer 2 [L2-090, L2-091], in the same
layout; the checkpoints stay under the run's temporary prefix and expire with it.

## Corpus commands with the public atlantic-cc package

The package (github.com/marin-community/atlantic-cc, tag `v1.0` = `05015dfe7a`, Python 3.12; install with
`uv sync --extra gcs` in a checkout) rebuilds GC-Cascade c075's dedup from the fused cascade's kept files, in
us-central2:

```bash
KEPT=gs://marin-us-central2/documents/fast_curation/lpv11_fastpipe_v2_1_fused-2a076ddfcb/kept/
POOL=gs://marin-us-central2/documents/atlantic_cc_dclm_pools/manifests/400m-1x.warc_hashes.txt
atlantic-cc dedup init --run-root $RUN --output-root $OUT --kept $KEPT --warc-hashes $POOL --expect-files 10364
atlantic-cc dedup worker --run-root $RUN --cpus 16 --memory-gb 60   # on each of N hosts; or `dedup run` on one
atlantic-cc dedup verify --run-root $RUN
```

`$RUN` must be a `gs://` prefix (workers coordinate through conditional writes). The output equals the paper's
`deduped_c075/` (334 files, 82,354,319 documents) byte for byte. Decontamination (`atlantic-cc decon mark` and
`filter-pool`, or `decon filter --kind dedup --bloom filter.bin`) applies the packaged drop hashes; it needs the 8M
run's bloom (`<8M pool>/decon_v4/bloom-full-val/filter.bin`), because the shipped `eval_hits.npy` is complete only
for text the 8M mark pass saw. The package applies to GC-Cascade only: GC-LLM's and Resiliparse's records are not
the cascade's kept parquet and carry no `doc_id`.
