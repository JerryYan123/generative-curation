# Section 6: recomputing the cached inputs

Tier 0 aggregates the per-page statistics in `cache/`. Tier 1 rebuilds them on a CPU from the paper's predictions,
texts and judge runs (layer 2 rows in brackets), with the as-paper scorers in `src/generative_curation/metrics/vendored/`.
Each Tier 1 command checks itself against the published numbers before it writes. Tier 2 regenerates those
predictions, texts and judgments; it needs GPUs, TPUs or paid APIs and is described, not run, here. Its bridge
families are `wmb-qwen-extract` (TPU), `grid-label` (TPU; the paper-pin corpora's stores) and `extraction-external`
(APIs and external GPUs), in `configs/`, and `grid-label-rerun` (TPU; the eight corpora of `fig:token-counts`), in
`sections/sec5_pretraining/configs/`.

## `tab:extraction-main`

**Tier 1** (exact; needs jieba 0.42.1 and rouge-score 0.1.2, the `t1-cpu` extra, whose dictionary and n-gram code
fix the tokens):

```
python -m generative_curation.metrics.extraction_scoring devset \
  --set412 final_table/set412.json --gold-md marin_devset_1934_html/gold_md \
  --run "Trafilatura=final_table/preds/trafilatura_txt.json" ... --out devset_page_scores.json.gz
python -m generative_curation.metrics.extraction_scoring webmainbench --gold webmainbench.jsonl \
  --run "GLM-5.3=lpv11_glm-5.3_7809/html_dir_7809_twostage_1.jsonl.gz" ... --out webmainbench_page_scores.json.gz
```

Inputs: the devset golds and `set412` [L2-022], the predictions of all eight devset systems [L2-023, L2-025, L2-045],
the WebMainBench golds (`opendatalab/WebMainBench`, `convert_main_content`) [L2-028], the four LLM runs
[L2-026, L2-045] and MinerU-HTML's predictions [L2-088] (from its harness run, [L2-089], whose per-page scores they
reproduce). The `--run` labels and paths of the cached files are in their `source` fields. On one core: 7 min for
the devset, about 30 min for WebMainBench, under 1.2 GB. Every page's counts are checked against the harness's
own floats; the outputs equal the cached files.

**Not recomputable here:** the WebMainBench F1/P/R of Trafilatura (2.0.0 defaults), Resiliparse (0.15.2 defaults)
and the fork (markdown defaults) through the MinerU-HTML harness, whose runs were lost, and MinerU-HTML's P/R and
per-page outputs, which are on another cluster [L2-029]. Rerunning the three rule-based extractors on WebMainBench
is CPU work (minutes each) once the MinerU-HTML harness commit is pinned.

**Tier 2:** re-extract with Qwen3-8B (TPU, about 130 v6e chip-hours for WebMainBench; family `wmb-qwen-extract`,
which first needs the WebMainBench HTML shards staged in the job's region), GPT-OSS-120B (Together API), GLM-5.3 (a
private router), MinerU-HTML and ReScraper (GPUs; the ReScraper rows used the authors' released code on an H200
for the devset and 4 A6000s for WebMainBench). The non-TPU rows are family `extraction-external`. Statistical.

## `tab:srs-grid`

**Tier 1** (exact, about 1 min, 0.8 GB):

```
python -m generative_curation.metrics.srs_counts --intersect1k lpv11_hallucination/intersect1k --out srs_cross_counts.json
```

Input: the intersect-1k sample, its extraction arms and WRAP caches [L2-030, L2-045]. Each cell must round to its
published 3-place score. The WARC-cluster bootstrap SDs (2,000 resamples, seed 0) come from the vendored
`srs_grid.srs_bootstrap` (7.5-22 min); the table prints none. They also feed claim C43:

```
python sections/sec6_analyses/recompute.py tab3-bootstrap --intersect1k INTERSECT1K_DIR
```

It keeps its progress in `--work` (default `.cache/recompute/sec6`) and stops after `--max-tasks` cells; rerun the
same command until it reports completion.

**Tier 2:** WRAP rephrasing (3 models x 4 styles x 1,000 pages) and the spec extractions with GLM-5.3 and
GPT-OSS-120B (APIs and external GPUs; family `extraction-external`). Statistical.

## `tab:hallucination-1k`

**Tier 1** (exact, seconds):

```
python -m generative_curation.metrics.hallucination_merge --runs lpv11_hallucination \
  --sample lpv11_hallucination/intersect1k/input/sample_with_resiliparse.jsonl.gz --out page_findings.json
```

Input: the raw judge runs (dev-100, rest-900 and two retry passes per arm) [L2-031, L2-045].

**Tier 2:** re-judge the seven arms with `gemini-3-flash-preview` (judge prompt v11 after the trigram pre-filter;
about $82 for the six paper arms; family `extraction-external`). Statistical, and the judge is a preview model.

## `fig:token-counts`

**Tier 1** (exact, seconds): re-tally the topic tokens from the eight rerun grid-store artifacts and the topic
names (`gs://marin-<region>/datakit/store/<corpus>_10k_gridv1/.artifact.json`, each read in the one region the rerun
script names, and `gs://marin-us-central1/metadata/grid_v1/dclm_10k/distribution.json`), frozen in
`cache/fig6_rerun/sources/` with their GCS generations; every object was created before the 2026-11-30T15:09Z run.
`tests/test_token_counts_tally.py` runs the script's own tally step, patched as `plot_fig6_rerun.py` patches it, over
the frozen copies.

**Tier 2:** re-label the eight rerun corpora with WebOrganizer and the as-run `grid_label.py` (2,000-character
windows; the model revision is unpinned), about 1,000 v6e-4 hours; family `grid-label-rerun`
(`sections/sec5_pretraining/configs/`, rerun pin), which writes every label table and store under its output root
(`--output-base`). Statistical.

## Claims

- **C22**, the extractor ROUGE-5 numbers: re-extract the lpv11 dev and test splits with the as-run extractor builds,
  then score them. The extraction step runs in a resiliparse 1.0.9 environment (`RESILIPARSE_PYTHON` below):

  ```
  RESILIPARSE_PYTHON sections/sec6_analyses/recompute.py claim22-extract --benchmark CR_BENCHMARK_DIR
  python sections/sec6_analyses/recompute.py claim22-score --benchmark CR_BENCHMARK_DIR --split dev
  python sections/sec6_analyses/recompute.py claim22 --benchmark CR_BENCHMARK_DIR
  ```

- **C41**, URL coverage: containment over the 300-WARC key sets (DuckDB, the `t1-cpu` extra):

  ```
  python sections/sec6_analyses/recompute.py claim41 --keys KEYS_SMALL_DIR
  ```

Each writes a parity record to `.cache/recompute/results/` and exits 1 if any check is a `diff`.
