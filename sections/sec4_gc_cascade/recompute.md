# Section 4: recomputing the cached inputs

Tier 0 renders from `cache/planner/planner_series.json`. Each tier below rebuilds the one above it.

## Tier 1: the planner series from the planner matrix (CPU, exact)

The series is the output of the planner's `gen_data.js` over the 118 MB planner matrix
(`pipeline_matrix_100k.json`, layer 2 row `L2-009`), with Marin's `pipeline_planner/web/engine.js` at
`lpv11-8m-as-run` (`d3ebceb6bc`) and its bootstrap at `B = 2` (the lost `engine_fast.js` was that one-line change;
the bootstrap only sets confidence bounds the series does not store). `gen_data.js` is in the author's
`fastpipe_tradeoff_figs` folder (layer 2 row `L2-010`); the 14 saved `pipeline_config-*.json` it also reads are
frozen in `cache/planner/pipeline_configs/` and feed only the series' `saved` block, which no artifact uses.

`gen_data.js` loads `engine_fast.js` from its own directory, the matrix from `ROOT + "web/data/"` (a Marin
checkout path at the top of the script) and the saved configs from `$HOME/Downloads/`, and writes
`planner_series.json` next to itself. With `engine_fast.js` = `engine.js` with `B = 1000` changed to `B = 2`:

```
node --max-old-space-size=2560 gen_data.js
```

The output is byte-identical to the cached series (md5 `9e042e2f39cadd7f130d74383a59364c`): 4.4 min, 0.6 GB peak
RSS, node v23.11.0.

## Tier 2: the matrix, the scores and the classifiers (CPU, then TPU)

- **Matrix from scores** (CPU, about 6 min as an Iris job): Marin `pipeline_planner/precompute_pipeline_matrix.py`
  over `gs://marin-us-east5/documents/extractor_compare/high_quality_200warc/{sample_100k_scored, target_lpv11,
  model_scores, clf_text_resiliparse_rs}`.
- **Scores from models** (TPU minutes per neural model; exact on the same TPU type): Marin
  `score_{fasttext,modernbert,pooled}_useful.py` over the 99,996 pages, with the 22 encoder checkpoints
  (`gs://marin-us-east5/checkpoints/modernbert-useful/`) and the 5 FastText models. Two printed F1 cells sit within
  5e-5 of a rounding boundary (`text_ettin68_10M_c1024` 0.870507, `text_ettin68_10M` 0.873541), so a re-score on
  another TPU type can change a printed digit. The three deployed models and their inference code are released
  with Atlantic-CC.
- **Models from data** (statistical): 22 Levanter runs, about 1,988 v6e and 572 v4 chip-hours, plus 5 CPU FastText
  trainings, from the training shards under `gs://marin-us-central2/classifiers/useful_fasttext_lpv11/`.
- **Throughputs**: the `arch_inference` (TPU v6e-4) and `model_timing` (CPU) benchmark JSONs, cached in
  `cache/arch_inference/` and `cache/model_timing/`.

None of the Tier 2 work runs from this repository yet; it runs at the pinned Marin snapshot.
