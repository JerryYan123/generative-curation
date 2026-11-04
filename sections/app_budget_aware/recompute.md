# Budget-aware appendix: recomputing the inputs

## Tier 1 (CPU)

- **Fit.** Run the vendored V3 script with `--refit` on `cache/fit/warc_scaling_streamlined.csv` (basin-hopping
  seed 0, 100 restarts, L-BFGS-B inner). It needs the author's `scratch/plots/fit_muennighoff_v2.py` and
  `fit_muennighoff.py` on the path (backed up, not vendored). About 4 min on 2 threads; the parameters come out
  bit-equal to `fit_params_V3.json`.
- **Bootstrap.** `scratch/plots/PLANNING_SANDBOX/bootstrap_trust_regions__optionB.py` (backed up): B=100 row
  resamples, seeds 0-99, 75 restarts each, about 5 CPU-hours. Basin agreement across machines is not verified, so
  the B=100 npz ships.
- **Run summaries.** GCS `metadata/data_curation_warc_scaling_results/` with `timeCreated <= 2026-05-26T09:33:10Z`;
  the HQ 3e19 cell takes its final eval from its `eval_metrics.jsonl` (`cache/fig10/patches.json`). The gold CSV
  is `export_csv.py` as of 2026-05-25T08:29Z (running it today adds 5 later rows).

## Tier 2 (TPU)

Retrain the 299 fit runs (100 to 3,000-WARC pools, three specs; 1.01e22 FLOPs) and the 38 runs of Figure 11
(2.3e20 FLOPs) with `launch_warc_scaling_sweep.py`. Their tokenized caches (about 764 GB) are not backed up, so
the specs' corpora must be re-tokenized from the deduplicated documents first. Results are statistical.
