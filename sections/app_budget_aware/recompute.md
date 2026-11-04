# Budget-aware appendix: recomputing the inputs

## Tier 1 (CPU)

`recompute.py` runs the as-paper scripts unmodified and writes parity records to `.cache/recompute/results/`. Both
scripts and the fit helpers they import (`fit_muennighoff_v2.py`, `fit_muennighoff.py`, from the author's
`scratch/plots/`) are backed up, not vendored: layer 2 row `L2-040`.

- **Fit** (`fig:winner_regions`, `tab:scaling-fit-params`). The vendored V3 script's own refit on
  `cache/fit/warc_scaling_streamlined.csv`, the 299-row gold CSV (basin-hopping seed 0, 100 restarts, L-BFGS-B
  inner), compared bit for bit with `fit_params_V3.json`. About 4 min on 2 threads.

  ```bash
  python sections/app_budget_aware/recompute.py refit --fit-helpers DIR
  ```

  On the paper's platform (macOS arm64, numpy 2.3.5, scipy 1.17.0, pandas 2.2.2) all parameters come out bit-equal.
  On Linux x86_64 the fit lands in another basin of equal RMSE: the scripts read the CSV with pandas' default float
  parser, which is not correctly rounded and parses some cells differently per platform, and the floating-point
  paths differ. `dump-parse --csv CSV --out PARSED.json` records the values one machine parsed, and `--parsed
  PARSED.json` makes the scripts read those values elsewhere.
- **Bootstrap** (`fig:winner_regions`). `scratch/plots/PLANNING_SANDBOX/bootstrap_trust_regions__optionB.py`: B=100
  row resamples, seeds 0-99, 75 restarts each, about 5 CPU-hours. Its input is the 298-row
  `warc_scaling_streamlined__FROZEN.csv` (one HQ run fewer than the gold CSV), also row `L2-040`. The script stacks
  each resample's winner grid in completion order and records no seeds, so rows are compared as a multiset; the
  per-cell winner fractions the figure draws do not depend on the order. On macOS arm64 its seeds reproduce the
  frozen resamples bit for bit; the B=100 npz ships.

  ```bash
  python sections/app_budget_aware/recompute.py bootstrap-seeds --fit-helpers DIR --script BOOT.py --gold-csv CSV --seeds 0 1
  python sections/app_budget_aware/recompute.py bootstrap-run --fit-helpers DIR --script BOOT.py --gold-csv CSV --npz-out NPZ
  python sections/app_budget_aware/recompute.py bootstrap-compare --npz NPZ [--render]
  ```

- **Run summaries** (`fig:scaling_pool_results`). GCS `metadata/data_curation_warc_scaling_results/` with
  `timeCreated <= 2026-05-26T09:33:10Z`; the HQ 3e19 cell takes its final eval from its `eval_metrics.jsonl`
  (`cache/fig10/patches.json`). The `tools/snapshot` family `appk_fig10` rebuilds them (maintainers). The gold CSV
  is `export_csv.py` as of 2026-05-25T08:29Z (running it today adds 5 later rows).

## Tier 2 (TPU)

Retrain the 299 fit runs (100 to 3,000-WARC pools, three specs; 1.01e22 FLOPs) and the 38 runs of
`fig:scaling_pool_results` (2.3e20 FLOPs) with `launch_warc_scaling_sweep.py`; family `train-warc-scaling`
(`configs/train-warc-scaling.yaml`). Their tokenized caches (about 764 GB) are not backed up, so the specs'
corpora must be re-tokenized from the deduplicated documents first (Section 5's corpus families), and the
coordinator needs the training redirect before a re-run; the family's blocker says so. Results are statistical.
