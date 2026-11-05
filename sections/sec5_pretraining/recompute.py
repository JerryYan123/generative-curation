# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 2 for ``fig:main-results``: summarize the seed spot-check against the paper's runs.

The ``seed-spotcheck`` and ``seed-spotcheck-eval`` families retrain and evaluate DCLM, GC-LLM and GC-Cascade at
157M x {1e17, 3e17, 9e17} with seeds 0-3, all on v4-8 in us-central2. Seed 0 of DCLM at 1e17 is not rerun: the
spike reproduced the paper's run bit for bit on the same TPU type, so its values stand in. For each (arm, budget)
this reports the 4-seed mean and SD of Olmix-51 bpb, Paloma macro bpb and Uncheatable macro loss, seed 0 minus the
paper's run (the TPU-type and region effect), and each arm's gap to DCLM against seed noise.

    python sections/sec5_pretraining/recompute.py seed-spotcheck \\
        --root gs://marin-us-central2/tmp/ttl=14d/gencur_repro --out seed_spotcheck.json

``--root`` is the site's output root (or a local copy of it): training results under
``seed-spotcheck/results/<run>.json``, evals under ``seed-spotcheck-eval/<run>/results.json``.
"""

import argparse
import json
import math
import statistics
from pathlib import Path

import fsspec

from generative_curation.pretraining.olmo_bpb import olmix51_bpb

HERE = Path(__file__).parent
SNAPSHOT = HERE / "cache" / "paper_snapshot"
RECORDS = HERE / "cache" / "fig_main_results_nov3" / "olmix51_records_2026-11-03.json"
ARMS = {"DCLM": "dclm_10k", "GC-LLM": "lpv11_10k", "GC-Cascade": "lpv11_fastpipe_v2_10k"}
BASELINE = "DCLM"
BUDGETS = ("1e+17", "3e+17", "9e+17")
SEEDS = (0, 1, 2, 3)
SPIKE = (BASELINE, "1e+17", 0)
OLMIX51 = "olmix51_bpb"
TRAIN_METRICS = {
    "paloma_macro_bpb": "eval/paloma/macro_bpb",
    "uncheatable_macro_loss": "eval/uncheatable_eval/macro_loss",
}
METRICS = (OLMIX51, *TRAIN_METRICS)


def run_stem(arm: str, budget: str) -> str:
    return f"curation-{ARMS[arm]}_mix_olmixexact_lambda0p01-expFM_natural-{budget}-d512-L6-B8"


def paper_values(stem: str, records: dict[str, dict]) -> dict[str, float]:
    """The paper's run: Olmix-51 from the figure's records, Paloma and Uncheatable from its training summary."""
    (summary_path,) = sorted(SNAPSHOT.glob(f"run_summaries/*/{stem}.json"))
    summary = json.loads(summary_path.read_text())["eval"]
    return {OLMIX51: records[stem]["bpb"][OLMIX51], **{k: summary[v] for k, v in TRAIN_METRICS.items()}}


def rerun_values(root: str, stem: str, seed: int) -> dict[str, float]:
    run = f"{stem}-gencur-seed{seed}"
    with fsspec.open(f"{root}/seed-spotcheck/results/{run}.json") as f:
        train = json.load(f)["eval"]
    with fsspec.open(f"{root}/seed-spotcheck-eval/{run}/results.json") as f:
        olmix = olmix51_bpb(json.load(f))
    assert olmix is not None, f"{run}: the eval is missing Olmix-51 tasks"
    return {OLMIX51: olmix, **{k: train[v] for k, v in TRAIN_METRICS.items()}}


def cell_stats(paper: dict[str, float], seeds: dict[int, dict[str, float]]) -> dict[str, dict[str, float]]:
    stats = {}
    for metric in METRICS:
        values = [seeds[s][metric] for s in SEEDS]
        stats[metric] = {
            "mean": statistics.mean(values),
            "sd": statistics.stdev(values),
            "seed0_minus_paper": seeds[0][metric] - paper[metric],
        }
    return stats


def gap_to_baseline(cells: dict[str, dict], arm: str, budget: str, metric: str) -> dict[str, float]:
    """An arm's gap to DCLM (negative = better), in seed means and in the paper's single runs."""
    ours, base = cells[f"{arm} {budget}"], cells[f"{BASELINE} {budget}"]
    gap = ours["stats"][metric]["mean"] - base["stats"][metric]["mean"]
    standard_error = math.sqrt((ours["stats"][metric]["sd"] ** 2 + base["stats"][metric]["sd"] ** 2) / len(SEEDS))
    lower_pairs = sum(ours["seeds"][a][metric] < base["seeds"][b][metric] for a in SEEDS for b in SEEDS)
    return {
        "gap": gap,
        "t": gap / standard_error,
        "paper_gap": ours["paper"][metric] - base["paper"][metric],
        "lower_seed_pairs": lower_pairs,
    }


def seed_spotcheck(root: str) -> dict:
    records = {r["run_stem"]: r for r in json.loads(RECORDS.read_text())}
    cells = {}
    for arm in ARMS:
        for budget in BUDGETS:
            stem = run_stem(arm, budget)
            paper = paper_values(stem, records)
            seeds = {s: paper if (arm, budget, s) == SPIKE else rerun_values(root, stem, s) for s in SEEDS}
            cells[f"{arm} {budget}"] = {"run": stem, "paper": paper, "seeds": seeds, "stats": cell_stats(paper, seeds)}
    gaps = {
        f"{arm} {budget}": {metric: gap_to_baseline(cells, arm, budget, metric) for metric in METRICS}
        for arm in ARMS
        if arm != BASELINE
        for budget in BUDGETS
    }
    return {"spike": " ".join(map(str, SPIKE)), "cells": cells, "gaps_to_dclm": gaps}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    spot = sub.add_parser("seed-spotcheck")
    spot.add_argument("--root", required=True, help="the site's output root, or a local copy of it")
    spot.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = seed_spotcheck(args.root.rstrip("/"))
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    for key, gap in result["gaps_to_dclm"].items():
        cells = " | ".join(
            f"{m} {g['gap']:+.4f} (t {g['t']:+.1f}, paper {g['paper_gap']:+.4f}, {g['lower_seed_pairs']}/16)"
            for m, g in gap.items()
        )
        print(f"{key}: {cells}")


if __name__ == "__main__":
    main()
