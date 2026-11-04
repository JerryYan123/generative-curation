# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The ported Olmix-51 loader: the as-run rules on a time-filtered mirror, checked against the as-run records."""

import json
from pathlib import Path

from generative_curation.cache import describe_file, write_manifest
from generative_curation.pretraining.olmo_bpb import load_records, olmix51_bpb, olmix51_tasks, snapshot_records

REPO = Path(__file__).parent.parent
SEC5 = REPO / "sections" / "sec5_pretraining" / "cache"
NOV3_RECORDS = SEC5 / "fig_main_results_nov3" / "olmix51_records_2026-11-03.json"
ARM = "lpv11_10k_mix_olmixexact_lambda0p01"
CUTOFF = "2026-09-26T00:00:00Z"


def test_the_suite_is_olmix_s_51_tasks_in_the_as_run_order():
    tasks = olmix51_tasks()
    assert len(tasks) == len(set(tasks)) == 51
    assert tasks[0] == "codex_humaneval/gold_bpb_3shot"
    assert tasks[-4:] == (
        "mmlu_stem/rc_5shot",
        "mmlu_humanities/rc_5shot",
        "mmlu_social_sciences/rc_5shot",
        "mmlu_other/rc_5shot",
    )
    assert "gsm8k/gold_bpb_5shot" not in tasks


def test_a_partial_eval_is_never_averaged():
    complete = {"tasks": {k: {"bpb": 1.0 + i / 100} for i, k in enumerate(olmix51_tasks())}}
    assert olmix51_bpb(complete) == sum(1.0 + i / 100 for i in range(51)) / 51
    partial = {"tasks": dict(list(complete["tasks"].items())[:50])}
    assert olmix51_bpb(partial) is None


def _mirror(tmp_path: Path, runs: dict[str, dict]) -> Path:
    """A cache with results and summaries for each run: {stem: {created, step, train_steps, complete, summary_as}}."""
    cache = tmp_path / "cache"
    entries = []
    for stem, run in runs.items():
        tasks = olmix51_tasks() if run.get("complete", True) else olmix51_tasks()[:-1]
        results = cache / "snap" / "olmo_bpb_results" / "marin-us-east5" / stem / "results.json"
        results.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = f"gs://b/checkpoints/isoflop-curation/{stem}/hf/step-{run['step']}"
        results.write_text(json.dumps({"checkpoint": checkpoint, "tasks": {k: {"bpb": 2.0} for k in tasks}}))
        summary = cache / "snap" / "run_summaries" / "marin-us-central1" / f"{run.get('summary_as', stem)}.json"
        summary.parent.mkdir(parents=True, exist_ok=True)
        summary.write_text(
            json.dumps(
                {
                    "plan": {"train_steps": run["train_steps"]},
                    "tokens": {"tokens_trained": 4096},
                    "model": {"total_trainable_params": 157000000},
                }
            )
        )
        entries += [describe_file(cache, p, gcs_time_created=run["created"]) for p in (results, summary)]
    write_manifest(cache / "MANIFEST.tsv", entries)
    return cache


def test_the_loader_keeps_only_final_complete_evals_that_existed_at_the_cutoff(tmp_path):
    stem = f"curation-{ARM}-expFM_natural-{{budget}}-d512-L6-B8"
    early = "2026-09-20T00:00:00.000000+00:00"
    runs = {
        stem.format(budget="1e+17"): {"created": early, "step": 99, "train_steps": 100},
        stem.format(budget="3e+17"): {"created": early, "step": 50, "train_steps": 100},  # mid-training checkpoint
        stem.format(budget="9e+17"): {"created": early, "step": 100, "train_steps": 100, "complete": False},
        stem.format(budget="2e+18"): {"created": "2026-09-27T00:00:00.000000+00:00", "step": 100, "train_steps": 100},
        stem.format(budget="3e+18"): {"created": early, "step": 100, "train_steps": 100, "summary_as": "rescue"},
        "curation-dclm_10k_mix_olmixexact_lambda0p01-expFM_natural-1e+17-d512-L6-B8": {
            "created": early,
            "step": 100,
            "train_steps": 100,
        },
    }
    cache = _mirror(tmp_path, runs)
    [record] = snapshot_records(cache, "snap", CUTOFF, [ARM])
    assert (record.run_stem, record.hidden_dim, record.budget, record.tokens, record.total_params) == (
        stem.format(budget="1e+17"),
        512,
        "1e+17",
        4096.0,
        157000000,
    )
    rescued = snapshot_records(cache, "snap", CUTOFF, [ARM], {stem.format(budget="3e+18"): "rescue"})
    assert sorted(r.budget for r in rescued) == ["1e+17", "3e+18"]


def test_the_frozen_paper_snapshot_gives_the_as_run_loader_s_records():
    as_run = {r.run_stem: r for r in load_records(NOV3_RECORDS)}
    methods = {r.method for r in as_run.values()}
    ported = snapshot_records(SEC5, "paper_snapshot", "2026-09-26T10:50:25Z", methods)
    assert len(ported) == 260
    for record in ported:
        expected = as_run[record.run_stem]
        assert (record.tokens, record.total_params, record.budget) == (
            expected.tokens,
            expected.total_params,
            expected.budget,
        )
        assert record.bpb["olmix51_bpb"] == expected.bpb["olmix51_bpb"]
