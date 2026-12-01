# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Maintainer tool: regenerate the cell lists of the grid-shaped recompute families.

The cells come from the Tier 0 cache (which runs each figure plots, their regions and checkpoints) and from the
as-run planner of the pinned Marin tree (each training cell's PlannedRun arguments and TPU shapes). It imports
Marin, so it runs with the pinned tree's sources on ``sys.path`` and the tree as the working directory:

    cd third_party/marin && PYTHONPATH=$(pwd):$(ls -d $(pwd)/lib/*/src | paste -sd:) \
        python ../../src/generative_curation/bridge/build_cells.py ../..

It writes sections/{sec5_pretraining,app_ablations}/configs/*.yaml for the cell-heavy families, and does a few
small GCS listings (the ablation arm the 09-26 snapshot predates; final HF steps of the off-grid FineWeb-Edu seed
runs). Each cell is labelled with the current paper artifacts it feeds (paper_arms.py, beside this script); cells
that no current artifact uses are left out.
"""

import csv
import glob
import gzip
import json
import re
import sys
from pathlib import Path

import gcsfs
import yaml
from experiments.scaling_law_sweeps import curation_plan, launch_10k_natural
from experiments.scaling_law_sweeps.data_curation_math import GridMixCurationMethod
from experiments.scaling_law_sweeps.launch_curation_sweep import _vm_count
from paper_arms import grid_corpus_artifacts, method_artifacts, run_method

ROOT = Path(sys.argv[1]).resolve()
SEC5 = ROOT / "sections/sec5_pretraining"
APPI = ROOT / "sections/app_ablations"
ARM = "_mix_olmixexact_lambda0p01"
FIG4 = [f"{c}{ARM}" for c in ("dclm_10k", "nemotron_full_10k", "resiliparse_10k", "lpv11_10k", "lpv11_fastpipe_v2_10k")]
SINGLE = [f"{c}{ARM}" for c in ("lpv11_10k", "lpv11_fastpipe_v2_10k", "high_quality_10k")]
FX = [
    f"{c}{ARM}"
    for c in (
        "resiliparse_10k",
        "lpv11_fastpipe_v2_10k",
        "lpv11_forkrs_10k",
        "lpv11_10k",
    )
]
DIMS = (512, 1536, 2432)
AS_RUN_EVAL_TPUS = (
    "v5p-8,v4-8,v6e-4"  # dclm_core.launch_dclm_core_sweep.DEFAULT_TPU_VARIANTS, used by the eval launchers
)
SINGLE_CUTOFF = "2026-09-26T09:59:54"
RESCUE = {
    ("curation-lpv11_10k_mix_olmixexact_lambda0p01-expFM_natural-9e+20-d1536-L16-B1024"): (
        "curation-lpv11_10k_mix_olmixexact_lambda0p01-expFM_natural-9e+20-d1536-L16-B1024-h6f"
    )
}
ABBREV = [
    ("lpv11_fastpipe_v2_10k", "cascade"),
    ("lpv11_forkrs_10k", "llmfilter-forkrs"),
    ("lpv11_10k", "gcllm"),
    ("high_quality_10k", "hq"),
    ("nemotron_full_10k", "nemotron"),
    ("resiliparse_10k", "resiliparse"),
    ("fineweb_edu_10k", "fwedu"),
    ("fineweb_cc_10k", "fwcc"),
    ("dclm_10k", "dclm"),
]
DOMAIN_CORPORA = (
    "resiliparse_10k",
    "dclm_10k",
    "nemotron_full_10k",
    "fineweb_cc_10k",
    "lpv11_10k",
    "lpv11_fastpipe_v2_10k",
)
UNPLANNED: list[str] = []
SPOT_ARMS = (f"dclm_10k{ARM}", f"lpv11_10k{ARM}", f"lpv11_fastpipe_v2_10k{ARM}")
SPOT_BUDGETS = ("1e+17", "3e+17", "9e+17")
SPOT_SEEDS = (0, 1, 2, 3)
SPOT_REGION = "us-central2"
ABLATION = "ablation"  # internal tag of the ablation arms' eval cells; dump() relabels every cell
SPIKE_CELL = (f"dclm_10k{ARM}", "1e+17", 0)
COPIES: list[str] = []
STEM_RE = re.compile(
    r"^curation-(?P<method>.+)-expFM_natural-(?P<budget>[0-9.e+]+)-d(?P<d>\d+)-L\d+-B(?P<b>\d+)(?P<sfx>-.*)?$"
)


def short_method(method: str) -> str:
    rest = method
    for long, short in ABBREV:
        if rest.startswith(long):
            rest = short + rest[len(long) :]
            break
    rest = rest.replace("_mix_olmixexact_lambda0p01", "").replace("_mix_", "-mix-").replace("_lambda0p05", "-l005")
    return rest.replace("_lambda0p01", "-l001").replace("_clp", "").replace("_", "-")


def cell_id(stem: str) -> str:
    m = STEM_RE.match(stem)
    assert m, stem
    return f"{short_method(m['method'])}-{m['budget'].replace('+', '')}-d{m['d']}-b{m['b']}{(m['sfx'] or '')}"


def listing_buckets() -> dict[str, str]:
    """run stem -> bucket of its olmo_bpb results.json (= the checkpoint's region; evals ran in-region)."""
    out = {}
    with open(SEC5 / "cache/paper_snapshot/gcs_listing.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            parts = row["name"].split("/")
            if row["name"].startswith("metadata/olmo_bpb_results/") and parts[-1] == "results.json":
                out.setdefault(parts[2], row["bucket"])
    return out


def frozen_results() -> dict[str, tuple[str, str]]:
    out = {}
    for p in glob.glob(str(SEC5 / "cache/paper_snapshot/olmo_bpb_results/*/*/results.json")):
        d = json.load(open(p))
        out[d["run_name"]] = (p.split("/")[-3], d["checkpoint"])
    return out


_PLANS: dict[str, dict] = {}


def plan_for(stem: str):
    method = STEM_RE.match(stem)["method"]
    if method not in _PLANS:
        _PLANS[method] = {p.run_name_core: p for p in launch_10k_natural.enumerate_10k_natural_plans((method,))}
    sfx = STEM_RE.match(stem)["sfx"] or ""
    core = stem[: len(stem) - len(sfx)]
    return _PLANS[method][core]


_LIVE: dict[str, str] = {}
LIVE_BUCKETS = (
    "marin-us-central1",
    "marin-us-central2",
    "marin-us-east1",
    "marin-us-east5",
    "marin-us-west4",
    "marin-eu-west4",
)


def pinned_bucket(stem: str) -> str:
    """For a run absent from the frozen listing (App I's new arms): the bucket holding its olmo_bpb results now."""
    if not _LIVE:
        fs = gcsfs.GCSFileSystem()
        for bucket in LIVE_BUCKETS:
            for method in ("lpv11_forkrs_10k",):
                for path in fs.glob(f"{bucket}/metadata/olmo_bpb_results/curation-{method}*/results.json"):
                    _LIVE.setdefault(path.split("/")[-2], bucket)
    return _LIVE[stem]


def region_of(bucket: str) -> str:
    return {"marin-eu-west4": "europe-west4"}.get(bucket, bucket.removeprefix("marin-"))


def eval_cell(stem: str, buckets, frozen, artifacts) -> dict:
    if stem in frozen:
        bucket, checkpoint = frozen[stem]
    else:
        bucket = buckets.get(stem) or pinned_bucket(stem)
        plan = plan_for(stem)
        checkpoint = f"gs://{bucket}/checkpoints/isoflop-curation/{stem}/hf/step-{plan.train_steps - 1}"
    return {
        "cell": cell_id(stem),
        "region": region_of(bucket),
        "run": stem,
        "checkpoint": checkpoint,
        "artifacts": sorted(artifacts),
    }


def train_cell(stem: str, region: str, artifacts) -> dict:
    plan = plan_for(stem)
    return {
        "cell": cell_id(plan.run_name_core),
        "region": region,
        "run": plan.run_name_core,
        "tpu": tpu_variants(plan),
        "cpu": plan.cpu,
        "memory": f"{plan.memory_gb}GB",
        "disk": f"{plan.disk_gb}GB",
        "args": " ".join(plan.to_cli_args()),
        "artifacts": sorted(artifacts),
    }


def tpu_variants(plan) -> str:
    """The as-run child's TPU alternatives (launch_curation_sweep.submit_one): v4, then v5p and v6e at its vm_count."""
    variants = [plan.v4_tpu, plan.v5p_tpu, *([plan.v6e_tpu] if plan.v6e_tpu else [])]
    return ",".join(v for v in dict.fromkeys(variants) if _vm_count(v) == _vm_count(plan.v4_tpu))


GENERAL_FIT = "_olmixexact_lambda0p01"
MMLU_FAMILIES = ("mmlu",)
OLMO_BPB_FAMILIES = ("olmo-bpb", "fx-olmo-bpb")  # Uncheatable Eval was scored inside training, not by olmo_bpb
UNLABELLED_FAMILIES = ("seed-spotcheck", "seed-spotcheck-eval")  # keep their own artifacts


def cell_artifacts(family: str, cell: dict) -> list[str]:
    """The current paper artifacts a cell feeds (paper_arms.py)."""
    if "run" in cell:
        arts = method_artifacts(run_method(cell["run"]))
        if family in MMLU_FAMILIES:
            return [a for a in arts if a.startswith("fig:domain-comparison")]
        return [a for a in arts if "uncheatable" not in a] if family in OLMO_BPB_FAMILIES else arts
    if "vendored" in cell:  # a fit or re-solve: only the general Olmix mixtures feed a current artifact
        return grid_corpus_artifacts(cell["corpus"]) if GENERAL_FIT in cell["vendored"] else []
    return grid_corpus_artifacts(cell["corpus"])


def relabel(body: dict) -> dict:
    if body["family"] in UNLABELLED_FAMILIES:
        return body
    cells = [{**c, "artifacts": cell_artifacts(body["family"], c)} for c in body["cells"]]
    cells = [c for c in cells if c["artifacts"]]
    return {**body, "artifacts": sorted({a for c in cells for a in c["artifacts"]}), "cells": cells}


def dump(path: Path, header: str, body: dict) -> None:
    body = relabel(body)
    text = yaml.safe_dump(body, sort_keys=False, width=1000, default_flow_style=None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header.rstrip() + "\n" + text)
    print("wrote", path, len(body.get("cells", ())), "cells")


def main() -> None:
    buckets, frozen = listing_buckets(), frozen_results()
    records = json.load(open(SEC5 / "cache/fig_main_results_nov3/olmix51_records_2026-11-03.json"))
    use: dict[str, set] = {}
    for r in records:
        if r["method"] in FIG4 and r["hidden_dim"] in DIMS:
            use.setdefault(r["run_stem"], set()).add("fig:main-results")
        if r["method"] in FX and r["hidden_dim"] in DIMS:
            use.setdefault(r["run_stem"], set()).add(ABLATION)
    with open(SEC5 / "cache/paper_snapshot/gcs_listing.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            parts = row["name"].split("/")
            if not (row["name"].startswith("metadata/olmo_bpb_results/") and parts[-1] == "results.json"):
                continue
            stem = parts[2]
            m = STEM_RE.match(stem)
            if m and m["method"] in SINGLE and row["time_created"][:19] <= SINGLE_CUTOFF:
                use.setdefault(stem, set()).add("fig:single_spec")
    sec5_eval = {s: a for s, a in use.items() if a - {ABLATION}}
    fx_eval = {s: a & {ABLATION} for s, a in use.items() if ABLATION in a}

    olmo_cmd = [
        "python",
        "-m",
        "experiments.scaling_law_sweeps.olmo_bpb.run_olmo_bpb_eval",
        "--hf-checkpoint",
        "{checkpoint}",
        "--output-dir",
        "{output}/{run}/",
        "--run-name",
        "{run}",
        "--dataset-cache-gcs",
        "{bucket}/eval_datasets/olmo_in_loop_evals/",
        "--hub-cache-gcs",
        "{bucket}/eval_datasets/core_tasks_hub_cache/",
        "--tasks",
        "TASKS",
    ]
    tasks = ",".join(
        json.load(open(next(iter(glob.glob(str(SEC5 / "cache/paper_snapshot/olmo_bpb_results/*/*/results.json"))))))[
            "tasks"
        ]
    )
    olmo_common = {
        "runner": "iris",
        "marin": "paper-asrun",
        "entry": "experiments/scaling_law_sweeps/olmo_bpb/run_olmo_bpb_eval.py",
        "command": [t.replace("TASKS", tasks) for t in olmo_cmd],
        "resources": {
            "cpu": 8,
            "memory": "64GB",
            "disk": "50GB",
            "tpu": AS_RUN_EVAL_TPUS,
            "extras": ["tpu", "eval"],
            "timeout": 14400,
            "max_retries": 2,
        },
        "env": {
            "HF_HOME": "/tmp/olmo_bpb_hf_home",
            "HF_DATASETS_TRUST_REMOTE_CODE": "1",
            "PYTHONUNBUFFERED": "1",
            "MARIN_MIRROR_BUDGET_GB": "25",
        },
        "secrets": ["HF_TOKEN", "WANDB_API_KEY"],
    }

    def olmo_cells(stems):
        return [eval_cell(s, buckets, frozen, a) for s, a in sorted(stems.items())]

    dump(
        SEC5 / "configs/olmo-bpb.yaml",
        HEADER_OLMO,
        {
            "family": "olmo-bpb",
            "tier": 1,
            "artifacts": ["fig:main-results", "fig:single_spec"],
            "summary": (
                "Re-evaluate each plotted checkpoint on the 60 OLMo Base-Easy bpb tasks (Olmix-51 is their subset)."
            ),
            "compare": (
                "per-task bpb against the frozen results.json "
                "(sections/sec5_pretraining/cache/paper_snapshot/olmo_bpb_results/<bucket>/<run>/results.json);"
                " exact on the same TPU type (spike: 120/120 values bit-equal on v4-8; pass --tpu"
                " v4-8 to pin it)"
            ),
            **olmo_common,
            "cells": olmo_cells(sec5_eval),
        },
    )
    dump(
        APPI / "configs/fx-olmo-bpb.yaml",
        HEADER_OLMO,
        {
            "family": "fx-olmo-bpb",
            "tier": 1,
            "artifacts": ["fig:filter-ablation", "fig:extractor-ablation"],
            "summary": (
                "Re-evaluate the LLM Filter + Cascade Extractor arm's checkpoints (GC-LLM's documents re-extracted"
                " with the Cascade Extractor) with olmo_bpb, then re-dump the records (cache/scripts/dump_records.py);"
                " the No Filter, Cascade Filter and LLM Extractor arms are cells of olmo-bpb."
            ),
            "compare": (
                "the cells of sections/app_ablations/cache/records/olmix51_records_2026-11-03.json; exact on the same"
                " TPU type"
            ),
            **olmo_common,
            "cells": olmo_cells({s: a for s, a in fx_eval.items() if "forkrs" in s}),
        },
    )

    # Tier 2: retrain every cell plotted by the main and single-spec figures, and the App I arms.
    def train_cells(stems):
        out = []
        for stem, arts in sorted(stems.items()):
            core = plan_for(stem).run_name_core
            bucket = frozen[stem][0] if stem in frozen else (buckets.get(stem) or pinned_bucket(stem))
            out.append(train_cell(core, region_of(bucket), arts))
        seen, unique = set(), []
        for c in out:
            if c["cell"] not in seen:
                seen.add(c["cell"])
                unique.append(c)
        return unique

    train_common = {
        "runner": "iris",
        "marin": "paper-asrun",
        "entry": "experiments/scaling_law_sweeps/run_curation_train_standalone.py (via @injob/train_redirected.py)",
        "command": [
            "python",
            "-c",
            "@injob/train_redirected.py",
            "{output}",
            "*{args}",
            "--tracker-prefix",
            "{output}/region_locks/",
            "--results-prefix",
            "{output}/results/",
            "--sync-pending-path",
            "{output}/sync_pending.jsonl",
            "--wandb-mode",
            "online",
            "--wandb-entity",
            "{wandb_entity}",
            "--wandb-project",
            "{wandb_project}",
            "--wandb-group",
            "gencur-train-grid",
            "--run-suffix",
            "gencur",
            "--no-canonical-summary",
        ],
        "resources": {
            "cpu": 32,
            "memory": "256GB",
            "disk": "50GB",
            "tpu": "v4-8",
            "extras": ["tpu"],
            "timeout": 0,
            "max_retries": 10,
        },
        "env": {
            "PYTHONUNBUFFERED": "1",
            "WANDB_INIT_TIMEOUT": "300",
            "LEVANTER_PORTABLE_TPU_CACHE": "1",
            "MARIN_REGION": "{region}",
            "JAX_COMPILATION_CACHE_DIR": "{output}/jax_cache",
        },
        "secrets": ["HF_TOKEN", "WANDB_API_KEY"],
    }
    dump(
        SEC5 / "configs/train-grid.yaml",
        HEADER_TRAIN,
        {
            "family": "train-grid",
            "tier": 2,
            "artifacts": ["fig:main-results", "fig:main-results-uncheatable", "fig:single_spec", "fig:headline-figure"],
            "summary": (
                "Retrain every plotted cell of the 6 arms (Olmix lambda=0.01 mixtures over each "
                "corpus's 24x5 grid) with the as-run child and the AdamH recipe; then olmo-bpb."
            ),
            "compare": (
                "olmo-bpb of the retrained checkpoint against the paper's; statistical (seed, TPU "
                "type); tolerance from the seed spot-check"
            ),
            **train_common,
            "cells": train_cells(sec5_eval),
        },
    )
    fx_new = {s: a for s, a in fx_eval.items() if "forkrs" in s}
    dump(
        APPI / "configs/fx-train.yaml",
        HEADER_TRAIN,
        {
            "family": "fx-train",
            "tier": 2,
            "artifacts": ["fig:filter-ablation", "fig:extractor-ablation"],
            "summary": (
                "Retrain the LLM Filter + Cascade Extractor arm (GC-LLM's documents re-extracted with the Cascade"
                " Extractor, GC-LLM's labels and Olmix weights); the other ablation arms are train-grid cells."
            ),
            "compare": "olmo-bpb (fx-olmo-bpb) against the ablation records; statistical",
            **{
                **train_common,
                "command": [t.replace("gencur-train-grid", "gencur-fx-train") for t in train_common["command"]],
            },
            "cells": train_cells(fx_new),
        },
    )

    # Seed spot-check (design; launch only after approval): the 3 headline arms at the 3 cheapest 157M budgets,
    # seeds 0-3, all pinned to v4-8 in us-central2 (every arm's grid store is mirrored there) so that seed is the
    # only varying factor; seed 0 of DCLM at 1e17 is the spike (bit-exact) and is not rerun.
    spot = []
    for arm in SPOT_ARMS:
        for budget in SPOT_BUDGETS:
            stem = f"curation-{arm}-expFM_natural-{budget}-d512-L6-B8"
            plan = plan_for(stem)
            for seed in SPOT_SEEDS:
                if (arm, budget, seed) == SPIKE_CELL:
                    continue
                spot.append(
                    {
                        "cell": f"{cell_id(stem)}-s{seed}",
                        "region": SPOT_REGION,
                        "run": stem,
                        "seed": seed,
                        "tpu": "v4-8",
                        "cpu": 16,
                        "memory": "64GB",
                        "disk": "50GB",
                        "args": " ".join(plan.to_cli_args()),
                        "step": plan.train_steps - 1,
                        "artifacts": ["fig:main-results"],
                    }
                )
    spot_cmd = [t.replace("gencur-train-grid", "gencur-seed-spotcheck") for t in train_common["command"]]
    spot_cmd[spot_cmd.index("--run-suffix") + 1] = "gencur-seed{seed}"
    spot_cmd += ["--seed", "{seed}"]
    dump(
        SEC5 / "configs/seed-spotcheck.yaml",
        HEADER_SPOT,
        {
            "family": "seed-spotcheck",
            "tier": 2,
            "artifacts": ["fig:main-results"],
            "summary": (
                "Seed spot-check: retrain DCLM, GC-LLM and GC-Cascade at 157M x {1e17, 3e17, "
                "9e17} with seeds 0-3 on v4-8 in us-central2; then seed-spotcheck-eval."
            ),
            "compare": (
                "seed SD of Olmix-51 bpb, Uncheatable macro loss and Paloma macro bpb per (arm, "
                "budget); seed 0 against the paper's run"
            ),
            "blocker": (
                "about 1.6e19 FLOPs, 130 v4 chip-hours of training plus 50 of evaluation, 90 GB of tmp "
                "storage; ran 2026-11-05 (sections/sec5_pretraining/recompute.py seed-spotcheck)"
            ),
            **{**train_common, "command": spot_cmd, "env": {**train_common["env"], "MARIN_REGION": SPOT_REGION}},
            "cells": spot,
        },
    )
    dump(
        SEC5 / "configs/seed-spotcheck-eval.yaml",
        HEADER_SPOT,
        {
            "family": "seed-spotcheck-eval",
            "tier": 2,
            "artifacts": ["fig:main-results"],
            "summary": "olmo_bpb (60 tasks) on each seed-spotcheck checkpoint, pinned to v4-8 like the training runs.",
            "compare": (
                "Olmix-51 bpb per seed against the paper's run "
                "(sections/sec5_pretraining/cache/fig_main_results_nov3/olmix51_records_2026-11-03.json)"
            ),
            "blocker": "runs after seed-spotcheck",
            **{**olmo_common, "resources": {**olmo_common["resources"], "tpu": "v4-8"}},
            "command": [t.replace("TASKS", tasks) for t in olmo_cmd],
            "cells": [
                {
                    "cell": c["cell"],
                    "region": c["region"],
                    "run": f"{c['run']}-gencur-seed{c['seed']}",
                    "checkpoint": f"{{output_root}}/seed-spotcheck/checkpoints/isoflop-curation/{
                        c[('run')]
                    }-gencur-seed{c[('seed')]}/hf/step-{c[('step')]}",
                    "artifacts": c["artifacts"],
                }
                for c in spot
            ],
        },
    )

    # MMLU 5-shot re-evaluation of the domain arms and FineWeb-Edu natural (Figures 5 and 8).
    runs = set()
    for f in ("rollup_asof_2026-11-02T0256Z.csv.gz", "rollup_asof_2026-09-26T1050Z.csv.gz"):
        with gzip.open(SEC5 / "cache/mmlu" / f, "rt") as fh:
            runs |= {row["run"] for row in csv.DictReader(fh)}
    mmlu_bucket = {}
    with open(SEC5 / "cache/mmlu/results_json_listing.tsv") as fh:
        for line in fh:
            bucket, name = line.split("\t")[:2]
            parts = name.split("/")
            if parts[-1] == "results.json" and parts[1] == "mmlu_target_models":
                mmlu_bucket.setdefault(parts[3], (bucket, name))
    mmlu_cells, train_domain = [], {}
    fs = gcsfs.GCSFileSystem()
    for run in sorted(runs):
        m = STEM_RE.match(run)
        if run not in mmlu_bucket or not m or int(m["d"]) not in (512, 1536):
            continue
        method = m["method"]
        if not (any(method.startswith(c + "_mix_mmlu_") for c in DOMAIN_CORPORA) or method == "fineweb_edu_10k"):
            continue
        bucket, name = mmlu_bucket[run]
        try:
            step = plan_for(run).train_steps - 1
            train_domain[run] = {"fig:domain-comparison-1b", "fig:domain-comparison-157"}
        except KeyError:  # not on the 10k-natural planner grid: take the final HF export, as the as-run launcher did
            steps = fs.glob(f"{bucket}/checkpoints/isoflop-curation/{run}/hf/step-*")
            step = max(int(p.rsplit("-", 1)[1]) for p in steps)
            UNPLANNED.append(run)
        mmlu_cells.append(
            {
                "cell": cell_id(run),
                "region": region_of(bucket),
                "run": run,
                "checkpoint": f"gs://{bucket}/checkpoints/isoflop-curation/{run}/hf/step-{step}",
                "frozen": f"gs://{bucket}/{name}",
            }
        )
    dump(
        SEC5 / "configs/mmlu.yaml",
        HEADER_MMLU,
        {
            "family": "mmlu",
            "tier": 1,
            "artifacts": ["fig:domain-comparison-1b", "fig:domain-comparison-157"],
            "runner": "iris",
            "marin": "paper-asrun",
            "summary": (
                "Re-run MMLU 5-shot (mmlu_sl_verb) on every run in the frozen MMLU rollups, then "
                "consolidate_model_evals on Iris (the per-run results.json are about 228 MB)."
            ),
            "entry": (
                "experiments/scaling_law_sweeps/mmlu/run_mmlu_eval.py (suite of data_mixing/launch_mmlu_models.py)"
            ),
            "compare": (
                "the rollup rows (sections/sec5_pretraining/cache/mmlu/rollup_asof_*.csv.gz) after "
                "consolidation; exact on the same TPU type"
            ),
            "command": [
                "python",
                "-m",
                "experiments.scaling_law_sweeps.mmlu.run_mmlu_eval",
                "--hf-checkpoint",
                "{checkpoint}",
                "--output-dir",
                "{output}/5shot/{run}/",
                "--run-name",
                "{run}",
                "--num-fewshot",
                "5",
                "--dataset-cache-gcs",
                "{bucket}/eval_datasets/mmlu_hf_cache/",
                "--hub-cache-gcs",
                "{bucket}/eval_datasets/core_tasks_hub_cache/",
            ],
            "resources": {
                "cpu": 8,
                "memory": "64GB",
                "disk": "50GB",
                "tpu": AS_RUN_EVAL_TPUS,
                "extras": ["tpu", "eval"],
                "timeout": 14400,
                "max_retries": 2,
            },
            "env": {
                "TRANSFORMERS_OFFLINE": "1",
                "HF_HUB_OFFLINE": "1",
                "PYTHONUNBUFFERED": "1",
                "WANDB_INIT_TIMEOUT": "300",
                "MARIN_MIRROR_BUDGET_GB": "25",
            },
            "secrets": ["HF_TOKEN", "WANDB_API_KEY"],
            "cells": mmlu_cells,
        },
    )
    print("not on the 10k-natural grid (eval only):", UNPLANNED)

    # Olmix: every vendored mixture a plotted arm trains on.
    method_arts: dict[str, set] = {}
    for stems in (sec5_eval, fx_eval, train_domain):
        for stem, arts in stems.items():
            method_arts.setdefault(STEM_RE.match(stem)["method"], set()).update(arts)
    mixes = {}
    for name in sorted(method_arts):
        method = curation_plan.METHODS[name]
        if not isinstance(method, GridMixCurationMethod):
            continue
        vendored = json.load(open(method.mixture_rel_path))
        source = vendored["source"]
        if not source.startswith("gs://"):  # App I's two new arms reuse a parent arm's file verbatim
            COPIES.append(f"{method.mixture_rel_path}: {source[:120]}")
            continue
        bucket = source.split("/")[2]
        corpus_dir = "/".join(source.split("/")[:6])
        mixes[method.mixture_rel_path] = {
            "cell": Path(method.mixture_rel_path).stem.replace("_", "-"),
            "region": region_of(bucket),
            "solve": source,
            "manifest": f"{corpus_dir}/swarm_s42_K363.json",
            "vendored": method.mixture_rel_path,
            "corpus": method.grid_corpus,
            "kl_reg": vendored["kl_reg"],
            "requested_tokens": vendored["requested_tokens"],
            "repetition_factor": vendored["repetition_factor"],
            "swarm_runs": vendored["swarm_runs"],
            "fit_dir": "/".join(source.split("/")[:7]),
            "mixture_file": source.split("/")[-1],
            "artifacts": sorted(method_arts[name]),
        }
    mix_cells = list(mixes.values())
    print("mixtures copied from another arm (no own fit):", COPIES)
    dump(
        SEC5 / "configs/olmix-resolve.yaml",
        HEADER_OLMIX,
        {
            "family": "olmix-resolve",
            "tier": 1,
            "runner": "iris",
            "marin": "paper-asrun",
            "artifacts": [
                "fig:main-results",
                "fig:single_spec",
                "fig:domain-comparison-1b",
                "fig:domain-comparison-157",
            ],
            "summary": (
                "Re-solve each arm's mixture from its stored fit (interaction matrix + log c) with "
                "the as-run ECOS solve, and compare with the stored solve and the vendored file the "
                "arm trained on."
            ),
            "entry": (
                "experiments/data_mixing/olmix_fit.py:solve_with_natural_reinsertion (via @injob/olmix_resolve.py)"
            ),
            "compare": "max |w - w_vendored| over the 118-120 cells; exact (0.0 measured for dclm_10k, spike)",
            "command": [
                "python",
                "-c",
                "@injob/olmix_resolve.py",
                "{solve}",
                "{manifest}",
                "{vendored}",
                "{output}/{cell}.json",
            ],
            "resources": {"cpu": 2, "memory": "4GB", "disk": "10GB", "extras": ["cpu", "mixing"], "timeout": 3600},
            "cells": mix_cells,
        },
    )
    corpora = {}
    for c in mix_cells:
        corpora.setdefault((c["corpus"], c["region"]), c)
    dump(
        SEC5 / "configs/olmix-swarm.yaml",
        HEADER_SWARM,
        {
            "family": "olmix-swarm",
            "tier": 2,
            "runner": "iris",
            "marin": "paper-asrun",
            "artifacts": [
                "fig:main-results",
                "fig:single_spec",
                "fig:domain-comparison-1b",
                "fig:domain-comparison-157",
            ],
            "summary": (
                "Retrain each corpus's 363-run proxy swarm (157M at 3e18 FLOPs on the paper's frozen "
                "swarm manifest) with the as-run coordinator; then olmix-fit."
            ),
            "entry": "experiments/data_mixing/launch_olmix_swarm.py (children: run_olmix_swarm_standalone.py)",
            "compare": "per-run bpb against the stored swarm results; statistical (refits differ by 1.5-2.8% TV)",
            "command": [
                "python",
                "-m",
                "experiments.data_mixing.launch_olmix_swarm",
                "--corpus",
                "{corpus}",
                "--region",
                "{region}",
                "--results-prefix",
                "{output}/{corpus}/",
                "--child-priority",
                "interactive",
                "--launch",
            ],
            "resources": {"cpu": 2, "memory": "8GB", "disk": "10GB", "timeout": 0, "preemptible": False},
            "secrets": ["HF_TOKEN", "WANDB_API_KEY"],
            "cells": [
                {
                    "cell": k[0].replace("_", "-"),
                    "region": k[1],
                    "corpus": k[0],
                    "manifest": v["manifest"],
                    "artifacts": sorted({a for c in mix_cells if c["corpus"] == k[0] for a in c["artifacts"]}),
                }
                for k, v in sorted(corpora.items())
            ],
        },
    )
    dump(
        SEC5 / "configs/olmix-fit.yaml",
        HEADER_SWARM,
        {
            "family": "olmix-fit",
            "tier": 2,
            "runner": "iris",
            "marin": "paper-asrun",
            "artifacts": [
                "fig:main-results",
                "fig:single_spec",
                "fig:domain-comparison-1b",
                "fig:domain-comparison-157",
            ],
            "summary": (
                "Refit the per-task log-linear laws on a (re)trained swarm and solve at the arm's (R,"
                " k, lambda); then vendor the mixture."
            ),
            "entry": "experiments/data_mixing/run_olmix_fit.py",
            "compare": (
                "mixture total variation against the vendored file; statistical (torch LBFGS refits: 1.5-2.8% TV)"
            ),
            "blocker": (
                "the paper's objective selection (all-4 51-task olmixexact vs MMLU/cultural clp) is "
                "not a single flag; each cell names the fit directory it reproduces, check "
                "run_olmix_fit --help for the task-set flags before launching"
            ),
            "command": [
                "python",
                "-m",
                "experiments.data_mixing.run_olmix_fit",
                "--corpus",
                "{corpus}",
                "--region",
                "{region}",
                "--manifest",
                "{manifest}",
                "--output-prefix",
                "{output}/{cell}/",
                "--kl-reg",
                "{kl_reg}",
                "--repetition-factor",
                "{repetition_factor}",
            ],
            "resources": {"cpu": 8, "memory": "32GB", "disk": "10GB", "extras": ["cpu", "mixing"], "timeout": 14400},
            "cells": mix_cells,
        },
    )


HEADER_OLMO = """# Generated by src/generative_curation/bridge/build_cells.py from the Tier 0 cache; edit the generator.
# One job per checkpoint; outputs go to {output}/<run>/results.json, never to metadata/olmo_bpb_results/.
"""
HEADER_TRAIN = """# Generated by src/generative_curation/bridge/build_cells.py from the as-run planner
# (launch_10k_natural.enumerate_10k_natural_plans)
# at gencur/paper-asrun; `args` is PlannedRun.to_cli_args() verbatim and the TPU/CPU/RAM are the plan's own.
# The child runs unmodified; injob/train_redirected.py only moves its checkpoint root to {output}.
"""
HEADER_SPOT = """# Generated by src/generative_curation/bridge/build_cells.py: the seed spot-check (ran 2026-11-05).
"""
HEADER_MMLU = """# Generated by src/generative_curation/bridge/build_cells.py:
# each run of the frozen MMLU rollups with a results.json.
"""
HEADER_OLMIX = """# Generated by src/generative_curation/bridge/build_cells.py:
# the vendored mixture of each plotted mixture arm.
"""
HEADER_SWARM = """# Generated by src/generative_curation/bridge/build_cells.py:
# one cell per (grid corpus, region) of the plotted mixture arms.
"""


if __name__ == "__main__":
    main()
