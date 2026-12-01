# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Maintainer tool: regenerate the cell lists of the families of the c075 corpora and reproduced baselines.

The training cells come from the as-run planner (``launch_10k_natural.enumerate_10k_natural_plans`` and
``PlannedRun.to_cli_args()``), filtered the way the as-run coordinators were launched: the natural sweeps and the
general Olmix arms at widths 512/1536/2432 up to 9e20 FLOPs (25 cells per arm), the MMLU-domain arms at widths
512/1536 up to 3e20 (18 cells per arm). The fits come from the vendored mixture files the arms trained on (each
names the fit it was vendored from). The Tier 1 re-evaluations take their runs from the frozen records the figures
were drawn from (Tier 0 cache) and each checkpoint's region from the bucket holding its evaluation (the frozen
listing, or a small metadata listing of ``metadata/{olmo_bpb_results,mmlu_target_models}/``). It imports Marin, so
it runs with the pinned tree's sources on ``sys.path`` and the tree as the working directory, once per pin:

    cd third_party/marin-rerun && PYTHONPATH=$(pwd):$(ls -d $(pwd)/lib/*/src | paste -sd:) \\
        python ../../src/generative_curation/bridge/build_rerun_cells.py ../.. rerun-asrun-20261201
    cd third_party/marin && PYTHONPATH=$(pwd):$(ls -d $(pwd)/lib/*/src | paste -sd:) \\
        python ../../src/generative_curation/bridge/build_rerun_cells.py ../.. paper-asrun

The first writes sections/sec5_pretraining/configs/*-rerun.yaml and app_natural_mix/configs/; the second writes the
released-baseline arms of sections/app_alt_baselines/configs/ (their runs used the paper's tree).
"""

import csv
import gzip
import json
import re
import sys
from pathlib import Path

import gcsfs
import yaml
from experiments.scaling_law_sweeps import launch_10k_natural
from experiments.scaling_law_sweeps.launch_curation_sweep import _vm_count

ROOT = Path(sys.argv[1]).resolve()
PIN = sys.argv[2]
SEC5 = ROOT / "sections/sec5_pretraining"
ALT = ROOT / "sections/app_alt_baselines"
NATMIX = ROOT / "sections/app_natural_mix"
# The frozen records each current figure was drawn from (Tier 0 cache).
MAIN_RECORDS = SEC5 / "cache/rerun_dec1/olmix51_records_asof_2026-11-28T051329Z.json"
SINGLE_RECORDS = SEC5 / "cache/rerun_dec1/olmix51_records_asof_2026-11-30T154939Z.json"
MAIN_LISTING = SEC5 / "cache/rerun_dec1/olmo_bpb_gcs_listing.tsv"
MMLU_ROLLUP = SEC5 / "cache/rerun_dec1/mmlu_rollup_asof_2026-11-30T155738Z.csv.gz"
ALT_RECORDS = ALT / "cache/olmix_records/alt_olmix51_records_asof_2026-11-30T155445Z.json"
RELEASED_NATURAL_CSV = ALT / "cache/alt_baselines/released_natural_olmix51.csv"
RELEASED_MIX_CSV = ALT / "cache/alt_baselines/released_mix_olmix51.csv"
NATURAL_CSV = NATMIX / "cache/natural_mix_rerun/natural_olmix51_points_rerun.csv"
BUCKETS = (
    "marin-us-central1",
    "marin-us-central2",
    "marin-us-east1",
    "marin-us-east5",
    "marin-us-west4",
    "marin-eu-west4",
)
PLOT_DIMS = (512, 1536, 2432)
RERUN = "rerun-asrun-20261201"
PAPER = "paper-asrun"
GENERAL = "olmixexact_lambda0p01"
MMLU_ARMS = (
    "mmlu_stem_clp_r100k20_lambda0p05",
    "mmlu_humanities_clp_r100k20_lambda0p05",
    "mmlu_social_sciences_clp_r100k20_lambda0p05",
)
MAIN_WIDTHS, MAIN_MAX_BUDGET = (512, 1536, 2432), 9e20
DOMAIN_WIDTHS, DOMAIN_MAX_BUDGET = (512, 1536), 3e20

# Each training cell runs in one region that holds its data: the natural runs read the corpus's tokenized cache,
# the mixture arms its grid store (curation_plan.METHODS notes and the as-run arm launchers). us-central2 is
# preferred where the data is there (v4 capacity).
NATURAL = {  # natural method -> (region, artifacts)
    "dclm_repro_10k": ("us-central2", ["fig:natural-mix"]),
    "nemotron_repro_full_10k": ("us-central2", ["fig:natural-mix"]),
    "nemotron_repro_org_10k": ("us-central2", ["fig:natural-mix"]),
    "fineweb_repro_10k": ("us-central2", ["fig:natural-mix"]),
    "fineweb_edu_repro_10k": ("us-central2", ["fig:natural-mix"]),
    "resiliparse_c075_10k": ("us-central2", ["fig:natural-mix", "fig:alt-baselines-natural"]),
    "gc_llm_c075_10k_natural": ("us-central1", ["fig:natural-mix", "fig:alt-baselines-natural"]),
    "gc_cascade_c075_10k": ("us-central2", ["fig:natural-mix", "fig:alt-baselines-natural"]),
    # Atlantic-CC (released) filtered to the pool: the alt-baselines natural figure only.
    "atlantic_cc_10k": ("us-east5", ["fig:alt-baselines-natural"]),
}
MAIN = ["fig:main-results", "fig:main-results-uncheatable"]
DOMAIN_ARTIFACTS = ["fig:domain-comparison-1b", "fig:domain-comparison-157"]
ALT_MIX = ["fig:alt-baselines-olmix", "fig:alt-baselines-uncheatable"]
# The paper does not plot FineWeb's mixture arms; its mixing gains, stated with the natural-mix and alt-baselines
# figures, read them.
GRIDS = {  # grid corpus -> (region of its grid store, artifacts of its general arm, of its MMLU arms)
    "dclm_repro_10k": ("us-central2", MAIN, ["fig:domain-comparison-1b", "fig:domain-comparison-157"]),
    "nemotron_repro_full_10k": ("us-central1", MAIN, ["fig:domain-comparison-1b", "fig:domain-comparison-157"]),
    "nemotron_repro_org_10k": ("us-central1", MAIN, ["fig:domain-comparison-1b", "fig:domain-comparison-157"]),
    "fineweb_repro_10k": (
        "us-central2",
        ["fig:natural-mix", "fig:alt-baselines-natural"],
        ["fig:domain-comparison-1b", "fig:domain-comparison-157"],
    ),
    "resiliparse_c075_10k": (
        "us-central2",
        [*MAIN, *ALT_MIX],
        ["fig:domain-comparison-1b", "fig:domain-comparison-157"],
    ),
    "gc_llm_c075_10k": (
        "us-central1",
        [*MAIN, *ALT_MIX, "fig:single_spec"],
        ["fig:domain-comparison-1b", "fig:domain-comparison-157"],
    ),
    "gc_cascade_c075_10k": (
        "us-central1",
        [*MAIN, *ALT_MIX, "fig:single_spec"],
        ["fig:domain-comparison-1b", "fig:domain-comparison-157"],
    ),
}
# Regions whose swarm results and scores each fit merged (the as-run fit commands). Resiliparse c075 ran its whole
# swarm in us-central2; the others ran wherever their grid store was mirrored.
FIT_SCORE_REGIONS = {
    "resiliparse_c075_10k": ["us-central2"],
}
DEFAULT_SCORE_REGIONS = ["us-central1", "us-central2", "us-east5", "us-east1"]
# Released datasets filtered to the pool (the alt-baselines appendix), trained with the paper's tree.
RELEASED_NATURAL = {m: "us-central2" for m in ("dclm_10k", "nemotron_10k", "fineweb_cc_10k", "fineweb_edu_10k")}
# The released DCLM-baseline and Nemotron-CC Olmix arms are train-grid cells (build_cells.py); FineWeb's and
# FineWeb-Edu's are only here.
RELEASED_MIX = {  # grid corpus -> (region, artifacts); region = where most of the arm's paper results live
    "fineweb_cc_10k": ("us-central2", ["fig:alt-baselines-natural"]),
    "fineweb_edu_10k": ("us-central1", ["fig:alt-baselines-natural"]),
}
ABBREV = [
    ("nemotron_repro_full_10k", "nemofull"),
    ("nemotron_repro_org_10k", "nemoorg"),
    ("fineweb_edu_repro_10k", "fwedu"),
    ("fineweb_repro_10k", "fw"),
    ("dclm_repro_10k", "dclm"),
    ("resiliparse_c075_10k", "rslp"),
    ("gc_llm_c075_10k", "gcllm"),
    ("gc_cascade_c075_10k", "cascade"),
    ("atlantic_cc_10k", "atlantic"),
    ("nemotron_full_10k", "nemofull"),
    ("nemotron_10k", "nemo"),
    ("fineweb_edu_10k", "fwedu"),
    ("fineweb_cc_10k", "fw"),
    ("dclm_10k", "dclm"),
]
SHORT_ARM = {
    "": "nat",
    "_natural": "nat",
    f"_mix_{GENERAL}": "mix",
    "_mix_mmlu_stem_clp_r100k20_lambda0p05": "stem",
    "_mix_mmlu_humanities_clp_r100k20_lambda0p05": "hum",
    "_mix_mmlu_social_sciences_clp_r100k20_lambda0p05": "soc",
}
OLMO_BPB = SEC5 / "configs/olmo-bpb.yaml"  # the as-run 60-task olmo_bpb command, shared by every eval family
RUN_SUFFIX = "gencur"
MIXTURES = Path("experiments/data_mixing/mixtures")

HEADER_TRAIN = """# Generated by src/generative_curation/bridge/build_rerun_cells.py from the as-run planner
# (launch_10k_natural.enumerate_10k_natural_plans) at {pin}; `args` is PlannedRun.to_cli_args() verbatim and
# the TPU/CPU/RAM are the plan's own. The child runs unmodified; injob/train_redirected.py only moves its checkpoint
# root to {{output}}. Each cell's region holds the arm's training data (its tokenized cache or grid store); the
# in-loop validation sets (Paloma, Uncheatable Eval) must exist in that region too.
"""
HEADER_EVAL = """# Generated by src/generative_curation/bridge/build_rerun_cells.py: one job per retrained checkpoint of
# {train}, read from its final HF export under {{output_root}}/<training family>/, in the training cell's region.
"""
HEADER_SWARM = """# Generated by src/generative_curation/bridge/build_rerun_cells.py: one coordinator per grid
# corpus, in the region of its fit, which holds the paper's frozen swarm manifest
# (metadata/olmix/<corpus>/swarm_s42_K363.json, reused by the coordinator) and a copy of the corpus's grid store.
"""
HEADER_REEVAL = """# Generated by src/generative_curation/bridge/build_rerun_cells.py: one job per paper checkpoint
# the figures plot (runs from the frozen records in the Tier 0 cache), in the region of the bucket that holds its
# evaluation; the final HF step is the planner's train_steps - 1. Outputs go to {output}/<run>/, never to the paper's
# paths.
"""
HEADER_FIT = """# Generated by src/generative_curation/bridge/build_rerun_cells.py from the vendored mixture files
# the arms trained on (experiments/data_mixing/mixtures/<corpus>_<R>_k20_<objective>_lambda<kl>.json; `source` names
# the fit). Per corpus: 12 MMLU-domain fits (3 categories x lambda {0.01, 0.05} x R {3e10, 1e11}) and the general
# olmix_exact fit.
"""


def short_method(method: str) -> str:
    for long, short in ABBREV:
        if method.startswith(long):
            return short + "-" + SHORT_ARM[method[len(long) :]]
    raise KeyError(method)


def short_corpus(grid: str) -> str:
    return dict(ABBREV)[grid]


def cell_id(plan) -> str:
    return (
        f"{short_method(plan.method_name)}-{plan.budget:.0e}".replace("+", "")
        + f"-d{plan.hidden_dim}-b{plan.batch_size}"
    )


def tpu_variants(plan) -> str:
    """The as-run child's TPU alternatives (launch_curation_sweep.submit_one): v4, then v5p and v6e at its vm_count."""
    variants = [plan.v4_tpu, plan.v5p_tpu, *([plan.v6e_tpu] if plan.v6e_tpu else [])]
    return ",".join(v for v in dict.fromkeys(variants) if _vm_count(v) == _vm_count(plan.v4_tpu))


def plans(method: str, widths: tuple[int, ...], max_budget: float) -> list:
    return [
        p
        for p in launch_10k_natural.enumerate_10k_natural_plans((method,))
        if p.hidden_dim in widths and p.budget <= max_budget
    ]


def train_cell(plan, region: str, artifacts: list[str]) -> dict:
    return {
        "cell": cell_id(plan),
        "region": region,
        "run": plan.run_name_core,
        "tpu": tpu_variants(plan),
        "cpu": plan.cpu,
        "memory": f"{plan.memory_gb}GB",
        "disk": f"{plan.disk_gb}GB",
        "step": plan.train_steps - 1,
        "args": " ".join(plan.to_cli_args()),
        "artifacts": sorted(artifacts),
    }


def train_family(name: str, artifacts: list[str], summary: str, compare: str, cells: list[dict]) -> dict:
    return {
        "family": name,
        "tier": 2,
        "runner": "iris",
        "marin": PIN,
        "artifacts": artifacts,
        "summary": summary,
        "entry": "experiments/scaling_law_sweeps/run_curation_train_standalone.py (via @injob/train_redirected.py)",
        "compare": compare,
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
            f"gencur-{name}",
            "--run-suffix",
            RUN_SUFFIX,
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
        "cells": cells,
    }


def checkpoint_cells(train: str, cells: list[dict]) -> list[dict]:
    return [
        {
            "cell": c["cell"],
            "region": c["region"],
            "run": f"{c['run']}-{RUN_SUFFIX}",
            "checkpoint": (
                f"{{output_root}}/{train}/checkpoints/isoflop-curation/{c['run']}-{RUN_SUFFIX}/hf/step-{c['step']}"
            ),
            "artifacts": c["artifacts"],
        }
        for c in cells
    ]


# Scored inside training (the run's summary), not by olmo_bpb.
IN_TRAINING = {"fig:main-results-uncheatable", "fig:alt-baselines-uncheatable", "fig:headline-figure"}


def olmo_bpb_family(name: str, trains: str, artifacts: list[str], cells: list[dict]) -> dict:
    """olmo_bpb on retrained checkpoints (``cells`` from :func:`checkpoint_cells`), with the as-run command."""
    asrun = yaml.safe_load(OLMO_BPB.read_text())
    cells = [{**c, "artifacts": [a for a in c["artifacts"] if a not in IN_TRAINING]} for c in cells]
    artifacts = [a for a in artifacts if a not in IN_TRAINING]
    return {
        "family": name,
        "tier": 2,
        "runner": "iris",
        "marin": PIN,
        "artifacts": artifacts,
        "summary": f"olmo_bpb (the 60 OLMo Base-Easy bpb tasks; Olmix-51 is their subset) on each {trains} checkpoint.",
        "entry": "experiments/scaling_law_sweeps/olmo_bpb/run_olmo_bpb_eval.py",
        "compare": (
            "Olmix-51 bpb per cell against the paper's run; statistical (seed, TPU type). Uncheatable Eval is scored"
            " inside each training run: its macro bpb is in the training summary under"
            f" {{output_root}}/<{trains}>/results/"
        ),
        "blocker": f"runs after {trains}",
        "command": asrun["command"],
        "resources": asrun["resources"],
        "env": asrun["env"],
        "secrets": asrun["secrets"],
        "cells": cells,
    }


def mmlu_family(name: str, train: str, artifacts: list[str], cells: list[dict]) -> dict:
    return {
        "family": name,
        "tier": 2,
        "runner": "iris",
        "marin": PIN,
        "artifacts": artifacts,
        "summary": f"MMLU 5-shot (mmlu_sl_verb) on each {train} checkpoint; then consolidate_model_evals.",
        "entry": "experiments/scaling_law_sweeps/mmlu/run_mmlu_eval.py",
        "compare": "best choice log-probability per (corpus, target domain, width) against the paper's; statistical",
        "blocker": f"runs after {train}",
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
            "tpu": "v5p-8,v4-8,v6e-4",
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
        "cells": checkpoint_cells(train, cells),
    }


def swarm_family(cells: list[dict]) -> dict:
    return {
        "family": "olmix-swarm-rerun",
        "tier": 2,
        "runner": "iris",
        "marin": PIN,
        "artifacts": sorted({a for c in cells for a in c["artifacts"]}),
        "summary": (
            "Retrain each grid corpus's 363-run proxy swarm (157M at 3e18 FLOPs) with the as-run coordinator;"
            " then its evaluations (olmo_bpb and MMLU 5-shot on every proxy) and olmix-fit-rerun."
        ),
        "entry": "experiments/data_mixing/launch_olmix_swarm.py (children: run_olmix_swarm_standalone.py)",
        "compare": "per-run bpb against the stored swarm results; statistical (refits differ by a few % TV)",
        "blocker": (
            "The children write their checkpoints to {bucket}/checkpoints/olmix-swarm/<run>-gencur/ (the run-name"
            " suffix keeps them apart from the paper's runs, but they are not under the output root). The"
            " swarm evaluators (launch_swarm_mmlu, launch_olmo_bpb_manifest) write metadata/olmix_swarm_{mmlu,bpb}/"
            " in each bucket, the paths run_olmix_fit reads, so evaluating and refitting a retrained swarm needs"
            " those prefixes made configurable first. About 1.5e21 FLOPs per corpus."
        ),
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
            "--run-name-suffix",
            RUN_SUFFIX,
        ],
        "resources": {"cpu": 2, "memory": "8GB", "disk": "10GB", "timeout": 0, "preemptible": False},
        "secrets": ["HF_TOKEN", "WANDB_API_KEY"],
        "cells": cells,
    }


def fit_cells(grid: str, artifacts_general: list[str], artifacts_mmlu: list[str]) -> list[dict]:
    cells = []
    for path in sorted(MIXTURES.glob(f"{grid}_R*_k20_*.json")):
        stem = path.stem.removeprefix(f"{grid}_")
        if not (stem.endswith(("lambda0p01", "lambda0p05")) and ("olmixexact" in stem or "mmlu_" in stem)):
            continue
        mix = json.loads(path.read_text())
        assert mix["corpus"] == grid and mix["swarm_runs"] == 363, path
        source = mix["source"]
        bucket = source.split("/")[2]
        region = {"marin-eu-west4": "europe-west4"}.get(bucket, bucket.removeprefix("marin-"))
        fit_dir, mixture_file = source.rsplit("/", 1)
        general = "olmixexact" in stem
        metric = "bpb" if general else "mmlu_" + stem.split("_mmlu_", 1)[1].split("_clp")[0]
        r_tag = stem.split("_k20")[0]
        cells.append(
            {
                "cell": f"{short_corpus(grid)}-{r_tag}-{stem.split('_k20_', 1)[1]}".replace("_", "-").lower(),
                "region": region,
                "corpus": grid,
                "metric": metric,
                "extra": "--devset olmix_exact" if general else "",
                "score_regions": " ".join(f"--region {r}" for r in FIT_SCORE_REGIONS.get(grid, DEFAULT_SCORE_REGIONS)),
                "manifest": f"gs://{bucket}/metadata/olmix/{grid}/swarm_s42_K363.json",
                "fit_dir": fit_dir,
                "mixture_file": mixture_file,
                "vendored": str(path),
                "kl_reg": mix["kl_reg"],
                "requested_tokens": mix["requested_tokens"],
                "repetition_factor": mix["repetition_factor"],
                "artifacts": sorted(artifacts_general if general else artifacts_mmlu),
            }
        )
    assert len(cells) == 13, (grid, len(cells))
    return cells


def fit_family(cells: list[dict]) -> dict:
    return {
        "family": "olmix-fit-rerun",
        "tier": 2,
        "runner": "iris",
        "marin": PIN,
        "artifacts": sorted({a for c in cells for a in c["artifacts"]}),
        "summary": (
            "Refit each corpus's 13 Olmix mixtures from its stored swarm evaluations with the as-run fit (per-task"
            " log-linear laws, then the constrained solve at the arm's R, k=20 and lambda)."
        ),
        "entry": "experiments/data_mixing/run_olmix_fit.py (then vendor_olmix_mixture.py to train on a refit)",
        "compare": (
            "mix_<R>_k20.json against the paper's fit (fit_dir/mixture_file) and the vendored mixture the arm trained"
            " on (vendored); statistical (torch LBFGS refits differ by a few % TV)"
        ),
        "blocker": (
            "run_olmix_fit merges the swarm results and per-run scores of every --region (sources_from_regions);"
            " the as-run chain first mirrored the 363 per-run MMLU outputs (about 79 GB per corpus) into the fit"
            " region with a laptop helper that is not in the tree. Mirror them (or list only regions that hold"
            " them) so no fit reads across regions. The score regions of the reproduced baselines are inferred"
            " from where their grid stores were mirrored."
        ),
        "command": [
            "python",
            "-m",
            "experiments.data_mixing.run_olmix_fit",
            "--corpus",
            "{corpus}",
            "*{score_regions}",
            "--manifest",
            "{manifest}",
            "--output-prefix",
            "{output}/{cell}/",
            "--metric",
            "{metric}",
            "*{extra}",
            "--requested-tokens",
            "{requested_tokens}",
            "--repetition-factor",
            "{repetition_factor}",
            "--kl-reg",
            "{kl_reg}",
            "--workers",
            "2",
        ],
        "resources": {"cpu": 2, "memory": "13GB", "disk": "10GB", "extras": ["cpu", "mixing"], "timeout": 14400},
        "env": {"OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "RAYON_NUM_THREADS": "2"},
        "cells": cells,
    }


def region_of(bucket: str) -> str:
    return {"marin-eu-west4": "europe-west4"}.get(bucket, bucket.removeprefix("marin-"))


def listed_buckets(subpath: str, methods: list[str]) -> dict[str, str]:
    """run -> the bucket holding ``metadata/<subpath>/<run>/results.json`` (evaluated in the checkpoint's region)."""
    fs = gcsfs.GCSFileSystem()
    out: dict[str, str] = {}
    for bucket in BUCKETS:
        for method in methods:
            for path in fs.glob(f"{bucket}/metadata/{subpath}/curation-{method}-expFM_natural-*/results.json"):
                out.setdefault(path.split("/")[-2], bucket)
    return out


def frozen_buckets() -> dict[str, str]:
    with MAIN_LISTING.open() as f:
        rows = csv.DictReader(f, delimiter="\t")
        return {
            r["name"].split("/")[2]: r["bucket"] for r in rows if r["name"].startswith("metadata/olmo_bpb_results/")
        }


_PLANS: dict[str, dict] = {}


def final_step(stem: str) -> int:
    method = stem.removeprefix("curation-").split("-expFM_natural-")[0]
    if method not in _PLANS:
        _PLANS[method] = {p.run_name_core: p for p in launch_10k_natural.enumerate_10k_natural_plans((method,))}
    return _PLANS[method][stem].train_steps - 1


def reeval_cells(runs: dict[str, list[str]], buckets: dict[str, str]) -> list[dict]:
    """One Tier 1 cell per paper checkpoint: run stem -> artifacts; region and path from its evaluation's bucket."""
    cells = []
    for stem, artifacts in sorted(runs.items()):
        bucket = buckets[stem]
        method = stem.removeprefix("curation-").split("-expFM_natural-")[0]
        size = stem.split("-expFM_natural-")[1]
        cells.append(
            {
                "cell": re.sub(r"-l\d+-", "-", f"{short_method(method)}-{size}".replace("+", "").lower()),
                "region": region_of(bucket),
                "run": stem,
                "checkpoint": f"gs://{bucket}/checkpoints/isoflop-curation/{stem}/hf/step-{final_step(stem)}",
                "artifacts": sorted(artifacts),
            }
        )
    return cells


def reeval_family(name: str, artifacts_text: str, compare: str, cells: list[dict], mmlu: bool = False) -> dict:
    asrun = yaml.safe_load(OLMO_BPB.read_text())
    base = mmlu_family(name, "", [], []) if mmlu else asrun
    return {
        "family": name,
        "tier": 1,
        "runner": "iris",
        "marin": PIN,
        "artifacts": sorted({a for c in cells for a in c["artifacts"]}),
        "summary": artifacts_text,
        "entry": base["entry"] if mmlu else "experiments/scaling_law_sweeps/olmo_bpb/run_olmo_bpb_eval.py",
        "compare": compare,
        "command": base["command"],
        "resources": base["resources"],
        "env": base["env"],
        "secrets": base["secrets"],
        "cells": cells,
    }


def plotted(records: list[dict], methods: tuple[str, ...]) -> list[str]:
    return [r["run_stem"] for r in records if r["method"] in methods and r["hidden_dim"] in PLOT_DIMS]


def main_cells(natural_cells: set[tuple[str, str]]) -> list[dict]:
    """fig:main-results, fig:single_spec and the c075 arms of fig:alt-baselines-olmix: one checkpoint each."""
    runs: dict[str, set[str]] = {}
    main = json.loads(MAIN_RECORDS.read_text())
    for stem in plotted(main, tuple({r["method"] for r in main})):
        runs.setdefault(stem, set()).add("fig:main-results")
    single = json.loads(SINGLE_RECORDS.read_text())
    gc = ("gc_llm_c075_10k_mix_olmixexact_lambda0p01", "gc_cascade_c075_10k_mix_olmixexact_lambda0p01")
    for stem in plotted(single, gc):
        runs.setdefault(stem, set()).add("fig:single_spec")
    c075 = (*gc, "resiliparse_c075_10k_mix_olmixexact_lambda0p01")
    for stem in plotted(json.loads(ALT_RECORDS.read_text()), c075):
        runs.setdefault(stem, set()).add("fig:alt-baselines-olmix")
    return reeval_cells({k: sorted(v) for k, v in runs.items()}, frozen_buckets())


def natural_reeval_cells() -> list[dict]:
    """fig:natural-mix's 200 natural runs, plus Atlantic-CC (released) of fig:alt-baselines-natural."""
    rows = list(csv.DictReader(NATURAL_CSV.open()))
    cells = {(r["hidden_dim"], r["budget"]) for r in rows}
    runs = {r["run_name"]: ["fig:natural-mix"] for r in rows}
    for r in rows:
        if r["method"] in {"resiliparse_c075_10k", "gc_llm_c075_10k_natural", "gc_cascade_c075_10k"}:
            runs[r["run_name"]].append("fig:alt-baselines-natural")
    for r in csv.DictReader(RELEASED_NATURAL_CSV.open()):
        if r["method"] == "atlantic_cc_10k" and (r["hidden_dim"], r["budget"]) in cells:
            runs[r["run_name"]] = ["fig:alt-baselines-natural"]
    methods = sorted({r["method"] for r in rows} | {"atlantic_cc_10k"})
    return reeval_cells(runs, listed_buckets("olmo_bpb_results", methods))


def mmlu_reeval_cells() -> list[dict]:
    """The rerun's MMLU-domain arm runs in the rollup fig:domain-comparison-* was drawn from."""
    arms = tuple(f"{g}_mix_{a}" for g in GRIDS for a in MMLU_ARMS)
    with gzip.open(MMLU_ROLLUP, "rt") as f:
        stems = sorted({r["run"] for r in csv.DictReader(f) if r["run"].removeprefix("curation-").startswith(arms)})
    stems = [s for s in stems if any(f"-d{d}-" in s for d in DOMAIN_WIDTHS)]
    runs = {s: ["fig:domain-comparison-1b", "fig:domain-comparison-157"] for s in stems}
    return reeval_cells(runs, listed_buckets("mmlu_target_models/5shot", list(arms)))


def dump(path: Path, header: str, body: dict) -> None:
    text = yaml.safe_dump(body, sort_keys=False, width=1000, default_flow_style=None)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header.rstrip() + "\n" + text)
    print("wrote", path, len(body.get("cells", ())), "cells")


def rerun_families() -> None:
    natural = [
        train_cell(p, region, arts)
        for method, (region, arts) in NATURAL.items()
        for p in plans(method, MAIN_WIDTHS, MAIN_MAX_BUDGET)
    ]
    general, domain, swarm, fits = [], [], [], []
    for grid, (region, arts_general, arts_mmlu) in GRIDS.items():
        # Figure 1's data panel plots each of the seven general arms' best Uncheatable Eval loss.
        arts = [*arts_general, "fig:headline-figure"]
        general += [train_cell(p, region, arts) for p in plans(f"{grid}_mix_{GENERAL}", MAIN_WIDTHS, MAIN_MAX_BUDGET)]
        for arm in MMLU_ARMS:
            domain += [
                train_cell(p, region, arts_mmlu) for p in plans(f"{grid}_mix_{arm}", DOMAIN_WIDTHS, DOMAIN_MAX_BUDGET)
            ]
        corpus_fits = fit_cells(grid, arts_general, arts_mmlu)
        (general_fit,) = [c for c in corpus_fits if c["metric"] == "bpb"]
        swarm.append(
            {
                "cell": short_corpus(grid),
                "region": general_fit["region"],
                "corpus": grid,
                "manifest": general_fit["manifest"],
                "artifacts": sorted({*arts_general, *arts_mmlu}),
            }
        )
        fits += corpus_fits
    nat_arts = sorted({a for c in natural for a in c["artifacts"]})
    gen_arts = sorted({a for c in general for a in c["artifacts"]})
    dom_arts = sorted({a for c in domain for a in c["artifacts"]})
    configs = SEC5 / "configs"
    dump(
        configs / "train-natural-rerun.yaml",
        HEADER_TRAIN.format(pin=PIN),
        train_family(
            "train-natural-rerun",
            nat_arts,
            "Retrain the natural (unmixed) runs of the eight corpora and of Atlantic-CC (released) filtered to the"
            " pool: 25 cells each (157M x 11, 998M x 8, 2.9B x 6 budgets); then train-eval-rerun.",
            "olmo_bpb of the retrained checkpoint against the paper's; statistical (seed, TPU type)",
            natural,
        ),
    )
    dump(
        configs / "train-grid-rerun.yaml",
        HEADER_TRAIN.format(pin=PIN),
        train_family(
            "train-grid-rerun",
            gen_arts,
            "Retrain the general Olmix arm (olmix_exact, lambda 0.01, R 30B, k 20) of the seven grid corpora: 25"
            " cells each; then train-eval-rerun.",
            "olmo_bpb and Uncheatable Eval of the retrained checkpoint against the paper's; statistical (seed,"
            " TPU type)",
            general,
        ),
    )
    dump(
        configs / "train-domain-grid-rerun.yaml",
        HEADER_TRAIN.format(pin=PIN),
        train_family(
            "train-domain-grid-rerun",
            dom_arts,
            "Retrain the three MMLU-domain arms (STEM, humanities, social sciences; lambda 0.05, R 100B, k 20) of the"
            " seven grid corpora at 157M and 998M up to 3e20 FLOPs: 18 cells per arm; then mmlu-eval-rerun.",
            "MMLU 5-shot choice log-probability of the retrained checkpoint against the paper's; statistical",
            domain,
        ),
    )
    dump(
        configs / "train-eval-rerun.yaml",
        HEADER_EVAL.format(train="train-natural-rerun and train-grid-rerun"),
        olmo_bpb_family(
            "train-eval-rerun",
            "train-natural-rerun and train-grid-rerun",
            sorted({*nat_arts, *gen_arts}),
            checkpoint_cells("train-natural-rerun", natural) + checkpoint_cells("train-grid-rerun", general),
        ),
    )
    dump(
        configs / "mmlu-eval-rerun.yaml",
        HEADER_EVAL.format(train="train-domain-grid-rerun"),
        mmlu_family("mmlu-eval-rerun", "train-domain-grid-rerun", dom_arts, domain),
    )
    dump(configs / "olmix-swarm-rerun.yaml", HEADER_SWARM, swarm_family(swarm))
    dump(configs / "olmix-fit-rerun.yaml", HEADER_FIT, fit_family(fits))
    exact = "; exact on the same TPU type (pass --tpu to pin the type that ran the original)"
    dump(
        configs / "olmo-bpb-rerun.yaml",
        HEADER_REEVAL,
        reeval_family(
            "olmo-bpb-rerun",
            "Re-evaluate each plotted checkpoint of the six main arms (and the GC arms of the single-spec and"
            " alt-baselines figures) on the 60 OLMo Base-Easy bpb tasks; Olmix-51 is their subset.",
            "per-task bpb against the run's results.json (listed in cache/rerun_dec1/olmo_bpb_gcs_listing.tsv), then"
            " the records re-dumped with the as-run loader against cache/rerun_dec1/olmix51_records_*.json" + exact,
            main_cells(set()),
        ),
    )
    dump(
        configs / "mmlu-rerun.yaml",
        HEADER_REEVAL,
        reeval_family(
            "mmlu-rerun",
            "Re-run MMLU 5-shot (mmlu_sl_verb) on each MMLU-domain arm checkpoint of the seven grid corpora in the"
            " rollup the domain-comparison figures read, then consolidate_model_evals on Iris.",
            "the rollup rows (cache/rerun_dec1/mmlu_rollup_asof_2026-11-30T155738Z.csv.gz) after consolidation" + exact,
            mmlu_reeval_cells(),
            mmlu=True,
        ),
    )
    dump(
        NATMIX / "configs/natural-olmo-bpb.yaml",
        HEADER_REEVAL,
        reeval_family(
            "natural-olmo-bpb",
            "Re-evaluate the 200 natural-mix checkpoints (eight corpora x 25 cells) and Atlantic-CC (released)'s"
            " natural runs on the 60 OLMo Base-Easy bpb tasks.",
            "Olmix-51 bpb per run against cache/natural_mix_rerun/natural_olmix51_points_rerun.csv (and"
            " app_alt_baselines' released_natural_olmix51.csv for Atlantic-CC)" + exact,
            natural_reeval_cells(),
        ),
    )


def released_families() -> None:
    # FineWeb-Edu (released)'s natural runs are also the domain-comparison figures' natural row.
    natural = [
        train_cell(p, region, ["fig:alt-baselines-natural", *(DOMAIN_ARTIFACTS if method == "fineweb_edu_10k" else [])])
        for method, region in RELEASED_NATURAL.items()
        for p in plans(method, MAIN_WIDTHS, MAIN_MAX_BUDGET)
    ]
    mix = [
        train_cell(p, region, arts)
        for grid, (region, arts) in RELEASED_MIX.items()
        for p in plans(f"{grid}_mix_{GENERAL}", MAIN_WIDTHS, MAIN_MAX_BUDGET)
    ]
    cells = natural + mix
    arts = sorted({a for c in cells for a in c["artifacts"]})
    configs = ALT / "configs"
    dump(
        configs / "alt-train-released.yaml",
        HEADER_TRAIN.format(pin=PIN),
        train_family(
            "alt-train-released",
            arts,
            "Retrain the released baselines filtered to the pool: the natural runs of DCLM-baseline, Nemotron-CC,"
            " FineWeb and FineWeb-Edu and the general Olmix arms of FineWeb and FineWeb-Edu, 25 cells each (the"
            " released DCLM-baseline and Nemotron-CC Olmix arms are train-grid cells); then alt-eval-released.",
            "olmo_bpb and Uncheatable Eval of the retrained checkpoint against the paper's; statistical (seed,"
            " TPU type)",
            cells,
        ),
    )
    rows = list(csv.DictReader(NATURAL_CSV.open()))
    main_cells_ = {(r["hidden_dim"], r["budget"]) for r in rows}
    released = {"dclm_10k", "nemotron_10k", "fineweb_cc_10k", "fineweb_edu_10k"}
    fineweb_mix = {f"{g}_mix_{GENERAL}" for g in ("fineweb_cc_10k", "fineweb_edu_10k")}
    runs = {
        r["run_name"]: ["fig:alt-baselines-natural"]
        for r in csv.DictReader(RELEASED_NATURAL_CSV.open())
        if r["method"] in released and (r["hidden_dim"], r["budget"]) in main_cells_
    }
    runs |= {
        r["run_name"]: ["fig:alt-baselines-natural"]
        for r in csv.DictReader(RELEASED_MIX_CSV.open())
        if r["method"] in fineweb_mix and int(r["hidden_dim"]) in PLOT_DIMS
    }
    exact = "; exact on the same TPU type (pass --tpu to pin the type that ran the original)"
    dump(
        configs / "alt-olmo-bpb.yaml",
        HEADER_REEVAL + "# The released DCLM-baseline and Nemotron-CC Olmix arms are cells of family olmo-bpb.\n",
        reeval_family(
            "alt-olmo-bpb",
            "Re-evaluate the released baselines' natural runs (DCLM-baseline, Nemotron-CC, FineWeb, FineWeb-Edu, the"
            " 25 cells of the main text) and FineWeb's and FineWeb-Edu's Olmix arms (their mixing gains in the"
            " appendix text) on the 60 OLMo Base-Easy bpb tasks.",
            "Olmix-51 bpb per run against cache/alt_baselines/released_{natural,mix}_olmix51.csv" + exact,
            reeval_cells(runs, listed_buckets("olmo_bpb_results", sorted(released | fineweb_mix))),
        ),
    )
    dump(
        configs / "alt-eval-released.yaml",
        HEADER_EVAL.format(train="alt-train-released"),
        olmo_bpb_family(
            "alt-eval-released",
            "alt-train-released",
            [a for a in arts if a not in DOMAIN_ARTIFACTS],
            checkpoint_cells(
                "alt-train-released",
                [{**c, "artifacts": [a for a in c["artifacts"] if a not in DOMAIN_ARTIFACTS]} for c in cells],
            ),
        ),
    )


if __name__ == "__main__":
    {RERUN: rerun_families, PAPER: released_families}[PIN]()
