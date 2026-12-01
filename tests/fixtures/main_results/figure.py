# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fig:main-results fixture: the as-run Olmix-51 BPB-by-size script, unmodified, on the 150 points it plotted.

The script (Marin 54891ca34f, the c075 rerun's as-run snapshot) runs with the render command of 2026-11-28
05:13Z and writes under that command's suffix; the output is renamed to the paper's file name. It imports
three Marin modules, of which only data reaches the figure, so stand-ins carry that data: the loader returns
``records.json`` (what the as-run loader returned at render time), the method table carries each arm's
pool size, and the style module carries the as-run rcParams.
"""

import json
from dataclasses import dataclass
from pathlib import Path

from generative_curation.provenance import run_script, stub_module

HERE = Path(__file__).parent
SCRIPT = HERE / "vendored" / "plot_olmixexact_bpb_by_size.py"
RECORDS = HERE / "records.json"
SWEEPS = "experiments.scaling_law_sweeps"
DRAWN, PAPER = "olmixexact_olmix51_bpb_by_size_rerun_20261128_final", "olmixexact_olmix51_bpb_by_size_5arm"
ARM = "_10k_mix_olmixexact_lambda0p01"
ARMS = [
    f"{a}{ARM}"
    for a in (
        "dclm_repro",
        "resiliparse_c075",
        "nemotron_repro_full",
        "nemotron_repro_org",
        "gc_llm_c075",
        "gc_cascade_c075",
    )
]
ARGV = [
    "--methods", *ARMS, "--relabel", f"dclm_repro{ARM}=DCLM", f"nemotron_repro_org{ARM}=Nemotron-CC (org)",
    "--recolor", f"nemotron_repro_org{ARM}=#fdae6b", "--suffix", "_rerun_20261128_final",
]  # fmt: skip
# PAPER_RCPARAMS of experiments/scaling_law_sweeps/plot_loss_vs_tokens_by_size.py (lpv11-8m-as-run = 54891ca34f).
PAPER_RCPARAMS = {
    "font.family": "DejaVu Sans",
    "font.size": 22,
    "axes.titlesize": 30,
    "axes.labelsize": 22,
    "xtick.labelsize": 19,
    "ytick.labelsize": 19,
    "legend.fontsize": 16,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 1.2,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
    "legend.frameon": False,
    "figure.dpi": 120,
}


@dataclass(frozen=True)
class BpbRecord:
    """The fields of the as-run loader's record that the script reads."""

    run_stem: str
    method: str
    hidden_dim: int
    tokens: float
    total_params: int
    bpb: dict[str, float]


@dataclass(frozen=True)
class Method:
    d_obs_tokens: int


def render(out_dir: Path) -> None:
    data = json.loads(RECORDS.read_text())
    records = [
        BpbRecord(
            r["run_stem"],
            r["method"],
            r["hidden_dim"],
            r["tokens"],
            r["total_params"],
            {"olmix51_bpb": r["olmix51_bpb"]},
        )
        for r in data["records"]
    ]
    pool_sizes = data["d_obs_tokens"]
    stubs = {
        f"{SWEEPS}.curation_plan": stub_module(
            f"{SWEEPS}.curation_plan", METHODS={m: Method(tokens) for m, tokens in pool_sizes.items()}
        ),
        f"{SWEEPS}.plot_loss_vs_tokens_by_size": stub_module(
            f"{SWEEPS}.plot_loss_vs_tokens_by_size", PAPER_RCPARAMS=PAPER_RCPARAMS
        ),
        f"{SWEEPS}.plot_olmo_bpb_by_size_10k": stub_module(
            f"{SWEEPS}.plot_olmo_bpb_by_size_10k", _load_records=lambda _methods: list(records)
        ),
    }
    run_script(SCRIPT, [*ARGV, "--output-dir", str(out_dir)], stubs=stubs)
    for suffix in (".pdf", ".png"):
        (out_dir / f"{DRAWN}{suffix}").replace(out_dir / f"{PAPER}{suffix}")
