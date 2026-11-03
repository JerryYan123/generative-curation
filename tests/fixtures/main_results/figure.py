# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fig:main-results fixture: the as-run Olmix-51 BPB-by-size script, unmodified, on the 127 points it plotted.

The script (Marin working tree of 2026-11-01 23:41 PST, whose defaults are the paper's flags) imports four
Marin modules, of which only data reaches the figure, so stand-ins carry that data: the loader returns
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
# PAPER_RCPARAMS of experiments/scaling_law_sweeps/plot_loss_vs_tokens_by_size.py at Marin lpv11-8m-as-run.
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
        f"{SWEEPS}.plot_core_v2_by_size_10k": stub_module(
            f"{SWEEPS}.plot_core_v2_by_size_10k", OLMIXEXACT_COMPARE_METHODS=frozenset(pool_sizes)
        ),
        f"{SWEEPS}.plot_loss_vs_tokens_by_size": stub_module(
            f"{SWEEPS}.plot_loss_vs_tokens_by_size", PAPER_RCPARAMS=PAPER_RCPARAMS
        ),
        f"{SWEEPS}.plot_olmo_bpb_by_size_10k": stub_module(
            f"{SWEEPS}.plot_olmo_bpb_by_size_10k", _load_records=lambda _methods: list(records)
        ),
    }
    run_script(SCRIPT, ["--output-dir", str(out_dir)], stubs=stubs)
