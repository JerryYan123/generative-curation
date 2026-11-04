# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Option-B scaling-law fit of the budget-aware appendix: winner regions (``fig:winner_regions``) and the
fitted parameters (``tab:scaling-fit-params``).

The as-paper V3 script (Marin 84077cbfd2) fits the law with basin-hopping and caches the fit under a key that
hashes its own source. The committed file was reformatted after the paper's fit was cached, so it would refit
(about 4 minutes, landing on the same parameters). Tier 0 instead hands the script the frozen parameters: the
script's ``fit_w1_cached`` is replaced by a loader of ``fit_params_V3.json`` whose predictions come from the
script's own ``_predict_optionB``; everything else runs unmodified.
"""

import json
import types
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from generative_curation.pretraining.asrun import SWEEPS, marin_modules

VENDORED = Path(__file__).parent / "vendored"
SCRIPT = VENDORED / "84077cbfd2" / "plot_quality_winner_regions__optionB_trust_blend__V3_2026_05_25.py"
MODULE = f"{SWEEPS}.plot_quality_winner_regions__optionB_trust_blend__V3_2026_05_25"
# The paper's arguments (render of 2026-05-26 03:07:00 PDT); defaults: top2_mix blending, 600-point grid.
PAPER_ARGS = (
    "--warcs", "100", "500", "7925398",
    "--log-n-ranges", "7.8,10", "7.8,10.699", "7.8,13",
    "--log-c-ranges", "17,21", "17,22", "17,30",
    "--min-tokens", "4e7",
    "--trust-threshold", "0.95",
    "--smooth-sigma", "2.0",
    "--boundary-min-logc", "none", "none", "22.5",
    "--chinchilla-panels", "3",
    "--fig-height", "6.0",
    "--suffix", "V3_h60",
)  # fmt: skip
PARAMS_KEY = "params_E_C_beta_B_delta_alpha_RD_Rdecay"
SHARED = ("E", "C", "beta", "R_D", "R_decay")
PER_SPEC = {"B": 3, "delta": 4, "alpha": 5}  # positions in each spec's parameter vector


def render_winner_regions(gold_csv: Path, fit_params: Path, bootstrap: Path, out_dir: Path) -> None:
    argv = [*PAPER_ARGS, "--gold-csv", str(gold_csv), "--bootstrap-npz", str(bootstrap), "--output-dir", str(out_dir)]
    with _v3() as v3:
        v3.fit_w1_cached = _frozen_fit(v3, json.loads(fit_params.read_text()))
        v3.main(argv)


def fit_table(gold_csv: Path, fit_params: Path) -> dict[str, float]:
    """The fitted parameters, per-spec R² and aggregate RMSE, computed as the V3 script's ``main`` logs them."""
    params = json.loads(fit_params.read_text())
    with _v3() as v3:
        rows = v3.load_gold(gold_csv)
        fits = _frozen_fit(v3, params)(rows, n_restarts=None, refit=False)["fits"]
        values = {name: params[name] for name in SHARED}
        squares, count = 0.0, 0
        for method in v3.METHODS_ORDER:
            loss = rows[rows["method"] == method][v3.METRIC].to_numpy(dtype=float)
            residual = float(np.sum((loss - fits[method]["pred"]) ** 2))
            values[f"R2/{method}"] = 1 - residual / float(np.sum((loss - loss.mean()) ** 2))
            values.update({f"{name}/{method}": fits[method]["params"][i] for name, i in PER_SPEC.items()})
            squares, count = squares + residual, count + len(loss)
        values["rmse"] = (squares / count) ** 0.5
        values["runs"] = count
    return values


@contextmanager
def _v3() -> Iterator[types.ModuleType]:
    with marin_modules([], [(MODULE, SCRIPT)]) as modules:
        yield modules[MODULE]


def _frozen_fit(v3: types.ModuleType, params: dict):
    """A stand-in for ``fit_w1_cached`` returning the frozen fit in the shape ``fit_w1`` returns."""

    def fit_w1_cached(df_fit, n_restarts, refit):
        fits = {}
        for method, spec in params["per_spec"].items():
            vector = tuple(np.float64(x) for x in spec[PARAMS_KEY])
            rows = df_fit[df_fit["method"] == method]
            predicted = v3._predict_optionB(
                vector,
                rows["parameters"].to_numpy(float),
                rows["tokens"].to_numpy(float),
                rows["U_eff"].to_numpy(float),
            )
            fits[method] = {"params": vector, "pred": predicted}
        return {
            "E": params["E"],
            "R_D": params["R_D"],
            "C_shared": params["C"],
            "beta_shared": params["beta"],
            "R_decay": params["R_decay"],
            "fits": fits,
        }

    return fit_w1_cached
