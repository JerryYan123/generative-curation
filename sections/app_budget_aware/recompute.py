# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Tier 1 for the budget-aware appendix: the Option-B refit and the B=100 bootstrap, against the frozen cache.

The refit runs the vendored V3 script's own ``fit_w1`` (basin-hopping seed 0, 100 restarts) on the cached 299-row
gold CSV and compares every parameter bit for bit with ``fit_params_V3.json``. The bootstrap runs the as-paper
``bootstrap_trust_regions__optionB.py`` unmodified, in the directory layout it expects, on its own input: the
298-row ``warc_scaling_streamlined__FROZEN.csv`` (one HQ run fewer than the gold CSV). Both scripts and the fit
helpers they import (``fit_muennighoff_v2.py``, ``fit_muennighoff.py``) are layer-2 inputs (row L2-040).

The bootstrap stacks each resample's winner grid in completion order and does not record seeds, so its rows are
compared as a multiset; the per-cell winner fractions the figure draws do not depend on the order.

Both scripts read their CSV with pandas' default float parser, which is not correctly rounded and whose last bit
depends on the platform's build (on the paper's macOS arm64 machine 523 of the gold CSV's numeric cells differ from
``float(text)``). The fit is ill-conditioned enough that this moves it to another basin. ``dump-parse`` records the
values one machine parsed (as exact JSON floats) and ``--parsed`` makes the scripts' ``pd.read_csv`` return them, so a
run elsewhere can use the paper machine's numbers.

    python sections/app_budget_aware/recompute.py refit --fit-helpers DIR
    python sections/app_budget_aware/recompute.py bootstrap-seeds --fit-helpers DIR --script BOOT.py \
        --gold-csv CSV --seeds 0 1
    python sections/app_budget_aware/recompute.py bootstrap-run --fit-helpers DIR --script BOOT.py \
        --gold-csv CSV --npz-out NPZ
    python sections/app_budget_aware/recompute.py bootstrap-compare --npz NPZ
    python sections/app_budget_aware/recompute.py dump-parse --csv CSV [--csv CSV ...] --out PARSED.json
"""

import argparse
import collections
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from generative_curation.pretraining.asrun import marin_modules, scratch_tree
from generative_curation.recompute.parity import Check, FamilyResult, Match, exact, sha256_file, write_result
from generative_curation.registry import load_registry
from generative_curation.render.env import paper_render
from generative_curation.scaling_law.option_b import MODULE, PARAMS_KEY, SCRIPT, render_winner_regions

REPO = Path(__file__).resolve().parents[2]
CACHE = Path(__file__).parent / "cache" / "fit"
GOLD_CSV = CACHE / "warc_scaling_streamlined.csv"
FIT_PARAMS = CACHE / "fit_params_V3.json"
FIT_MANIFEST = CACHE / "optionB__d2be9deaf4535c26.json"
BOOTSTRAP = CACHE / "optionB_bootstrap_B100.npz"
DEFAULT_OUT = REPO / ".cache" / "recompute" / "results"
HELPERS = ("fit_muennighoff_v2.py", "fit_muennighoff.py")
N_RESTARTS = 100
SHARED = {"E": "E", "C": "C_shared", "beta": "beta_shared", "R_D": "R_D", "R_decay": "R_decay"}
METHODS = ("low_quality", "med_quality", "high_quality")
WARCS = (100, 500, 7_925_398)
BOOT_SCRIPT_PATH = "scratch/plots/PLANNING_SANDBOX/bootstrap_trust_regions__optionB.py"
BOOT_GOLD_PATH = "scratch/plots/PLANNING_SANDBOX/gold/warc_scaling_streamlined__FROZEN.csv"
BOOT_OUT_PATH = "scratch/plots/bootstrap_results/optionB_bootstrap_B100.npz"
FIGURE = "fig:winner_regions"


class ParsedPandas:
    """``pandas`` whose ``read_csv`` answers with values parsed on another machine (keyed by file name)."""

    def __init__(self, frames: dict[str, pd.DataFrame]):
        self._frames = frames

    def read_csv(self, path, *args, **kwargs) -> pd.DataFrame:
        return self._frames[Path(path).name].copy()

    def __getattr__(self, name: str):
        return getattr(pd, name)


def dump_parse(csvs: list[Path]) -> dict:
    """This machine's ``pd.read_csv`` of each CSV: column order, dtypes and values (JSON floats are exact)."""
    out = {}
    for path in csvs:
        df = pd.read_csv(path)
        out[path.name] = {
            "sha256": sha256_file(path),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "columns": {c: df[c].tolist() for c in df.columns},
        }
    return out


def load_parse(path: Path | None) -> ParsedPandas | None:
    if path is None:
        return None
    frames = {
        name: pd.DataFrame({c: pd.Series(v, dtype=d["dtypes"][c]) for c, v in d["columns"].items()})
        for name, d in json.loads(path.read_text()).items()
    }
    return ParsedPandas(frames)


@contextmanager
def fit_helpers_importable(helpers: Path) -> Iterator[None]:
    """Put the fit helpers on ``sys.path`` (they import each other by bare name); forget them afterwards."""
    sys.path.insert(0, str(helpers))
    try:
        yield
    finally:
        sys.path.remove(str(helpers))
        for name in ("fit_muennighoff_v2", "fit_muennighoff"):
            sys.modules.pop(name, None)


def refit(helpers: Path, gold_csv: Path, parsed: ParsedPandas | None = None) -> dict:
    """Run the V3 script's ``fit_w1`` on the gold CSV; the parameters, RMSE and data hash it produces."""
    with fit_helpers_importable(helpers), marin_modules([], [(MODULE, SCRIPT)]) as modules:
        v3 = modules[MODULE]
        if parsed is not None:
            v3.pd = parsed
        rows = v3.load_gold(gold_csv)
        res = v3.fit_w1(rows, n_restarts=N_RESTARTS)
        squares, count = 0.0, 0
        for method in v3.METHODS_ORDER:
            loss = rows[rows["method"] == method][v3.METRIC].to_numpy(dtype=float)
            squares += float(np.sum((loss - res["fits"][method]["pred"]) ** 2))
            count += len(loss)
        return {
            "shared": {name: float(res[key]) for name, key in SHARED.items()},
            "per_spec": {m: [float(x) for x in res["fits"][m]["params"]] for m in v3.METHODS_ORDER},
            "rmse": (squares / count) ** 0.5,
            "n_rows": count,
            "data_hash": v3._data_hash(rows),
        }


def refit_checks(fit: dict) -> list[Check]:
    frozen = json.loads(FIT_PARAMS.read_text())
    manifest = json.loads(FIT_MANIFEST.read_text())
    checks = [exact(f"shared/{name}", fit["shared"][name], frozen[name]) for name in SHARED]
    for method in METHODS:
        checks.append(exact(f"{method}/params", fit["per_spec"][method], frozen["per_spec"][method][PARAMS_KEY]))
    checks.append(exact("rmse (fit-cache manifest)", fit["rmse"], manifest["rmse"]))
    checks.append(exact("rows", fit["n_rows"], manifest["n_rows"]))
    checks.append(exact("data_hash (fit-cache manifest)", fit["data_hash"], manifest["data_hash"]))
    return checks


def boot_tree(helpers: Path, script: Path, gold_csv: Path) -> dict[str, Path]:
    """The files of the as-paper layout: the script resolves its CSV and helpers relative to the Marin root."""
    files = {f"scratch/plots/{name}": helpers / name for name in HELPERS}
    return files | {BOOT_SCRIPT_PATH: script, BOOT_GOLD_PATH: gold_csv}


def run_bootstrap(helpers: Path, script: Path, gold_csv: Path, npz_out: Path) -> None:
    """Run the as-paper bootstrap script's ``main`` (its own 8-worker pool) and keep its npz."""
    with scratch_tree(boot_tree(helpers, script, gold_csv)) as root:
        subprocess.run([sys.executable, BOOT_SCRIPT_PATH], cwd=root, check=True)
        npz_out.parent.mkdir(parents=True, exist_ok=True)
        npz_out.write_bytes((root / BOOT_OUT_PATH).read_bytes())


def bootstrap_seeds(
    helpers: Path, script: Path, gold_csv: Path, seeds: list[int], parsed: ParsedPandas | None = None
) -> dict[int, dict[int, np.ndarray]]:
    """Winner grids of single resamples, through the script's ``_run_one_bootstrap`` (one process)."""
    with fit_helpers_importable(helpers):
        spec = importlib.util.spec_from_file_location("bootstrap_trust_regions__optionB", script)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        module.GOLD_CSV = gold_csv
        if parsed is not None:
            module.pd = parsed
        out = {}
        for seed in seeds:
            got_seed, winners = module._run_one_bootstrap(seed)
            if winners is None:
                raise RuntimeError(f"bootstrap seed {seed} failed")
            out[got_seed] = winners
        return out


def row_digest(row: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()


def multiset_overlap(frozen: np.ndarray, computed: np.ndarray) -> int:
    """How many stacked grids the two arrays share, ignoring their order."""
    a = collections.Counter(row_digest(r) for r in frozen)
    b = collections.Counter(row_digest(r) for r in computed)
    return sum((a & b).values())


def winner_fractions(winners: np.ndarray) -> np.ndarray:
    """Per-cell share of resamples won by each spec, ``(n_specs, n_C, n_N)``; the order of resamples is irrelevant."""
    return np.stack([(winners == i).mean(axis=0) for i in range(len(METHODS))], axis=0)


def compare_npz(computed: dict[str, np.ndarray], frozen: dict[str, np.ndarray]) -> list[Check]:
    checks = []
    for key in sorted(k for k in frozen if not k.startswith("winners_")):
        a, b = np.asarray(computed[key]), np.asarray(frozen[key])
        same = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
        checks.append(Check(key, a.tolist(), b.tolist(), Match.EXACT if same else Match.DIFF))
    for warcs in WARCS:
        key = f"winners_W{warcs}"
        a, b = computed[key], frozen[key]
        shared = multiset_overlap(b, a)
        checks.append(exact(f"{key}: resamples shared (as a multiset)", f"{shared}/{len(a)}", f"{len(b)}/{len(b)}"))
        fa, fb = winner_fractions(a), winner_fractions(b)
        changed = int(np.sum(np.argmax(fa, axis=0) != np.argmax(fb, axis=0)))
        trust = int(np.sum((fa.max(axis=0) >= 0.95) != (fb.max(axis=0) >= 0.95)))
        checks.append(
            Check(
                f"{key}: winner fractions",
                {
                    "max_abs_diff": float(np.abs(fa - fb).max()),
                    "consensus_cells_changed": changed,
                    "trust95_cells_changed": trust,
                    "cells": int(fa[0].size),
                },
                "identical",
                Match.EXACT if np.array_equal(fa, fb) else Match.DIFF,
            )
        )
    return checks


def seed_checks(grids: dict[int, dict[int, np.ndarray]], frozen: dict[str, np.ndarray]) -> list[Check]:
    checks = []
    for warcs in WARCS:
        index = {row_digest(r): i for i, r in enumerate(frozen[f"winners_W{warcs}"])}
        for seed, winners in sorted(grids.items()):
            row = index.get(row_digest(winners[warcs]))
            match = Match.EXACT if row is not None else Match.DIFF
            checks.append(Check(f"seed {seed} W{warcs}: equal to a frozen resample", row, "a row of the npz", match))
    return checks


def render_md5(npz: Path) -> dict[str, str]:
    """Render ``fig:winner_regions`` with ``npz`` as its bootstrap; md5 of each output file."""
    artifact = next(a for a in load_registry(REPO / "registry.yaml").artifacts if a.id == FIGURE)
    with tempfile.TemporaryDirectory(prefix="gencur-") as tmp:
        out = Path(tmp)
        with paper_render(artifact.render):
            render_winner_regions(GOLD_CSV, FIT_PARAMS, npz, out)
        return {o.file: hashlib.md5((out / o.file).read_bytes()).hexdigest() for o in artifact.outputs}


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("refit")
    p.add_argument("--fit-helpers", type=Path, required=True)
    p.add_argument("--gold-csv", type=Path, default=GOLD_CSV)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--family", default="appl_refit")
    p.add_argument("--parsed", type=Path, help="read the CSV as another machine parsed it (dump-parse output)")
    for name in ("bootstrap-seeds", "bootstrap-run"):
        p = sub.add_parser(name)
        p.add_argument("--fit-helpers", type=Path, required=True)
        p.add_argument("--script", type=Path, required=True)
        p.add_argument("--gold-csv", type=Path, required=True)
        p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    sub.choices["bootstrap-seeds"].add_argument("--seeds", type=int, nargs="+", required=True)
    sub.choices["bootstrap-seeds"].add_argument("--family", default="appl_bootstrap_seeds")
    sub.choices["bootstrap-seeds"].add_argument("--parsed", type=Path, help="as for refit")
    sub.choices["bootstrap-run"].add_argument("--npz-out", type=Path, required=True)
    p = sub.add_parser("bootstrap-compare")
    p.add_argument("--npz", type=Path, required=True)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--family", default="appl_bootstrap")
    p.add_argument("--render", action="store_true", help="also redraw the figure with the recomputed npz")
    p = sub.add_parser("dump-parse")
    p.add_argument("--csv", type=Path, action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.cmd == "dump-parse":
        args.out.write_text(json.dumps(dump_parse(args.csv)) + "\n")
        print(f"wrote {args.out}")
        return 0

    if args.cmd == "bootstrap-run":
        run_bootstrap(args.fit_helpers, args.script, args.gold_csv, args.npz_out)
        print(f"wrote {args.npz_out} (sha256 {sha256_file(args.npz_out)})")
        return 0
    if args.cmd == "refit":
        inputs = {"gold_csv": sha256_file(args.gold_csv)} | {n: sha256_file(args.fit_helpers / n) for n in HELPERS}
        result = FamilyResult(
            args.family,
            [FIGURE, "tab:scaling-fit-params"],
            inputs,
            refit_checks(refit(args.fit_helpers, args.gold_csv, load_parse(args.parsed))),
            notes=f"fit_w1 of the vendored V3 script; {sys.platform}",
        )
    elif args.cmd == "bootstrap-seeds":
        inputs = {"script": sha256_file(args.script), "gold_csv": sha256_file(args.gold_csv)}
        grids = bootstrap_seeds(args.fit_helpers, args.script, args.gold_csv, args.seeds, load_parse(args.parsed))
        result = FamilyResult(
            args.family,
            [FIGURE],
            inputs,
            seed_checks(grids, load_npz(BOOTSTRAP)),
            notes=f"single resamples through _run_one_bootstrap; {sys.platform}",
        )
    else:
        computed = load_npz(args.npz)
        checks = compare_npz(computed, load_npz(BOOTSTRAP))
        if args.render:
            frozen_md5 = {
                o.file: o.md5
                for o in next(a for a in load_registry(REPO / "registry.yaml").artifacts if a.id == FIGURE).outputs
            }
            checks += [exact(f"render {f}", md5, frozen_md5[f]) for f, md5 in render_md5(args.npz).items()]
        result = FamilyResult(args.family, [FIGURE], {"npz": sha256_file(args.npz)}, checks)
    path = write_result(result, args.out)
    print(f"{result.family}: {result.match.value} {result.counts()} -> {path}")
    return 1 if result.match is Match.DIFF else 0


if __name__ == "__main__":
    raise SystemExit(main())
