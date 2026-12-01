# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Section 1 figures: ``fig:headline-figure`` (Figure 1) and ``fig:curation-examples`` (Figure 2).

Both are Keynote composites and ship as the exported PDFs. Figure 1's right panel was pasted from the matplotlib
render that ``.cache/gc_rerun/plot_fig1_rerun.py`` (Marin rerun snapshot ``54891ca34f``) drew at
2026-11-28T05:22:36Z from its points cache: its seven-arm variant (``_rerun7``, with Nemotron-CC (org)). That run
is replayed here unmodified on the frozen points cache, inside a scratch tree laid out like the Marin checkout
(the panel script writes beside itself), and the seven markers it plots (each arm's pool size and lowest
Uncheatable Eval loss, sizes up to 2.9B) are returned as values.
"""

import ast
import json
import runpy
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from generative_curation.pretraining.asrun import (
    METHOD_BUILDERS,
    SWEEPS,
    CurationMethod,
    constant,
    marin_modules,
    no_network,
    pool_tokens,
    scratch_tree,
)
from generative_curation.provenance import run_script, stub_module

HERE = Path(__file__).parent
CACHE = HERE / "cache"
FIGURE_1 = CACHE / "assets" / "Figure1-v8.pdf"
FIGURE_2 = CACHE / "assets" / "Figure2_v3.pdf"
RERUN = HERE / "vendored" / "rerun_20261201"
PANEL_POINTS = CACHE / "fig1_panel_rerun" / "points_cache_uncheatable_macro_loss_rerun.json"
# Where the rerun script sits in the Marin checkout, and where the panel script writes (beside its checkout).
RERUN_SCRIPT = ".cache/gc_rerun/plot_fig1_rerun.py"
PANEL_SCRIPT = "plot_olmixexact_min_bpb_vs_corpus.py"
PAPER_PLOTS = "scratch/plots/olmo_bpb_10k/paper"
PANEL_PDF = "olmixexact_min_uncheatable_macro_loss_vs_corpus_rerun7_linear.pdf"
BILLION = 1e9


def headline_figure(out_dir: Path) -> dict[str, float]:
    shutil.copyfile(FIGURE_1, out_dir / FIGURE_1.name)
    with rerun_tree() as tree:
        run_script(tree / RERUN_SCRIPT)
        shutil.move(tree / PAPER_PLOTS / PANEL_PDF, out_dir / PANEL_PDF)
        markers = panel_markers(tree)
    return {
        key: value
        for arm, (tokens, loss) in markers.items()
        for key, value in ((f"tokens_B:{arm}", tokens / BILLION), (f"min_loss:{arm}", loss))
    }


def panel_markers(tree: Path) -> dict[str, tuple[int, float]]:
    """Arm (corpus key) -> (pool tokens, lowest loss), selected as the script's ``render`` selects them.

    Reads the rerun script's arm table and points cache, and the panel's size filter, inside ``tree``.
    """
    script = runpy.run_path(str(tree / RERUN_SCRIPT), run_name="gencur_plot_fig1_rerun")
    panel, arms, suffix = script["fig"], script["ARMS"], script["SFX"]
    dims = set(panel.DEFAULT_DIMS)
    best: dict[str, float] = {}
    for point in json.loads(script["CACHE"].read_text()):
        if point["method"] in arms and point["dim"] in dims:
            best[point["method"]] = min(best.get(point["method"], point["value"]), point["value"])
    return {m.removesuffix(suffix): (panel.METHODS[m].d_obs_tokens, best[m]) for m in arms}


def rerun_pool_tokens(curation_plan: Path) -> dict[str, int]:
    """``METHODS[m].d_obs_tokens`` for the plan's literal entries and its ``**{...}`` comprehension entries.

    The rerun snapshot builds the Nemotron-CC and c075 arms in dict comprehensions over literal tuples
    (``f"{grid}_mix_{arm}": _grid_mix_method(..., base, grid, ...)``); each is expanded without executing the
    plan: the generators' literal tuples bind the names, the f-string key is formatted from them, and the second
    builder argument names the tokenized cache, whose size ``_D_OBS_DEFAULTS`` gives.
    """
    tokens = pool_tokens(curation_plan)
    d_obs = constant(curation_plan, "_D_OBS_DEFAULTS")
    methods = next(
        node.value
        for node in ast.parse(curation_plan.read_text()).body
        if isinstance(node, ast.AnnAssign | ast.Assign)
        and "METHODS" in [getattr(t, "id", None) for t in getattr(node, "targets", [getattr(node, "target", None)])]
    )
    for key, value in zip(methods.keys, methods.values, strict=True):
        if key is not None or not isinstance(value, ast.DictComp):
            continue
        call = value.value
        if not (isinstance(call, ast.Call) and getattr(call.func, "id", None) in METHOD_BUILDERS):
            continue
        for names in _bindings(value.generators):
            method = eval(compile(ast.Expression(value.key), str(curation_plan), "eval"), {"__builtins__": {}}, names)
            base = call.args[1]
            tokens[method] = d_obs[names[base.id] if isinstance(base, ast.Name) else ast.literal_eval(base)]
    return tokens


def _bindings(generators: list[ast.comprehension]) -> Iterator[dict[str, object]]:
    """Every assignment of the comprehension's loop names, each generator looping over a literal tuple."""
    if not generators:
        yield {}
        return
    first, rest = generators[0], generators[1:]
    if first.ifs:
        raise ValueError("comprehension filters are not expanded")
    for item in ast.literal_eval(first.iter):
        target = first.target
        names = (
            {target.id: item}
            if isinstance(target, ast.Name)
            else {t.id: v for t, v in zip(target.elts, item, strict=True)}
        )
        for more in _bindings(rest):
            yield names | more


@contextmanager
def rerun_tree() -> Iterator[Path]:
    """A scratch Marin checkout with the rerun script, the panel script and its points cache.

    The Marin modules they import are installed: the plotting modules executed from their vendored copies,
    the rest stand-ins with constants parsed from the vendored sources and cloud readers that refuse.
    """
    files = {
        RERUN_SCRIPT: RERUN / Path(RERUN_SCRIPT).name,
        f"experiments/scaling_law_sweeps/{PANEL_SCRIPT}": RERUN / PANEL_SCRIPT,
        f"{PAPER_PLOTS}/{PANEL_POINTS.name}": PANEL_POINTS,
    }
    loader = RERUN / "plot_olmo_bpb_by_size_10k.py"
    stand_ins = [
        stub_module(
            f"{SWEEPS}.curation_plan",
            METHODS={m: CurationMethod(t) for m, t in rerun_pool_tokens(RERUN / "curation_plan.py").items()},
        ),
        stub_module(
            f"{SWEEPS}.plot_loss_vs_tokens_by_size",
            PAPER_RCPARAMS=constant(RERUN / "plot_loss_vs_tokens_by_size.py", "PAPER_RCPARAMS"),
        ),
        stub_module(
            f"{SWEEPS}.plot_olmo_bpb_by_size_10k",
            DEFAULT_TOKENS_PREFIX=constant(loader, "DEFAULT_TOKENS_PREFIX"),
            EXCLUDED_RUN_STEMS=constant(loader, "EXCLUDED_RUN_STEMS"),
            _load_records=no_network,
            _open_gcs=no_network,
        ),
        stub_module("fsspec", filesystem=no_network),
    ]
    with scratch_tree(files) as tree:
        vendored = [
            (f"{SWEEPS}.plot_olmixexact_bpb_by_size", RERUN / "plot_olmixexact_bpb_by_size.py"),
            (f"{SWEEPS}.plot_olmixexact_uncheatable_by_size", RERUN / "plot_olmixexact_uncheatable_by_size.py"),
            (f"{SWEEPS}.plot_olmixexact_min_bpb_vs_corpus", tree / "experiments/scaling_law_sweeps" / PANEL_SCRIPT),
        ]
        with marin_modules(stand_ins, vendored):
            yield tree


def curation_examples(out_dir: Path) -> None:
    shutil.copyfile(FIGURE_2, out_dir / FIGURE_2.name)
