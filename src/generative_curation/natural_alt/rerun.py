# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the c075 rerun's plotting drivers, vendored byte for byte, on the snapshots they drew from.

The natural-mix and alternative-baseline appendices were drawn on 2026-11-30 from the rerun's as-run tree (Marin
``54891ca34f``) by three drivers, ``.cache/gc_rerun/natural_mix_rerun.py``, ``alt_baselines.py`` and
``plot_fig11_rerun.py``, and by ``plot_olmixexact_bpb_by_size`` from the command line. The drivers find each other,
their snapshots and their output directories by paths relative to the Marin checkout, and they pull GCS or W&B only
when a snapshot is missing. A frozen render therefore lays the vendored files and the cached snapshots out as that
checkout had them, in a scratch tree, and runs the driver there as ``python script ARGV`` would.

The Marin modules the drivers import are stand-ins: constants parsed from the vendored source (never executed), the
two plotting modules executed whole from their vendored copies, the record loader serving frozen records, and every
GCS and W&B client of the refresh paths replaced by an object that raises when used.
"""

import ast
import contextlib
import functools
import io
import itertools
import shutil
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType

from generative_curation.pretraining.asrun import CurationMethod, constant, marin_modules, scratch_tree
from generative_curation.pretraining.olmo_bpb import BpbRecord
from generative_curation.provenance import run_script, stub_module

VENDORED = Path(__file__).parent / "vendored" / "rerun_20261201"
SWEEPS = "experiments.scaling_law_sweeps"
CURATION_PLAN = VENDORED / "curation_plan.py"
PAPER_STYLE = VENDORED / "plot_loss_vs_tokens_by_size.py"
LOADER = VENDORED / "plot_olmo_bpb_by_size_10k.py"
BPB_SCRIPT = "plot_olmixexact_bpb_by_size.py"
UNCHEATABLE_SCRIPT = "plot_olmixexact_uncheatable_by_size.py"
NATURAL_DRIVER = "natural_mix_rerun.py"
ALT_DRIVER = "alt_baselines.py"
UNCHEATABLE_DRIVER = "plot_fig11_rerun.py"
# Where each vendored script sat in the Marin checkout.
TREE = {
    NATURAL_DRIVER: f".cache/gc_rerun/{NATURAL_DRIVER}",
    ALT_DRIVER: f".cache/gc_rerun/{ALT_DRIVER}",
    UNCHEATABLE_DRIVER: f".cache/gc_rerun/{UNCHEATABLE_DRIVER}",
    "plot_natural.py": "scratch/natural_mix_ablation/plot_natural.py",
    BPB_SCRIPT: f"experiments/scaling_law_sweeps/{BPB_SCRIPT}",
    UNCHEATABLE_SCRIPT: f"experiments/scaling_law_sweeps/{UNCHEATABLE_SCRIPT}",
}
# Plotting modules the drivers import whole, in dependency order.
PLOTTERS = (BPB_SCRIPT, UNCHEATABLE_SCRIPT)
# The curation plan's builders whose second argument names the tokenized cache, the key of _D_OBS_DEFAULTS.
METHOD_BUILDERS = ("_method", "_grid_mix_method")
# Names the drivers import but use only to re-pull GCS or W&B.
REFRESH_ONLY = {
    "fsspec": ("filesystem",),
    "wandb": ("Api",),
    f"{SWEEPS}.launch_10k_natural": ("enumerate_10k_natural_plans",),
    f"{SWEEPS}.plot_fourway_natural_olmix_bpb": ("_CELL_RE", "RESULTS_PREFIX", "SUITES", "_results", "suite_bpb"),
}


@dataclass(frozen=True)
class RefreshOnly:
    """A name a driver uses only on its refresh path; using it in a frozen render is an error."""

    name: str

    def _refuse(self, *_args, **_kwargs):
        raise RuntimeError(f"{self.name} re-pulls GCS or W&B, which a frozen render never does")

    __call__ = __getitem__ = __iter__ = _refuse


@functools.cache
def pool_tokens(curation_plan: Path = CURATION_PLAN) -> dict[str, int]:
    """``METHODS[m].d_obs_tokens`` of the rerun's curation plan, for every method built from a literal cache name.

    Besides literal entries, the plan's ``METHODS`` unpacks dict comprehensions over literal tuples (the Nemotron
    reproduction and c075 arms); each is expanded by binding its loop variables, still without executing the module.
    """
    d_obs = constant(curation_plan, "_D_OBS_DEFAULTS")
    methods = _assignment(curation_plan, "METHODS")
    tokens: dict[str, int] = {}
    for key, value in zip(methods.keys, methods.values, strict=True):
        if key is not None:
            _add_method(tokens, key, value, {}, d_obs)
        elif isinstance(value, ast.DictComp):
            for scope in _bindings(value.generators, {}):
                _add_method(tokens, value.key, value.value, scope, d_obs)
    return tokens


def static_constant(source: Path, name: str, *scope_names: str) -> object:
    """Top-level ``name`` of ``source``: a literal that may use the literal top-level constants ``scope_names``."""
    return _static(_assignment(source, name), {n: constant(source, n) for n in scope_names})


def _assignment(source: Path, name: str) -> ast.expr:
    for node in ast.parse(source.read_text()).body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return node.value
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name and node.value is not None:
            return node.value
    raise KeyError(f"{source.name} assigns no top-level {name}")


def _add_method(tokens: dict[str, int], key: ast.expr, call: ast.expr, scope: dict, d_obs: dict[str, int]) -> None:
    builder = isinstance(call, ast.Call) and getattr(call.func, "id", None) in METHOD_BUILDERS
    if builder and _is_static(key, scope) and _is_static(call.args[1], scope):
        tokens[_static(key, scope)] = d_obs[_static(call.args[1], scope)]


def _bindings(generators: Sequence[ast.comprehension], scope: dict) -> Iterator[dict]:
    if not generators:
        yield scope
        return
    first, rest = generators[0], generators[1:]
    if first.ifs or first.is_async:
        raise ValueError(f"unsupported comprehension: {ast.unparse(first)}")
    for item in _static(first.iter, scope):
        yield from _bindings(rest, {**scope, **_bind(first.target, item)})


def _bind(target: ast.expr, value: object) -> dict:
    if isinstance(target, ast.Name):
        return {target.id: value}
    if isinstance(target, ast.Tuple):
        return dict(itertools.chain.from_iterable(_bind(t, v).items() for t, v in zip(target.elts, value, strict=True)))
    raise ValueError(f"unsupported loop target: {ast.unparse(target)}")


def _is_static(node: ast.expr, scope: dict) -> bool:
    try:
        _static(node, scope)
    except ValueError:
        return False
    return True


def _static(node: ast.expr, scope: dict) -> object:
    """A literal, a bound name, or a tuple, dict, f-string or string concatenation of those."""
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in scope:
        return scope[node.id]
    if isinstance(node, ast.Tuple):
        return tuple(_static(e, scope) for e in node.elts)
    if isinstance(node, ast.Dict) and None not in node.keys:
        return {_static(k, scope): _static(v, scope) for k, v in zip(node.keys, node.values, strict=True)}
    if isinstance(node, ast.JoinedStr):
        return "".join(str(_static(v, scope)) for v in node.values)
    if isinstance(node, ast.FormattedValue) and node.conversion == -1 and node.format_spec is None:
        return _static(node.value, scope)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _static(node.left, scope) + _static(node.right, scope)
    raise ValueError(f"not static: {ast.unparse(node)}")


def stand_ins(records: Sequence[BpbRecord] = ()) -> list[ModuleType]:
    """The Marin modules the rerun's drivers import, with ``records`` behind the olmo_bpb record loader."""
    refresh = [
        stub_module(module, **{name: RefreshOnly(f"{module}.{name}") for name in names})
        for module, names in REFRESH_ONLY.items()
    ]
    return [
        *refresh,
        stub_module(f"{SWEEPS}.curation_plan", METHODS={m: CurationMethod(t) for m, t in pool_tokens().items()}),
        stub_module(f"{SWEEPS}.plot_loss_vs_tokens_by_size", PAPER_RCPARAMS=constant(PAPER_STYLE, "PAPER_RCPARAMS")),
        _loader_stand_in(records),
    ]


def _loader_stand_in(records: Sequence[BpbRecord]) -> ModuleType:
    """``plot_olmo_bpb_by_size_10k`` with its all-region GCS scan replaced by ``records``."""

    def _load_records(include_methods):
        return [r for r in records if include_methods is None or r.method in include_methods]

    return stub_module(
        f"{SWEEPS}.plot_olmo_bpb_by_size_10k",
        BpbRecord=BpbRecord,
        EXCLUDED_RUN_STEMS=constant(LOADER, "EXCLUDED_RUN_STEMS"),
        _load_records=_load_records,
    )


@contextlib.contextmanager
def rerun_modules(
    root: Path = VENDORED, records: Sequence[BpbRecord] = (), extra: Sequence[tuple[str, Path]] = ()
) -> Iterator[dict[str, ModuleType]]:
    """The stand-ins, then the plotting modules found under ``root`` and ``extra`` executed in order under their names.

    ``root`` is the vendored directory, or a scratch tree laid out as ``TREE`` (the Uncheatable plotter writes its
    figures next to its own file).
    """
    where = (lambda name: root / name) if root == VENDORED else (lambda name: root / TREE[name])
    plotters = [(f"{SWEEPS}.{Path(name).stem}", where(name)) for name in PLOTTERS]
    with marin_modules(stand_ins(records), [*plotters, *extra]) as modules:
        yield modules


def run_driver(
    script: str,
    argv: Sequence[str],
    snapshots: Mapping[str, Path],
    outputs: Mapping[str, str],
    out_dir: Path,
    records: Sequence[BpbRecord] = (),
) -> str:
    """Run vendored ``script`` as ``python script ARGV`` from the root of a scratch Marin checkout.

    Args:
        script: a key of ``TREE``.
        argv: its command-line arguments.
        snapshots: checkout path -> cache file, laid out where the driver reads its snapshot.
        outputs: checkout path the driver writes -> file name in ``out_dir`` (the name the paper gave the copy).
        out_dir: where the outputs go.
        records: the olmo_bpb records ``plot_olmixexact_bpb_by_size`` loads.

    Returns:
        What the driver printed.
    """
    out_dir = out_dir.resolve()
    files = {path: VENDORED / name for name, path in TREE.items()} | dict(snapshots)
    printed = io.StringIO()
    with scratch_tree(files) as tree, contextlib.chdir(tree):
        with rerun_modules(tree, records), contextlib.redirect_stdout(printed):
            run_script(tree / TREE[script], argv)
        for produced, name in outputs.items():
            shutil.move(tree / produced, out_dir / name)
    return printed.getvalue()
