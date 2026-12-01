# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run the as-run Marin plotting scripts, vendored byte for byte, on frozen inputs and without Marin.

``vendored/`` holds one directory per source state: ``d3ebceb6bc`` (the as-run tag), a transcript replay,
an inferred as-paper state, or the author's working tree on a given day. The scripts import a few Marin
modules that, imported for real, would pull in JAX, Levanter and cloud clients. Each is replaced by a
stand-in carrying only the names the scripts read, taken from the vendored Marin source: constants are
parsed as literals and never executed, and a module a script uses whole is executed from its vendored copy
under the name the script imports. The ``experiments`` packages are stand-ins as well, so an unplanned
import fails instead of reaching a Marin checkout that happens to be importable.
"""

import ast
import functools
import importlib.util
import logging
import operator
import re
import shutil
import subprocess
import sys
import tempfile
import types
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from generative_curation.provenance import stub_module, stub_modules
from generative_curation.render.env import environment_pins

logger = logging.getLogger(__name__)

VENDORED = Path(__file__).parent / "vendored"
TAG = VENDORED / "d3ebceb6bc"  # Marin lpv11-8m-as-run
SWEEPS = "experiments.scaling_law_sweeps"
PACKAGES = ("experiments", "experiments.data_mixing", SWEEPS, f"{SWEEPS}.olmo_bpb")
CURATION_PLAN = TAG / "curation_plan.py"
PAPER_STYLE = TAG / "plot_loss_vs_tokens_by_size.py"
CORE_V2 = TAG / "plot_core_v2_by_size_10k.py"
# The curation plan's builders whose second argument names the tokenized cache, the key of _D_OBS_DEFAULTS.
METHOD_BUILDERS = ("_method", "_grid_mix_method")
# A crop with other pdfcrop or Ghostscript versions can move the bounding box the paper's wrapper records.
CROP_PINS = ("pdfcrop", "ghostscript")
_NO_NAMES: Mapping[str, object] = types.MappingProxyType({})
_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


@dataclass(frozen=True)
class CurationMethod:
    """The field of Marin's ``CurationMethod`` that the plots read: the corpus size in tokens."""

    d_obs_tokens: int


def constant(source: Path, name: str) -> object:
    """The value of the top-level assignment to ``name`` in ``source``; it may use literals and arithmetic only."""
    return _evaluate(_assigned(_parse(source).body, name, source))


def class_constants(source: Path, class_name: str) -> dict[str, object]:
    """The literal field defaults (``lr_base: float = 0.0063``) of class ``class_name`` in ``source``."""
    for node in _parse(source).body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {
                item.target.id: _evaluate(item.value)
                for item in node.body
                if isinstance(item, ast.AnnAssign) and item.value is not None and _is_literal(item.value)
            }
    raise KeyError(f"{source.name} defines no class {class_name}")


def compiled_pattern(source: Path, name: str) -> re.Pattern[str]:
    """The regular expression of a top-level ``name = re.compile(r"...")`` in ``source``."""
    call = _assigned(_parse(source).body, name, source)
    if not (isinstance(call, ast.Call) and ast.unparse(call.func) == "re.compile" and len(call.args) == 1):
        raise ValueError(f"{source.name}: {name} is not re.compile(<pattern>)")
    return re.compile(_evaluate(call.args[0]))


def function(source: Path, name: str, namespace: Mapping[str, object]) -> Callable:
    """Top-level function ``name`` of ``source``, executed from its own source lines with ``namespace`` as globals."""
    text = source.read_text()
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            scope = dict(namespace)
            exec(compile(ast.get_source_segment(text, node), str(source), "exec"), scope)
            return scope[name]
    raise KeyError(f"{source.name} defines no function {name}")


def pool_tokens(curation_plan: Path = CURATION_PLAN) -> dict[str, int]:
    """``METHODS[m].d_obs_tokens`` for every method the curation plan builds from a literal cache name.

    An entry is either literal (``"m": _method("m", "cache", ...)``) or unpacked from a dict comprehension whose
    loops run over literal tuples (``**{f"{grid}_mix_{arm}": _grid_mix_method(..., base, ...) for grid, base in
    (...) for arm, ... in (...)}``); any other entry is skipped.
    """
    body = _parse(curation_plan).body
    d_obs = _evaluate(_assigned(body, "_D_OBS_DEFAULTS", curation_plan))
    tokens = {}
    for key, call, names in _method_entries(_assigned(body, "METHODS", curation_plan)):
        if not (isinstance(call, ast.Call) and getattr(call.func, "id", None) in METHOD_BUILDERS):
            continue
        try:
            method, cache = _evaluate(key, names), _evaluate(call.args[1], names)
        except ValueError:
            continue
        tokens[method] = d_obs[cache]
    return tokens


def curation_plan_stand_in(source: Path = CURATION_PLAN) -> types.ModuleType:
    """``curation_plan``: each method's pool size, from the curation plan at ``source``."""
    methods = {m: CurationMethod(t) for m, t in pool_tokens(source).items()}
    return stub_module(f"{SWEEPS}.curation_plan", METHODS=methods)


def core_v2_stand_in() -> types.ModuleType:
    """``plot_core_v2_by_size_10k``: the set of OlmixExact arms the BPB plots load."""
    return stub_module(
        f"{SWEEPS}.plot_core_v2_by_size_10k", OLMIXEXACT_COMPARE_METHODS=constant(CORE_V2, "OLMIXEXACT_COMPARE_METHODS")
    )


def paper_style_stand_in() -> types.ModuleType:
    """``plot_loss_vs_tokens_by_size``: the paper's rcParams and its pdfcrop step, the names other plots import."""
    crop = function(PAPER_STYLE, "crop_pdf_to_ink", {"subprocess": subprocess, "Path": Path})
    return stub_module(
        f"{SWEEPS}.plot_loss_vs_tokens_by_size",
        PAPER_RCPARAMS=constant(PAPER_STYLE, "PAPER_RCPARAMS"),
        crop_pdf_to_ink=_where_crop_tools_match(crop),
    )


def no_network(*_args, **_kwargs):
    raise RuntimeError("the as-run scripts read cloud storage only on paths a frozen render never takes")


@contextmanager
def marin_modules(
    stand_ins: Sequence[types.ModuleType], vendored: Sequence[tuple[str, Path]] = ()
) -> Iterator[dict[str, types.ModuleType]]:
    """Install the stand-ins, then execute each vendored module, in order, under the Marin name given.

    A vendored module may import the stand-ins and any module loaded before it. ``sys.modules`` and
    ``sys.path`` are restored afterwards.
    """
    modules = {name: stub_module(name, __path__=[]) for name in PACKAGES}
    modules.update({module.__name__: module for module in stand_ins})
    names = [name for name, _ in vendored]
    saved_path = list(sys.path)
    with stub_modules(modules):
        saved = {name: sys.modules[name] for name in names if name in sys.modules}
        try:
            yield {name: _execute(name, path) for name, path in vendored}
        finally:
            for name in names:
                sys.modules.pop(name, None)
            sys.modules.update(saved)
            sys.path[:] = saved_path


@contextmanager
def scratch_tree(files: Mapping[str, Path]) -> Iterator[Path]:
    """A temporary directory holding a byte copy of each file at its relative path."""
    with tempfile.TemporaryDirectory(prefix="gencur-") as scratch:
        root = Path(scratch)
        for relative, source in files.items():
            target = root / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        yield root


@functools.cache
def crop_tools_match_paper() -> bool:
    return all(pin.ok for pin in environment_pins() if pin.name in CROP_PINS)


def _where_crop_tools_match(crop: Callable[[Path], None]) -> Callable[[Path], None]:
    def crop_pdf_to_ink(path: Path) -> None:
        if crop_tools_match_paper():
            crop(path)
        else:
            logger.warning("pdfcrop/Ghostscript differ from the paper's; %s stays uncropped (same drawing)", path)

    return crop_pdf_to_ink


def _execute(name: str, path: Path) -> types.ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@functools.cache
def _parse_text(text: str) -> ast.Module:
    return ast.parse(text)


def _parse(source: Path) -> ast.Module:
    return _parse_text(source.read_text())


def _assigned(body: Sequence[ast.stmt], name: str, source: Path) -> ast.expr:
    for node in body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets):
            return node.value
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", None) == name and node.value is not None:
            return node.value
    raise KeyError(f"{source.name} assigns no top-level {name}")


def _is_literal(node: ast.expr) -> bool:
    try:
        _evaluate(node)
    except ValueError:
        return False
    return True


def _method_entries(methods: ast.Dict) -> Iterator[tuple[ast.expr, ast.expr, Mapping[str, object]]]:
    """Each (key, value, loop variables) of a dict display, expanding ``**{comprehension}`` entries."""
    for key, value in zip(methods.keys, methods.values, strict=True):
        if key is not None:
            yield key, value, _NO_NAMES
            continue
        if not isinstance(value, ast.DictComp):
            continue
        try:
            bindings = list(_bindings(value.generators, _NO_NAMES))
        except ValueError:
            continue
        for names in bindings:
            yield value.key, value.value, names


def _bindings(generators: Sequence[ast.comprehension], names: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    """Every assignment of a comprehension's loop variables; loops must run over literal sequences, unfiltered."""
    if not generators:
        yield names
        return
    first, rest = generators[0], generators[1:]
    if first.ifs or first.is_async:
        raise ValueError(f"not a literal comprehension: {ast.unparse(first)}")
    for item in _evaluate(first.iter, names):
        yield from _bindings(rest, {**names, **_bind(first.target, item)})


def _bind(target: ast.expr, item: object) -> dict[str, object]:
    if isinstance(target, ast.Name):
        return {target.id: item}
    if isinstance(target, ast.Tuple) and all(isinstance(e, ast.Name) for e in target.elts):
        return {e.id: v for e, v in zip(target.elts, item, strict=True)}
    raise ValueError(f"not a literal loop target: {ast.unparse(target)}")


def _evaluate(node: ast.expr, names: Mapping[str, object] = _NO_NAMES) -> object:
    """A literal or arithmetic expression (``2**16``, ``-1e-7``) evaluated without executing code.

    ``names`` binds loop variables of a comprehension being expanded; they may appear bare or in f-strings.
    """
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name) and node.id in names:
        return names[node.id]
    if isinstance(node, ast.JoinedStr):
        return "".join(_formatted(part, names) for part in node.values)
    if isinstance(node, ast.Tuple):
        return tuple(_evaluate(e, names) for e in node.elts)
    if isinstance(node, ast.List):
        return [_evaluate(e, names) for e in node.elts]
    if isinstance(node, ast.Set):
        return {_evaluate(e, names) for e in node.elts}
    if isinstance(node, ast.Dict) and None not in node.keys:
        return {_evaluate(k, names): _evaluate(v, names) for k, v in zip(node.keys, node.values, strict=True)}
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.operand, names))
    if isinstance(node, ast.BinOp) and type(node.op) in _OPERATORS:
        return _OPERATORS[type(node.op)](_evaluate(node.left, names), _evaluate(node.right, names))
    raise ValueError(f"not a literal expression: {ast.unparse(node)}")


def _formatted(part: ast.expr, names: Mapping[str, object]) -> str:
    """One piece of an f-string: literal text, or a bare ``{name}`` with no conversion or format spec."""
    if isinstance(part, ast.Constant):
        return part.value
    if isinstance(part, ast.FormattedValue) and part.conversion == -1 and part.format_spec is None:
        return str(_evaluate(part.value, names))
    raise ValueError(f"not a literal f-string part: {ast.unparse(part)}")
