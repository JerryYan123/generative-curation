# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""As-run Marin sources that claims read their constants from, and readers that parse them without running them.

The files under ``vendored/<commit>/`` (the lpv11-8m-as-run tag) and ``vendored/rerun_20261201/`` (Marin
``54891ca34f``, the as-run snapshot of the c075 rerun the final paper reports) are byte copies, pinned with their
Marin paths in that directory's ``SHA256SUMS``. Most import JAX, Levanter, vLLM or cloud clients, so they are
parsed, never imported: a keyword argument written as a literal in a call, a literal under a dict key, an
``argparse`` default, the positional arguments of a constructor call, or a dict keyed by module names (top-level
literals: ``generative_curation.pretraining.asrun.constant``). The readers take any Python file, so they also read
the as-run files other sections vendor.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

from generative_curation.registry import Vendored

REPO_ROOT = Path(__file__).resolve().parents[3]
TAG = "d3ebceb6bc"  # Marin lpv11-8m-as-run
RERUN = "54891ca34f"  # Marin rerun as-run snapshot, 2026-12-01
VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / TAG
RERUN_DIR = Path(__file__).resolve().parent / "vendored" / "rerun_20261201"
SUMS = "SHA256SUMS"  # "<sha256>  <path in Marin>" per vendored file


def _vendored(directory: Path, origin: str) -> tuple[Vendored, ...]:
    entries = []
    for line in (directory / SUMS).read_text().splitlines():
        sha256, marin_path = line.split()
        path = (directory / Path(marin_path).name).relative_to(REPO_ROOT).as_posix()
        entries.append(Vendored(path=path, sha256=sha256, origin=f"{origin} {marin_path}"))
    return tuple(entries)


VENDORED = _vendored(VENDORED_DIR, f"Marin {TAG}")
RERUN_VENDORED = _vendored(RERUN_DIR, f"Marin {RERUN} (rerun as-run snapshot)")


def source(name: str) -> Path:
    """The vendored copy of the lpv11-8m-as-run file ``name`` (its basename)."""
    return _find(VENDORED, name)


def rerun_source(name: str) -> Path:
    """The vendored copy of the rerun as-run file ``name`` (its basename)."""
    return _find(RERUN_VENDORED, name)


def _find(vendored: tuple[Vendored, ...], name: str) -> Path:
    for item in vendored:
        if Path(item.path).name == name:
            return REPO_ROOT / item.path
    raise KeyError(f"no vendored source named {name}")


def keyword_literals(path: Path, keyword: str) -> list[object]:
    """Every literal value passed as ``keyword=...`` to a call in ``path``."""
    return list(_literals(kw.value for call in _calls(path) for kw in call.keywords if kw.arg == keyword))


def dict_literals(path: Path, key: str) -> list[object]:
    """Every literal value stored under string ``key`` in a dict display in ``path``."""
    return list(
        _literals(
            value
            for node in ast.walk(_tree(path))
            if isinstance(node, ast.Dict)
            for k, value in zip(node.keys, node.values, strict=True)
            if isinstance(k, ast.Constant) and k.value == key
        )
    )


def argparse_default(path: Path, flag: str) -> object:
    """The ``default=`` of ``add_argument(flag, ...)`` in ``path``."""
    for call in _calls(path):
        if _function_name(call) == "add_argument" and call.args and ast.literal_eval(call.args[0]) == flag:
            [default] = [ast.literal_eval(kw.value) for kw in call.keywords if kw.arg == "default"]
            return default
    raise KeyError(f"{path.name} has no add_argument({flag!r})")


def constructor_args(path: Path, constructor: str, within: str | None = None) -> list[tuple[object, ...]]:
    """The literal positional arguments of every ``constructor(...)`` call in ``path``.

    ``within`` limits the search to the value of that top-level assignment (e.g. one list of patterns).
    """
    root = _tree(path) if within is None else _assigned(path, within)
    calls = (n for n in ast.walk(root) if isinstance(n, ast.Call) and _function_name(n) == constructor)
    return [tuple(ast.literal_eval(a) for a in call.args) for call in calls]


def name_keyed_dict(path: Path, name: str) -> dict[str, object]:
    """A top-level dict display keyed by module names (``RELEASED = {DCLM: 4.0e12}``), keyed by those names."""
    value = _assigned(path, name)
    if not isinstance(value, ast.Dict) or not all(isinstance(k, ast.Name) for k in value.keys):
        raise ValueError(f"{path.name}: {name} is not a dict display keyed by names")
    return {k.id: ast.literal_eval(v) for k, v in zip(value.keys, value.values, strict=True)}


def _assigned(path: Path, name: str) -> ast.expr:
    [value] = [
        node.value
        for node in _tree(path).body
        if isinstance(node, ast.Assign) and any(getattr(t, "id", None) == name for t in node.targets)
    ]
    return value


def _tree(path: Path) -> ast.Module:
    return ast.parse(path.read_text())


def _calls(path: Path) -> Iterator[ast.Call]:
    return (node for node in ast.walk(_tree(path)) if isinstance(node, ast.Call))


def _function_name(call: ast.Call) -> str | None:
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)


def _literals(nodes: Iterator[ast.expr]) -> Iterator[object]:
    for node in nodes:
        try:
            yield ast.literal_eval(node)
        except ValueError:
            continue  # a value computed at run time (args.x, a variable), not a setting written in the source
