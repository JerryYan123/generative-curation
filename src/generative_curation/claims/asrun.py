# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""As-run Marin sources that claims read their constants from, and readers that parse them without running them.

The files under ``vendored/<commit>/`` are byte copies, pinned with their Marin paths in that directory's
``SHA256SUMS``. Most import JAX, Levanter, vLLM or cloud clients, so they are parsed, never imported: a keyword
argument written as a literal in a call, a literal under a dict key, an ``argparse`` default, or the positional
arguments of a constructor call (top-level literals: ``generative_curation.pretraining.asrun.constant``). The readers
take any Python file, so they also read the as-run files other sections vendor.
"""

import ast
from collections.abc import Iterator
from pathlib import Path

from generative_curation.registry import Vendored

REPO_ROOT = Path(__file__).resolve().parents[3]
TAG = "d3ebceb6bc"  # Marin lpv11-8m-as-run
VENDORED_DIR = Path(__file__).resolve().parent / "vendored" / TAG
SUMS = VENDORED_DIR / "SHA256SUMS"  # "<sha256>  <path in Marin>" per vendored file


def _vendored() -> tuple[Vendored, ...]:
    entries = []
    for line in SUMS.read_text().splitlines():
        sha256, marin_path = line.split()
        path = (VENDORED_DIR / Path(marin_path).name).relative_to(REPO_ROOT).as_posix()
        entries.append(Vendored(path=path, sha256=sha256, origin=f"Marin {TAG} {marin_path}"))
    return tuple(entries)


VENDORED = _vendored()


def source(name: str) -> Path:
    """The vendored copy of the as-run file ``name`` (its basename)."""
    for item in VENDORED:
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
