# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Vendored as-paper code: byte-identity checks, and running it unmodified.

As-paper plotting and analysis scripts ship byte for byte, each pinned by sha256 in the registry. A thin
wrapper runs one the way ``python script.py ARGS`` would, after installing stand-ins for imports the
script needs but this repository does not carry (a Marin module used only for a constant table, say).
"""

import os
import runpy
import sys
import types
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from generative_curation.cache import sha256_file
from generative_curation.registry import Vendored

_NOTHING: Mapping = types.MappingProxyType({})


@dataclass(frozen=True)
class ProvenanceProblem:
    path: str
    message: str


def verify_vendored(root: Path, vendored: Sequence[Vendored]) -> list[ProvenanceProblem]:
    problems = []
    for item in vendored:
        path = root / item.path
        if not path.is_file():
            problems.append(ProvenanceProblem(item.path, "missing"))
        elif sha256_file(path) != item.sha256:
            problems.append(
                ProvenanceProblem(item.path, "differs from its pinned sha256; vendored files are byte copies")
            )
    return problems


def stub_module(name: str, **attributes: object) -> types.ModuleType:
    """A stand-in module carrying only ``attributes``."""
    module = types.ModuleType(name)
    module.__dict__.update(attributes)
    return module


@contextmanager
def stub_modules(modules: Mapping[str, types.ModuleType]) -> Iterator[None]:
    """Install ``modules`` (and empty parent packages they need) in ``sys.modules`` for the duration."""
    parents = {name.rsplit(".", depth)[0] for name in modules for depth in range(1, name.count(".") + 1)}
    names = set(modules) | parents
    saved = {name: sys.modules[name] for name in names if name in sys.modules}
    for parent in sorted(parents - set(modules) - set(saved)):
        sys.modules[parent] = stub_module(parent, __path__=[])
    sys.modules.update(modules)
    try:
        yield
    finally:
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(saved)


@contextmanager
def environment(values: Mapping[str, str]) -> Iterator[None]:
    """Set environment variables for the duration, restoring the previous values afterwards."""
    saved = {key: os.environ.get(key) for key in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def run_script(
    script: Path,
    argv: Sequence[str] = (),
    *,
    env: Mapping[str, str] = _NOTHING,
    stubs: Mapping[str, types.ModuleType] = _NOTHING,
) -> None:
    """Run ``script`` as ``python script ARGV`` would: as ``__main__``, its directory first on ``sys.path``."""
    saved_argv, saved_path = sys.argv, list(sys.path)
    sys.argv = [str(script), *argv]
    sys.path.insert(0, str(script.parent))
    try:
        with environment(env), stub_modules(stubs):
            runpy.run_path(str(script), run_name="__main__")
    finally:
        sys.argv = saved_argv
        sys.path[:] = saved_path
