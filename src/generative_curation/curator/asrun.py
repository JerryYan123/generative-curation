# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import the vendored curator under the module names it ran with.

``vendored/pipelines/`` and ``vendored/extraction_specs.py`` are byte copies of Marin's
``experiments/baseline_collection/`` at the as-run tag ``lpv11-8m-as-run`` (``d3ebceb6bc``). The pipeline modules
import each other by absolute name (``from experiments.baseline_collection.pipelines.chunking import ...``), so
instead of editing them this module puts the vendored directory in ``sys.modules`` as
``experiments.baseline_collection.pipelines`` while it imports them, keeps the loaded modules itself, and then
takes the as-run names out again: nothing named ``experiments`` stays imported, so a Marin checkout on the path
can neither shadow the vendored copy nor be shadowed by it.

Every vendored module imports only the standard library at import time; resiliparse, transformers and vLLM load
inside the functions that call them. Importing ``pipeline_specs`` runs the as-run prompt check
(``verify_prompt_manifest``), which raises if a vendored prompt differs from its certified sha256.
"""

import importlib
import importlib.util
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType

PACKAGE = "experiments.baseline_collection.pipelines"
SPECS_MODULE = "experiments.baseline_collection.extraction_specs"
VENDORED = Path(__file__).parent / "vendored"
PIPELINES_DIR = VENDORED / "pipelines"
PROMPTS_DIR = PIPELINES_DIR / "prompts"
PROMPT_MANIFEST = PROMPTS_DIR / "SHA256SUMS.txt"
SPECS_FILE = VENDORED / "extraction_specs.py"
PARENTS = ("experiments", "experiments.baseline_collection")

# Loaded vendored modules by their as-run names, the package itself included.
_LOADED: dict[str, ModuleType] = {}


@contextmanager
def as_run_names() -> Iterator[None]:
    """Put the vendored package and its loaded modules in ``sys.modules`` under their as-run names, for imports."""
    foreign = sys.modules.get(PACKAGE)
    if foreign is not None and foreign is not _LOADED.get(PACKAGE):
        raise ImportError(f"{PACKAGE} is already imported from {list(foreign.__path__)}, not {PIPELINES_DIR}")
    if PACKAGE not in _LOADED:
        _LOADED[PACKAGE] = _package()
    # ``from experiments.baseline_collection.pipelines import two_stage`` also binds the top-level package, so the
    # parents need entries too; empty stand-ins keep a Marin checkout's own ``experiments`` from being imported.
    parents = {name: _namespace(name) for name in PARENTS if name not in sys.modules}
    sys.modules.update(parents)
    sys.modules.update({name: m for name, m in _LOADED.items() if name != SPECS_MODULE})
    try:
        yield
    finally:
        for name in [n for n in sys.modules if n == PACKAGE or n.startswith(f"{PACKAGE}.")]:
            loaded = sys.modules.pop(name)
            if Path(getattr(loaded, "__file__", None) or "").parent == PIPELINES_DIR:
                _LOADED[name] = loaded
        for name, stand_in in parents.items():
            if sys.modules.get(name) is stand_in:
                del sys.modules[name]


def module(name: str) -> ModuleType:
    """One vendored pipeline module by its short name, e.g. ``module("pipeline_specs")``."""
    full = f"{PACKAGE}.{name}"
    if full not in _LOADED:
        with as_run_names():
            importlib.import_module(full)
    return _LOADED[full]


def extraction_specs() -> ModuleType:
    """The vendored single-spec module: ``SPECS`` and the HQ, MQ and LQ rule texts."""
    if SPECS_MODULE not in _LOADED:
        if SPECS_MODULE in sys.modules:
            raise ImportError(f"{SPECS_MODULE} is already imported from {sys.modules[SPECS_MODULE].__file__}")
        spec = importlib.util.spec_from_file_location(SPECS_MODULE, SPECS_FILE)
        loaded = importlib.util.module_from_spec(spec)
        sys.modules[SPECS_MODULE] = loaded  # dataclasses look the module up while decorating
        try:
            spec.loader.exec_module(loaded)
        finally:
            del sys.modules[SPECS_MODULE]
        _LOADED[SPECS_MODULE] = loaded
    return _LOADED[SPECS_MODULE]


def _namespace(name: str) -> ModuleType:
    package = ModuleType(name)
    package.__path__ = []
    return package


def _package() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        PACKAGE, PIPELINES_DIR / "__init__.py", submodule_search_locations=[str(PIPELINES_DIR)]
    )
    package = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(package)
    return package
