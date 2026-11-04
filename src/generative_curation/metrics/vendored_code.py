# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Import the as-paper scripts in ``vendored/`` as modules, without running their command-line entry points.

The scripts are byte copies and import one another by top-level name (``srs_grid`` imports ``wrap_compare``), so
the directory is on ``sys.path`` while they load; ``sys.path`` is restored afterwards, including the entry
``content_fidelity`` adds for itself.
"""

import importlib
import sys
import types
from pathlib import Path

VENDORED = Path(__file__).parent / "vendored"


def vendored_module(name: str) -> types.ModuleType:
    """The vendored script ``vendored/<name>.py``, imported once under its own top-level name."""
    if name in sys.modules:
        return sys.modules[name]
    saved = list(sys.path)
    sys.path.insert(0, str(VENDORED))
    try:
        return importlib.import_module(name)
    finally:
        sys.path[:] = saved
