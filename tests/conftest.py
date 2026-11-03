# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture
def fixtures() -> Path:
    """The render-harness fixtures (read-only; copy them before editing)."""
    return FIXTURES


@pytest.fixture
def fixtures_copy(tmp_path: Path) -> Path:
    """A writable copy of the render-harness fixtures."""
    target = tmp_path / "fixtures"
    shutil.copytree(FIXTURES, target, ignore=shutil.ignore_patterns("__pycache__"))
    return target
