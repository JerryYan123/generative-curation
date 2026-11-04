# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Reading constants out of vendored Marin source, and running vendored modules in isolation."""

import sys

import pytest

from generative_curation.pretraining.asrun import (
    class_constants,
    compiled_pattern,
    constant,
    function,
    marin_modules,
    pool_tokens,
)

SOURCE = """\
import jax  # never executed
import re

STEPS: int = 2**16
RCPARAMS = {"font.size": 22, "figure.dpi": 120}
STEM_RE = re.compile(r"^run-(?P<dim>\\d+)$")
NEGATIVE = -1e-7


class Recipe:
    lr: float = 0.0063
    name: str = "adamh"
    derived: float = jax.numpy.sqrt(2.0)


def double(path):
    return Path(path) / "x"
"""


def test_constants_come_from_literals_and_arithmetic_without_running_the_module(tmp_path):
    source = tmp_path / "plan.py"
    source.write_text(SOURCE)
    assert constant(source, "STEPS") == 65536
    assert constant(source, "RCPARAMS") == {"font.size": 22, "figure.dpi": 120}
    assert constant(source, "NEGATIVE") == -1e-7
    assert compiled_pattern(source, "STEM_RE").match("run-512")["dim"] == "512"
    assert class_constants(source, "Recipe") == {"lr": 0.0063, "name": "adamh"}
    with pytest.raises(KeyError):
        constant(source, "MISSING")


def test_a_function_runs_from_its_own_source_lines_with_the_given_globals(tmp_path):
    source = tmp_path / "plan.py"
    source.write_text(SOURCE)
    joined = function(source, "double", {"Path": lambda p: tmp_path / p})
    assert joined("a") == tmp_path / "a" / "x"


def test_pool_sizes_of_the_paper_arms_come_from_the_as_run_plan():
    tokens = pool_tokens()
    arm = "_10k_mix_olmixexact_lambda0p01"
    assert {m: tokens[m + arm] for m in ("dclm", "resiliparse", "lpv11", "lpv11_fastpipe_v2", "high_quality")} == {
        "dclm": 7_331_583_927,
        "resiliparse": 339_971_302_028,
        "lpv11": 111_324_334_812,
        "lpv11_fastpipe_v2": 91_653_647_234,
        "high_quality": 21_296_896_949,
    }
    assert tokens["lpv11_fastpipe_v2_upstreamrs" + arm] == 84_181_817_101
    assert tokens["lpv11_forkrs" + arm] == 94_404_061_562


def test_vendored_modules_cannot_reach_a_real_marin_checkout_and_leave_no_trace(tmp_path):
    module = tmp_path / "plot.py"
    module.write_text("import sys\nsys.path.insert(0, 'scratch/plots')\nVALUE = 3\n")
    path_before, modules_before = list(sys.path), set(sys.modules)
    with marin_modules([], [("experiments.scaling_law_sweeps.plot", module)]) as loaded:
        assert loaded["experiments.scaling_law_sweeps.plot"].VALUE == 3
        with pytest.raises(ModuleNotFoundError):
            __import__("experiments.scaling_law_sweeps.curation_plan")
    assert sys.path == path_before
    assert {name for name in set(sys.modules) - modules_before if name.startswith("experiments")} == set()
