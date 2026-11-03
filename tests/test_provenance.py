# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import sys

from generative_curation.cache import sha256_file
from generative_curation.provenance import run_script, stub_module, verify_vendored
from generative_curation.registry import Vendored

SCRIPT = """\
import json, os, sys
from experiments.sweeps.plan import METHODS
json.dump({"argv": sys.argv[1:], "cost": os.environ["COST"], "methods": METHODS}, open(sys.argv[1], "w"))
"""


def test_vendored_files_must_stay_byte_copies(tmp_path):
    script = tmp_path / "plot.py"
    script.write_text("print('as paper')\n")
    pinned = Vendored(path="plot.py", sha256=sha256_file(script), origin="as-paper")
    assert verify_vendored(tmp_path, [pinned]) == []
    script.write_text("print('cleaned up')\n")
    missing = Vendored(path="gone.py", sha256=pinned.sha256, origin="as-paper")
    assert [(p.path, p.message.split(";")[0]) for p in verify_vendored(tmp_path, [pinned, missing])] == [
        ("plot.py", "differs from its pinned sha256"),
        ("gone.py", "missing"),
    ]


def test_run_script_behaves_like_python_script_args_and_cleans_up(tmp_path, monkeypatch):
    monkeypatch.delenv("COST", raising=False)
    script = tmp_path / "plot.py"
    script.write_text(SCRIPT)
    out = tmp_path / "out.json"
    argv_before, path_before = list(sys.argv), list(sys.path)
    stub = stub_module("experiments.sweeps.plan", METHODS=["dclm"])
    run_script(script, [str(out), "--flag"], env={"COST": "pipeline"}, stubs={"experiments.sweeps.plan": stub})
    assert json.loads(out.read_text()) == {"argv": [str(out), "--flag"], "cost": "pipeline", "methods": ["dclm"]}
    assert (sys.argv, sys.path) == (argv_before, path_before)
    assert "COST" not in os.environ
    assert not any(name.startswith("experiments") for name in sys.modules)
