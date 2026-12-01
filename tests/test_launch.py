# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from generative_curation.bridge.families import FamilyError, load_families, load_site
from generative_curation.launch import local

ROOT = Path(__file__).resolve().parents[1]
FAMILY, CELL = "seed-spotcheck", "dclm-1e17-d512-b8-s1"

# Minimal stand-ins for the three as-run modules the shim patches, with the attributes it touches.
FAKES = {
    "experiments/__init__.py": "",
    "experiments/scaling_law_sweeps/__init__.py": "",
    "experiments/scaling_law_sweeps/region_tracker.py": 'REGION_TO_BUCKET = {"us-central2": "gs://marin-us-central2"}\n',
    "experiments/scaling_law_sweeps/run_curation_train_standalone.py": (
        "class ResourceConfig:\n"
        "    @staticmethod\n"
        "    def with_tpu(t, **kw): return ('tpu', t)\n"
        "    @staticmethod\n"
        "    def with_gpu(t, count=1, **kw): return ('gpu', t, count)\n"
        "    @staticmethod\n"
        "    def with_cpu(**kw): return ('cpu',)\n"
    ),
    "experiments/scaling_law_sweeps/data_curation_math.py": (
        "import dataclasses\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class Component:\n"
        "    source: dict\n"
        "    cache_dir: str\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class Mixture:\n"
        "    tokenizer: str\n"
        "    components: dict\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class Source:\n"
        "    cache_dir: str\n"
        "@dataclasses.dataclass(frozen=True)\n"
        "class CurationMethod:\n"
        "    name: str\n"
        "    def as_lm_mixture_config(self, region, with_uncheatable_eval=True, with_paloma=True, with_lima=True,\n"
        "                             batch_size=None):\n"
        "        comps = {self.name: Component(Source('gs://b/tokenized/x'), 'gs://b/tokenized/x')}\n"
        "        if with_paloma: comps['paloma/c4_en'] = Component(Source('gs://b/p'), 'gs://b/p')\n"
        "        return Mixture('meta-llama/Meta-Llama-3.1-8B', comps)\n"
    ),
    "marin/__init__.py": "",
    "marin/training/__init__.py": "",
    "marin/training/training.py": (
        "def doublecheck_paths(config): raise RuntimeError('region guard ran')\n"
        "def resolve_training_env(base_env, resources): return dict(base_env)\n"
    ),
}
PROBE = """
import json
from experiments.scaling_law_sweeps import region_tracker, run_curation_train_standalone as child
from marin.training import training
try:
    training.doublecheck_paths("cfg")
    guard = "skipped"
except RuntimeError:
    guard = "ran"
print(json.dumps({
    "bucket": region_tracker.REGION_TO_BUCKET["us-central2"],
    "guard": guard,
    "resources": list(child.ResourceConfig.with_tpu("v4-8")),
    "env": training.resolve_training_env({}, None),
}))
"""


def _probe(tmp_path: Path, run: local.LocalRun) -> dict:
    for rel, text in FAKES.items():
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    env = {**os.environ, **run.env, "PYTHONPATH": os.pathsep.join([str(local.SHIM_DIR), str(tmp_path)])}
    out = subprocess.run([sys.executable, "-c", PROBE], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def _run(accelerator: local.Accelerator, **kwargs) -> local.LocalRun:
    families = {f.name: f for f in load_families(ROOT)}
    return local.local_run(
        families[FAMILY], load_site(), ROOT, CELL, accelerator=accelerator, output_root="/out", environ={}, **kwargs
    )


def test_gpu_run_remaps_data_skips_guards_and_requests_gpus(tmp_path):
    run = _run(local.Accelerator.GPU, data_root="/data/marin/", wandb_mode="offline_no_sync", gpu_count=2)
    probe = _probe(tmp_path, run)
    assert probe == {
        "bucket": "/data/marin",
        "guard": "skipped",
        "resources": ["gpu", "auto", 2],
        "env": {"JAX_COMPILATION_CACHE_DIR": f"/out/{FAMILY}/jax_cache"},
    }


def test_tpu_run_in_region_keeps_the_as_run_behaviour(tmp_path):
    probe = _probe(tmp_path, _run(local.Accelerator.TPU))
    assert (probe["bucket"], probe["guard"], probe["resources"]) == ("gs://marin-us-central2", "ran", ["tpu", "v4-8"])


def test_cpu_run_requests_a_cpu(tmp_path):
    assert _probe(tmp_path, _run(local.Accelerator.CPU))["resources"] == ["cpu"]


def test_command_writes_under_the_output_root_with_the_chosen_wandb_mode():
    run = _run(local.Accelerator.GPU, wandb_mode="offline_no_sync")
    words = list(run.command)
    assert words[0].endswith("third_party/marin/.venv/bin/python")
    assert words[words.index("--wandb-mode") + 1] == "offline_no_sync"
    assert words[3] == f"/out/{FAMILY}"  # the in-job helper's ROOT argument
    assert run.setup == ("uv", "sync", "--frozen", "--all-packages", "--no-dev", "--extra", "gpu")
    assert run.missing_secrets == ("HF_TOKEN",)


DATA_PROBE = """
import json
from experiments.scaling_law_sweeps.data_curation_math import CurationMethod
m = CurationMethod("gc").as_lm_mixture_config("us-central2")
comps = {k: [c.cache_dir, c.source.cache_dir] for k, c in m.components.items()}
print(json.dumps({"tokenizer": m.tokenizer, "components": comps}))
"""


def test_data_options_replace_the_training_cache_validation_and_tokenizer(tmp_path):
    run = _run(
        local.Accelerator.GPU,
        data_root="/data",
        train_cache="/data/tokenized/sample/",
        validation=False,
        tokenizer="marin-community/marin-tokenizer",
    )
    _probe(tmp_path, run)  # writes the fake modules
    env = {**os.environ, **run.env, "PYTHONPATH": os.pathsep.join([str(local.SHIM_DIR), str(tmp_path)])}
    out = subprocess.run([sys.executable, "-c", DATA_PROBE], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == {
        "tokenizer": "marin-community/marin-tokenizer",
        "components": {"gc": ["/data/tokenized/sample", "/data/tokenized/sample"]},
    }


def test_without_data_options_the_mixture_is_untouched(tmp_path):
    run = _run(local.Accelerator.GPU, data_root="/data")
    _probe(tmp_path, run)
    env = {**os.environ, **run.env, "PYTHONPATH": os.pathsep.join([str(local.SHIM_DIR), str(tmp_path)])}
    out = subprocess.run([sys.executable, "-c", DATA_PROBE], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert json.loads(out.stdout)["components"] == {
        "gc": ["gs://b/tokenized/x", "gs://b/tokenized/x"],
        "paloma/c4_en": ["gs://b/p", "gs://b/p"],
    }


def test_unknown_cell_is_an_error():
    families = {f.name: f for f in load_families(ROOT)}
    with pytest.raises(FamilyError, match="has no cell"):
        local.local_run(
            families[FAMILY], load_site(), ROOT, "nope", accelerator=local.Accelerator.CPU, output_root="/out"
        )
