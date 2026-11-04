# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
import yaml

from generative_curation.curator import asrun

REPO_ROOT = Path(__file__).parent.parent
HEAVY_STACKS = ("resiliparse", "transformers", "vllm", "torch", "jax", "dspy")
# Every vendored tree this repo's GC-LLM and domain-specific sections ship, and the registries that pin them.
VENDORED_TREES = (
    "src/generative_curation/curator/vendored",
    "src/generative_curation/judges/vendored",
    "src/generative_curation/benchmarks/vendored",
    "sections/sec3_gc_llm/vendored",
    "sections/app_domain_cpt/vendored",
)
REGISTRIES = ("sections/sec3_gc_llm/registry.yaml", "sections/app_domain_cpt/registry.yaml")


def _pins() -> dict[str, str]:
    pins = {}
    for registry in REGISTRIES:
        for artifact in yaml.safe_load((REPO_ROOT / registry).read_text())["artifacts"]:
            pins |= {item["path"]: item["sha256"] for item in artifact.get("vendored", [])}
    return pins


def test_every_vendored_file_is_pinned_by_sha256_in_a_registry():
    pins = _pins()
    shipped = {
        path.relative_to(REPO_ROOT).as_posix()
        for tree in VENDORED_TREES
        for path in (REPO_ROOT / tree).rglob("*")
        if path.is_file() and "__pycache__" not in path.parts
    }
    assert shipped - pins.keys() == set()
    for path in shipped:
        assert hashlib.sha256((REPO_ROOT / path).read_bytes()).hexdigest() == pins[path], path


def test_vendored_prompts_match_the_as_run_manifest():
    listed = {}
    for line in asrun.PROMPT_MANIFEST.read_text().splitlines():
        digest, name = line.split(None, 1)
        listed[name] = digest
    shipped = {
        p.relative_to(asrun.PROMPTS_DIR).as_posix()
        for p in asrun.PROMPTS_DIR.rglob("*.txt")
        if p.name != "SHA256SUMS.txt"
    }
    assert set(listed) == shipped
    for name, digest in listed.items():
        assert hashlib.sha256((asrun.PROMPTS_DIR / name).read_bytes()).hexdigest() == digest


def test_drifted_prompt_fails_the_as_run_import_check(tmp_path):
    copy = tmp_path / "pipelines"
    shutil.copytree(asrun.PIPELINES_DIR, copy, ignore=shutil.ignore_patterns("__pycache__"))
    (copy / "prompts" / "two_stage" / "filter.txt").write_text("a different filter\n")
    spec = importlib.util.spec_from_file_location("drifted_pipeline_specs", copy / "pipeline_specs.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        with asrun.as_run_names(), pytest.raises(ValueError, match="two_stage/filter.txt"):
            spec.loader.exec_module(module)  # its own imports resolve to the vendored package
    finally:
        del sys.modules[spec.name]


def test_curator_imports_under_its_as_run_names_without_heavy_stacks():
    before = {name for name in HEAVY_STACKS if name in sys.modules}
    two_stage = asrun.module("two_stage")
    specs = asrun.module("pipeline_specs")
    assert Path(two_stage.__file__).parent == asrun.PIPELINES_DIR
    assert specs.get_pipeline("llm_pipeline_v1_1").guards == specs.GUARDS_V1_1
    assert asrun.extraction_specs().SPECS["high_quality"] is not None
    assert {name for name in HEAVY_STACKS if name in sys.modules} == before
    assert not [name for name in sys.modules if name.startswith("experiments.baseline_collection")]  # names released


def test_a_foreign_pipelines_package_is_refused(monkeypatch):
    foreign = type(sys)("foreign")
    foreign.__path__ = ["/elsewhere/pipelines"]
    monkeypatch.setitem(sys.modules, asrun.PACKAGE, foreign)
    with pytest.raises(ImportError, match="already imported"), asrun.as_run_names():
        pass
