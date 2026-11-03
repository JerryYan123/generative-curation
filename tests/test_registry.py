# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import textwrap
from pathlib import Path

import pytest

from generative_curation.registry import (
    Expect,
    Kind,
    RegistryError,
    find_registry,
    load_claims,
    load_registry,
)
from generative_curation.verify.values import Rounding

REGISTRY = """\
paper: {version: nov3, snapshot: "20261103T1247"}
artifacts:
  - id: fig:single_spec
    kind: figure
    title: A figure
    section: sec5_pretraining
    entry: sections/sec5_pretraining/figures.py:single_spec
    expect: byte
    render: {dpr: 2, creation_date: "D:20260926025954-07'00'", fonts: [DejaVu Sans]}
    outputs:
      - {file: single_spec.pdf, md5: "cc46e79f0123456789abcdef01234567", reference: references/img/single_spec.pdf}
"""

CLAIMS = """\
paper: {version: nov3, snapshot: "20261103T1247"}
claims:
  - id: C12
    text: up to 12x
    section: sec5_pretraining
    kind: EX
    expect: values
    entry: sections/sec5_pretraining/claims.py:c12
    printed:
      - {key: ratio, text: "12", rule: trunc}
    evidence: 91.65 / 7.33
"""

SECTION_PART = """\
artifacts:
  - id: fig:cascade
    kind: figure
    title: Another figure
    section: sec4_gc_cascade
    entry: sections/sec4_gc_cascade/figures.py:cascade
    expect: byte
    render: {dpr: 1, creation_date: "D:20260925000321-07'00'", fonts: [DejaVu Sans]}
    outputs:
      - {file: cascade.pdf, md5: "3711db7f2f2f6fba5eb80b8b83a12a9b", reference: references/img/cascade.pdf}
"""


def _write(directory: Path, text: str, name: str) -> Path:
    path = directory / name
    path.write_text(textwrap.dedent(text))
    return path


def test_loads_an_artifact_keyed_by_its_label(tmp_path):
    registry = load_registry(_write(tmp_path, REGISTRY, "registry.yaml"))
    artifact = registry.get("fig:single_spec")
    assert (registry.root, artifact.slug) == (tmp_path, "fig-single_spec")
    assert (registry.paper.version, registry.paper.snapshot) == ("nov3", "20261103T1247")
    assert (artifact.kind, artifact.expect, str(artifact.entry)) == (
        Kind.FIGURE,
        Expect.BYTE,
        "sections/sec5_pretraining/figures.py:single_spec",
    )
    assert (artifact.render.dpr, artifact.render.creation_date) == (2, "D:20260926025954-07'00'")
    assert artifact.outputs[0].reference == "references/img/single_spec.pdf"


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("    expect: byte\n", "    expect: byte\n    notes_extra: x\n", "unknown keys"),
        ("expect: byte", "expect: exact", "not one of"),
        ('md5: "cc46e79f0123456789abcdef01234567"', 'md5: "cc46e79f"', "hex digest"),
        ("dpr: 2", "dpr: 3", "dpr"),
        ("\"D:20260926025954-07'00'\"", '"2026-09-26 02:59:54"', "PDF date"),
        ("fonts: [DejaVu Sans]", "fonts: [Helvetica]", "fonts"),
        ("figures.py:single_spec", "figures.py", "module.py:function"),
        ("id: fig:single_spec", "id: Fig 10", "not a label"),
        ("section: sec5_pretraining", "section: sec5", "not one of"),
    ],
)
def test_rejects_entries_outside_the_schema(tmp_path, old, new, message):
    with pytest.raises(RegistryError, match=message):
        load_registry(_write(tmp_path, REGISTRY.replace(old, new), "registry.yaml"))


def test_stream_level_needs_a_reference_file(tmp_path):
    stream = REGISTRY.replace("expect: byte", "expect: stream")
    assert load_registry(_write(tmp_path, stream, "registry.yaml")).get("fig:single_spec").expect == Expect.STREAM
    without_reference = stream.replace(", reference: references/img/single_spec.pdf", "")
    with pytest.raises(RegistryError, match="reference"):
        load_registry(_write(tmp_path, without_reference, "registry.yaml"))


def test_rejects_duplicate_ids(tmp_path):
    entry = REGISTRY.split("artifacts:\n")[1]
    with pytest.raises(RegistryError, match="duplicate 'fig:single_spec'"):
        load_registry(_write(tmp_path, REGISTRY + entry, "registry.yaml"))


def test_loads_a_claim_with_its_rounding_rule(tmp_path):
    claims = load_claims(_write(tmp_path, CLAIMS, "claims.yaml"))
    printed = claims.get("C12").printed[0]
    assert (printed.key, printed.text, printed.rule, printed.recorded) == ("ratio", "12", Rounding.TRUNC, None)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("    entry: sections/sec5_pretraining/claims.py:c12\n", "", "needs an entry"),
        ("expect: values", "expect: recorded", "expect recorded"),
        ("rule: trunc", "rule: double", "via"),
        ("rule: trunc", "rule: trunc, recorded: lost", "exactly one"),
        ("expect: values", "expect: byte", "values or recorded"),
    ],
)
def test_rejects_claims_outside_the_schema(tmp_path, old, new, message):
    with pytest.raises(RegistryError, match=message):
        load_claims(_write(tmp_path, CLAIMS.replace(old, new), "claims.yaml"))


def test_double_rounding_carries_its_intermediate_precision(tmp_path):
    claims = load_claims(_write(tmp_path, CLAIMS.replace("rule: trunc", "rule: double, via: 1"), "claims.yaml"))
    assert claims.get("C12").printed[0].via == 1


def test_finds_the_nearest_registry_above_a_directory(tmp_path):
    _write(tmp_path, REGISTRY, "registry.yaml")
    nested = tmp_path / "sections" / "sec5_pretraining"
    nested.mkdir(parents=True)
    assert find_registry(nested) == tmp_path / "registry.yaml"


def test_repository_registry_and_claims_agree_on_the_paper(repo_root):
    registry = load_registry(repo_root / "registry.yaml")
    claims = load_claims(repo_root / "claims.yaml")
    assert claims.paper == registry.paper


def _write_section_part(root: Path, section: str) -> None:
    directory = root / "sections" / section
    directory.mkdir(parents=True)
    _write(directory, SECTION_PART, "registry.yaml")


def test_merges_section_files_after_the_root_entries(tmp_path):
    root = _write(tmp_path, REGISTRY, "registry.yaml")
    _write_section_part(tmp_path, "sec4_gc_cascade")
    registry = load_registry(root)
    assert [a.id for a in registry.artifacts] == ["fig:single_spec", "fig:cascade"]
    assert registry.select(section="sec4_gc_cascade") == (registry.get("fig:cascade"),)


def test_rejects_an_entry_filed_under_another_section(tmp_path):
    root = _write(tmp_path, REGISTRY, "registry.yaml")
    _write_section_part(tmp_path, "sec6_analyses")
    with pytest.raises(RegistryError, match="filed under sections/sec6_analyses/"):
        load_registry(root)
