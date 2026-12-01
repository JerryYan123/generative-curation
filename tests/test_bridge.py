# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The Tier 1/2 bridge: family configs, their coverage of the registry, and the printed Iris commands."""

import textwrap
from pathlib import Path

import pytest

from generative_curation.bridge.families import FamilyError, Runner, load_families, load_family, load_site
from generative_curation.bridge.jobs import describe, job_specs, render
from generative_curation.cli import main
from generative_curation.registry import load_registry

TPU_WORDS = ("TPU", "v4-8", "v6e")


@pytest.fixture(scope="module")
def families(request):
    return load_families(Path(request.config.rootpath))


@pytest.fixture(scope="module")
def registry(request):
    return load_registry(Path(request.config.rootpath) / "registry.yaml")


def test_every_family_names_registered_artifacts(families, registry):
    ids = {a.id for a in registry.artifacts}
    assert {(f.name, a) for f in families for a in f.artifacts if a not in ids} == set()


def test_every_tier2_and_tpu_tier1_recompute_has_a_family(families, registry):
    uncovered = []
    for artifact in registry.artifacts:
        for tier in (1, 2):
            plan = artifact.recompute(tier)
            if plan is None:
                continue
            text = f"{plan.what} {plan.compute or ''}"
            needed = (
                not plan.what.lower().startswith(("none", "nothing"))
                if tier == 2
                else any(w in text for w in TPU_WORDS)
            )
            if needed and not any(f.tier == tier and artifact.id in f.artifacts for f in families):
                uncovered.append((artifact.id, tier))
    assert uncovered == []


def test_unblocked_iris_families_write_only_under_the_output_root(families):
    """A family without a recorded blocker must route its outputs through {output}, never the paper's paths."""
    for family in families:
        if family.runner != Runner.IRIS or family.blocker:
            continue
        templates = " ".join(
            [*family.command, *family.env.values(), *(str(v) for c in family.cells for v in c.values())]
        )
        assert "{output}" in templates, family.name


def test_job_names_are_unique_and_prefixed(families):
    site = load_site()
    names = [s.name for f in families for s in job_specs(f, site)]
    assert len(names) == len(set(names))
    assert all(n.startswith("gencur-") and len(n) <= 200 for n in names)


def test_render_golden(tmp_path, repo_root):
    (tmp_path / "sections/sec5_pretraining/configs").mkdir(parents=True)
    path = tmp_path / "sections/sec5_pretraining/configs/demo.yaml"
    path.write_text(
        textwrap.dedent(
            """\
            family: demo
            tier: 1
            runner: iris
            artifacts: [fig:main-results]
            summary: a demo
            entry: experiments/demo.py
            compare: nothing
            marin: paper-asrun
            command: [python, -c, "@injob/olmix_resolve.py", "{output}/{run}.json", "*{args}"]
            resources: {cpu: 2, memory: 8GB, disk: 5GB, extras: [cpu], timeout: 60}
            env: {MARIN_REGION: "{region}"}
            secrets: [HF_TOKEN]
            cells:
              - {cell: "A 1e+17", region: us-east5, run: r1, args: "--k v --out {output}/x"}
            """
        )
    )
    family = load_family(path, "sec5_pretraining")
    (spec,) = job_specs(family, load_site())
    assert spec.name == "gencur-demo-a-1e-17"
    out = "gs://marin-us-east5/tmp/ttl=30d/gencur_repro/demo"
    assert spec.command == (
        "python",
        "-c",
        "@injob/olmix_resolve.py",
        f"{out}/r1.json",
        "--k",
        "v",
        "--out",
        f"{out}/x",
    )
    line = render(spec, load_site(), repo_root)
    assert line == (
        "(cd third_party/marin && iris --cluster=marin job run --no-wait --job-name gencur-demo-a-1e-17 "
        "--region us-east5 --cpu 2 --memory 8GB --disk 5GB --enable-extra-resources --extra cpu "
        '--priority interactive --max-retries 0 --timeout 60 -e HF_TOKEN "${HF_TOKEN}" -e MARIN_REGION us-east5 '
        + " ".join(f"--exclude '{e}'" for e in load_site().excludes)
        + ' -- python -c "$(cat ../../src/generative_curation/bridge/injob/olmix_resolve.py)" '
        f"{out}/r1.json --k v --out {out}/x)"
    )


def test_unknown_keys_and_missing_cell_fields_are_errors(tmp_path):
    path = tmp_path / "demo.yaml"
    head = "family: demo\ntier: 1\nrunner: iris\nartifacts: []\nsummary: s\nentry: e\ncompare: c\nmarin: paper-asrun\n"
    body = "command: [python, '{missing}']\nresources: {cpu: 1, memory: 1GB, disk: 1GB, timeout: 1}\n"
    path.write_text(head + body + "cells: [{cell: a, region: us-east5}]\nnotes: x\n")
    with pytest.raises(FamilyError, match="unknown"):
        load_family(path, "sec5_pretraining")
    path.write_text(head + body + "cells: [{cell: a, region: us-east5}]\n")
    with pytest.raises(FamilyError, match="missing"):
        job_specs(load_family(path, "sec5_pretraining"), load_site())


def test_dry_run_prints_the_spike_jobs(capsys):
    """The spike's checkpoint (the released DCLM-baseline arm) is a cell of the paper-pin olmo-bpb family."""
    assert main(["recompute", "fig:alt-baselines-olmix", "--tier", "1", "--dry-run", "--family", "olmo-bpb"]) == 0
    printed = capsys.readouterr().out
    assert "(cd third_party/marin && " in printed
    assert "--job-name gencur-olmo-bpb-dclm-1e17-d512-b8 --region us-central2 --tpu v5p-8,v4-8,v6e-4" in printed
    assert (
        "--hf-checkpoint gs://marin-us-central2/checkpoints/isoflop-curation/"
        "curation-dclm_10k_mix_olmixexact_lambda0p01-expFM_natural-1e+17-d512-L6-B8/hf/step-4378"
    ) in printed


def _pinned_family(tmp_path: Path, pin: str | None) -> Path:
    path = tmp_path / "demo.yaml"
    marin = f"marin: {pin}\n" if pin else ""
    path.write_text(
        "family: demo\ntier: 2\nrunner: iris\nartifacts: []\nsummary: s\nentry: e\ncompare: c\n"
        + marin
        + "command: [python, -c, '@injob/train_redirected.py', '{output}']\n"
        + "resources: {cpu: 1, memory: 1GB, disk: 1GB, timeout: 1}\n"
        + "cells: [{cell: a, region: us-central2}]\n"
    )
    return path


def test_a_family_is_submitted_from_its_marin_pin(tmp_path, repo_root):
    site = load_site()
    family = load_family(_pinned_family(tmp_path, "rerun-asrun-20261201"), "sec5_pretraining")
    (spec,) = job_specs(family, site)
    assert spec.marin == "rerun-asrun-20261201"
    line = render(spec, site, repo_root)
    assert line.startswith(
        "(cd third_party/marin-rerun && iris --cluster=marin job run --no-wait --job-name gencur-demo-a "
    )
    assert line.endswith(
        '-- python -c "$(cat ../../src/generative_curation/bridge/injob/train_redirected.py)" '
        "gs://marin-us-central2/tmp/ttl=30d/gencur_repro/demo)"
    )
    block = describe(family, (spec,), site, repo_root)
    assert (
        "  marin: rerun-asrun-20261201 (third_party/marin-rerun, refs/marin/heads/gencur/rerun-asrun-20261201)" in block
    )


def test_an_iris_family_must_name_a_known_pin(tmp_path):
    with pytest.raises(FamilyError, match=r"missing \['marin'\]"):
        load_family(_pinned_family(tmp_path, None), "sec5_pretraining")
    family = load_family(_pinned_family(tmp_path, "paper-asrun-v0"), "sec5_pretraining")
    with pytest.raises(FamilyError, match="not in the site file"):
        job_specs(family, load_site())


def test_every_iris_family_names_a_pin_of_the_default_site(families):
    site = load_site()
    assert {p.workdir for p in site.marin.values()} == {"third_party/marin", "third_party/marin-rerun"}
    pins = {f.name: f.marin for f in families if f.runner == Runner.IRIS}
    assert None not in pins.values()
    assert {pin for pin in pins.values() if pin not in site.marin} == set()


def test_dry_run_prints_the_rerun_jobs_from_the_rerun_pin(capsys):
    assert main(["recompute", "fig:main-results", "--tier", "2", "--dry-run", "--family", "train-grid-rerun"]) == 0
    printed = capsys.readouterr().out
    assert (
        "  marin: rerun-asrun-20261201 (third_party/marin-rerun, refs/marin/heads/gencur/rerun-asrun-20261201)"
        in printed
    )
    assert "(cd third_party/marin-rerun && " in printed
    assert (
        "--job-name gencur-train-grid-rerun-dclm-mix-1e17-d512-b8 --region us-central2 --tpu v4-8,v5p-8,v6e-4"
    ) in printed
    assert (
        "--method dclm_repro_10k_mix_olmixexact_lambda0p01 --experiment-tag expFM_natural --budget 1.000000e+17"
        in printed
    )


def test_every_registered_dec1_label_reaches_its_rerun_families(families):
    """The c075 corpora and reproduced baselines run from the rerun pin; no paper-pin cell is labelled with them."""
    rerun_only = {"fig:main-results", "fig:main-results-uncheatable", "fig:natural-mix", "fig:token-counts"}
    stale = {
        (f.name, c["cell"])
        for f in families
        if f.marin == "paper-asrun" and not f.name.startswith("seed-spotcheck")
        for c in f.cells
        if rerun_only & set(c.get("artifacts", ())) and "c075" not in str(c) and "repro" not in str(c)
    }
    allowed = {("corpus-baselines", "resiliparse"), ("corpus-dedup", "gc-llm"), ("corpus-gc-llm", "gc-llm-10k")}
    assert stale - allowed == set()
