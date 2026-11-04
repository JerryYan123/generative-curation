# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""End to end: three paper figures re-render byte for byte from small fixtures, through the CLI."""

import json
import shutil
import socket

import pytest
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from generative_curation import harness
from generative_curation.cli import main
from generative_curation.registry import Expect, Status, load_registry
from generative_curation.render.env import Compression

PAPER_MACHINE = harness.Host(missing_fonts=frozenset(), compression=Compression(pdf=True, png=True))


def test_three_paper_figures_reproduce_byte_for_byte(fixtures, tmp_path):
    report = tmp_path / "report.json"
    argv = ["--registry", str(fixtures / "registry.yaml"), "verify", "--offline", "--out", str(tmp_path)]
    assert main([*argv, "--report", str(report)]) == 0
    results = json.loads(report.read_text())
    assert [(r["id"], r["status"]) for r in results] == [
        ("fig:cascade", "PASS"),
        ("fig:main-results", "PASS"),
        ("fig:scaling_pool_results", "PASS"),
    ]
    assert sum(len(r["checks"]) for r in results) == 4  # three paper PDFs and one as-paper PNG twin


def test_fixture_inputs_code_and_references_match_their_pins(fixtures):
    registry = load_registry(fixtures / "registry.yaml")
    assert {a.id: harness.problems(registry, a) for a in registry.artifacts} == {
        "fig:cascade": [],
        "fig:main-results": [],
        "fig:scaling_pool_results": [],
    }


def test_a_pinned_date_must_be_the_one_the_paper_file_prints(fixtures_copy):
    registry_file = fixtures_copy / "registry.yaml"
    # The file was drawn under PST, but matplotlib wrote time.altzone's offset; a derived -08'00' is wrong.
    registry_file.write_text(registry_file.read_text().replace("D:20261101234215-07'00'", "D:20261101234215-08'00'"))
    registry = load_registry(registry_file)
    [issue] = harness.problems(registry, registry.get("fig:main-results"))
    assert "is not among the CreationDate strings" in issue and "D:20261101234215-07'00'" in issue


def test_a_changed_input_is_a_diff_before_anything_renders(fixtures_copy, tmp_path):
    series = fixtures_copy / "cascade" / "planner_series.json"
    series.write_text(series.read_text() + " ")
    out = tmp_path / "o"
    argv = ["--registry", str(fixtures_copy / "registry.yaml"), "verify", "--id", "fig:cascade", "--out", str(out)]
    assert main(argv) == 1
    assert not (out / "fig-cascade").exists()


def test_the_retina_ratio_is_load_bearing(fixtures_copy, tmp_path, capsys):
    registry = fixtures_copy / "registry.yaml"
    registry.write_text(registry.read_text().replace("dpr: 2", "dpr: 1"))
    argv = ["--registry", str(registry), "verify", "--id", "fig:scaling_pool_results", "--out", str(tmp_path / "o")]
    assert main(argv) == 1
    out = capsys.readouterr().out
    assert "fig:scaling_pool_results  DIFF" in out
    assert "decoded streams occur in the reference" in out  # the drawing itself moved, not just metadata


def test_png_bytes_from_another_zlib_build_pass_on_equal_pixels(fixtures, tmp_path):
    registry = load_registry(fixtures / "registry.yaml")
    artifact = registry.get("fig:scaling_pool_results")
    pdf, png = artifact.outputs
    shutil.copyfile(fixtures / pdf.reference, tmp_path / pdf.file)
    with Image.open(fixtures / png.reference) as image:
        text = PngInfo()
        text.add_text("Software", image.info["Software"])
        image.save(tmp_path / png.file, compress_level=1, pnginfo=text, dpi=image.info["dpi"])
    other_zlib = harness.Host(missing_fonts=frozenset(), compression=Compression(pdf=True, png=False))
    checks = harness.check(registry, artifact, tmp_path, None, Expect.BYTE, other_zlib)
    assert [c.status for c in checks] == [Status.PASS, Status.PASS]
    assert "decoded content equals the reference" in checks[1].detail
    # On the paper's own zlib build the bytes themselves must match.
    on_paper_machine = harness.check(registry, artifact, tmp_path, None, Expect.BYTE, PAPER_MACHINE)
    assert [c.status for c in on_paper_machine] == [Status.PASS, Status.DIFF]


def test_claims_compute_or_record_their_printed_values(fixtures, capsys):
    assert main(["--registry", str(fixtures / "registry.yaml"), "claims"]) == 0
    out = capsys.readouterr().out
    assert "C25  PASS" in out
    assert "C06  RECORDED" in out


def test_a_claim_printed_differently_is_a_diff(fixtures_copy, capsys):
    claims = fixtures_copy / "claims.yaml"
    claims.write_text(claims.read_text().replace('text: "0.871"', 'text: "0.872"'))
    assert main(["--registry", str(fixtures_copy / "registry.yaml"), "claims", "C25"]) == 1
    assert "prints 0.871 (half_even; paper 0.872" in capsys.readouterr().out


def test_a_missing_pinned_font_lowers_the_level_to_values(fixtures):
    cascade = load_registry(fixtures / "registry.yaml").get("fig:cascade")
    assert harness.effective_expect(cascade, frozenset()) == (Expect.BYTE, "")
    expect, note = harness.effective_expect(cascade, frozenset({"DejaVu Sans"}))
    assert expect == Expect.VALUES
    assert "DejaVu Sans" in note


def test_offline_refuses_network_connections():
    with harness.offline():
        with pytest.raises(harness.NetworkDisabled):
            socket.create_connection(("192.0.2.1", 80), timeout=1)
        with pytest.raises(harness.NetworkDisabled):
            socket.getaddrinfo("example.com", 443)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock, pytest.raises(harness.NetworkDisabled):
            sock.connect(("192.0.2.1", 80))
    assert socket.getaddrinfo("localhost", 80)


def test_a_command_for_another_kind_is_refused(fixtures):
    with pytest.raises(SystemExit, match="fig:cascade is a figure"):
        main(["--registry", str(fixtures / "registry.yaml"), "table", "fig:cascade"])


def test_recompute_dry_run_prints_the_registered_plan(repo_root, capsys):
    argv = ["--registry", str(repo_root / "registry.yaml"), "recompute", "fig:scaling_pool_results", "--tier", "2"]
    assert main([*argv, "--dry-run"]) == 0
    assert "fig:scaling_pool_results tier 2: retrain the 38 157M runs" in capsys.readouterr().out
    assert main(argv) == 2
