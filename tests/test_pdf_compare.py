# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from generative_curation.registry import RenderSpec
from generative_curation.render.crop import pdfcrop
from generative_curation.render.env import paper_render
from generative_curation.verify.byte import byte_diff
from generative_curation.verify.stream import (
    compare_streams,
    describe_difference,
    equal_except_compression,
    info_values,
)

DATE = "D:20260925000321-07'00'"


def _draw(path: Path, *, y=(0.0, 1.0), date=DATE, compression: int = 6) -> bytes:
    spec = RenderSpec(dpr=1, creation_date=date, mod_date=None, crop=False, fonts=("DejaVu Sans",))
    with paper_render(spec):
        plt.rcParams["pdf.compression"] = compression
        fig, ax = plt.subplots(figsize=(2.5, 2))
        ax.plot([0.0, 1.0], y, "o-")
        ax.set_title("agreement")
        fig.savefig(path)
    return path.read_bytes()


def test_identical_drawings_are_identical_files(tmp_path):
    first, second = _draw(tmp_path / "a.pdf"), _draw(tmp_path / "b.pdf")
    assert byte_diff(first, second).first_offset is None


def test_a_different_date_changes_bytes_but_no_stream(tmp_path):
    ours = _draw(tmp_path / "a.pdf")
    theirs = _draw(tmp_path / "b.pdf", date="D:20261101234215-07'00'")
    assert byte_diff(ours, theirs).first_offset is not None
    assert compare_streams(ours, theirs).contained
    notes = describe_difference(ours, theirs)
    assert notes[1:] == [f"/CreationDate {[DATE]} vs {["D:20261101234215-07'00'"]}"]


def test_another_compression_of_the_same_file_is_equal_except_compression(tmp_path):
    ours, theirs = _draw(tmp_path / "a.pdf"), _draw(tmp_path / "b.pdf", compression=9)
    assert byte_diff(ours, theirs).first_offset is not None
    assert equal_except_compression(ours, theirs)
    assert not equal_except_compression(ours, _draw(tmp_path / "c.pdf", date="D:20261101234215-07'00'"))


def test_a_different_drawing_is_missing_streams(tmp_path):
    ours = _draw(tmp_path / "a.pdf")
    theirs = _draw(tmp_path / "b.pdf", y=(0.0, 0.9))
    assert not compare_streams(ours, theirs).contained


@pytest.mark.skipif(shutil.which("pdfcrop") is None, reason="needs TeX Live pdfcrop")
def test_a_crop_wrapper_contains_every_stream_of_its_figure(tmp_path):
    figure = _draw(tmp_path / "figure.pdf")
    pdfcrop(tmp_path / "figure.pdf", tmp_path / "wrapped.pdf", source_date_epoch=1_758_783_801)
    wrapper = (tmp_path / "wrapped.pdf").read_bytes()
    assert byte_diff(figure, wrapper).first_offset is not None
    assert compare_streams(figure, wrapper).contained
    assert DATE in info_values(wrapper)["CreationDate"]  # the wrapped figure's own Info travels with it
