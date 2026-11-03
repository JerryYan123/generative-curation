# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

from pathlib import Path

import matplotlib.pyplot as plt
import pytest

from generative_curation.registry import RenderSpec
from generative_curation.render.env import paper_render
from generative_curation.verify.raster import compare_images, compare_pdf_pages, pdftoppm_available

SPEC = RenderSpec(dpr=1, creation_date="D:20260925000321-07'00'", mod_date=None, crop=False, fonts=("DejaVu Sans",))


def _draw(path: Path, *, extra_point: bool = False, size=(2.0, 2.0), date: str | None = None) -> Path:
    spec = SPEC if date is None else RenderSpec(1, date, None, False, ("DejaVu Sans",))
    with paper_render(spec):
        fig, ax = plt.subplots(figsize=size)
        ax.plot([0, 1], [0, 1])
        if extra_point:
            ax.plot([0.8], [0.2], "s", color="red")
        fig.savefig(path, dpi=100)
    return path


def test_identical_renders_are_pixel_identical(tmp_path):
    diff = compare_images(_draw(tmp_path / "a.png"), _draw(tmp_path / "b.png"))
    assert diff.identical
    assert diff.describe() == "pixel-identical (200x200)"


def test_locates_the_pixels_that_differ(tmp_path):
    diff = compare_images(_draw(tmp_path / "a.png"), _draw(tmp_path / "b.png", extra_point=True))
    assert diff.differing_pixels > 0
    left, top, right, bottom = diff.bbox
    assert 0 <= left < right <= 200 and 0 <= top < bottom <= 200


def test_images_of_different_sizes_are_not_compared_pixelwise(tmp_path):
    diff = compare_images(_draw(tmp_path / "a.png"), _draw(tmp_path / "b.png", size=(3.0, 2.0)))
    assert not diff.identical
    assert diff.describe() == "size (200, 200) vs (300, 200)"


@pytest.mark.skipif(not pdftoppm_available(), reason="needs poppler's pdftoppm")
def test_pdfs_differing_only_in_metadata_rasterize_identically(tmp_path):
    ours = _draw(tmp_path / "a.pdf")
    theirs = _draw(tmp_path / "b.pdf", date="D:20261101234215-07'00'")
    assert compare_pdf_pages(ours, theirs, tmp_path).identical
