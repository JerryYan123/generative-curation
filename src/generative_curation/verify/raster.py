# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Raster comparison: pixel identity of PNGs, and of PDF pages rasterized with poppler's ``pdftoppm``."""

import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

PDFTOPPM = "pdftoppm"
RASTER_DPI = 150


@dataclass(frozen=True)
class RasterDiff:
    size: tuple[int, int]
    reference_size: tuple[int, int]
    differing_pixels: int | None  # None when the sizes differ
    max_delta: int | None  # largest per-channel difference
    bbox: tuple[int, int, int, int] | None  # (left, top, right, bottom) around the differing pixels

    @property
    def identical(self) -> bool:
        return self.differing_pixels == 0

    def describe(self) -> str:
        if self.differing_pixels is None:
            return f"size {self.size} vs {self.reference_size}"
        if self.identical:
            return f"pixel-identical ({self.size[0]}x{self.size[1]})"
        return f"{self.differing_pixels} differing pixels, max channel delta {self.max_delta}, box {self.bbox}"


def compare_images(candidate: Path, reference: Path) -> RasterDiff:
    with Image.open(candidate) as a, Image.open(reference) as b:
        ours = np.asarray(a.convert("RGBA"), dtype=np.int16)
        theirs = np.asarray(b.convert("RGBA"), dtype=np.int16)
    size, reference_size = (ours.shape[1], ours.shape[0]), (theirs.shape[1], theirs.shape[0])
    if ours.shape != theirs.shape:
        return RasterDiff(size, reference_size, differing_pixels=None, max_delta=None, bbox=None)
    delta = np.abs(ours - theirs).max(axis=2)
    rows, cols = np.nonzero(delta)
    if rows.size == 0:
        return RasterDiff(size, reference_size, differing_pixels=0, max_delta=0, bbox=None)
    bbox = (int(cols.min()), int(rows.min()), int(cols.max()) + 1, int(rows.max()) + 1)
    return RasterDiff(size, reference_size, differing_pixels=int(rows.size), max_delta=int(delta.max()), bbox=bbox)


def same_image(candidate: Path, reference: Path) -> bool:
    """Same size, mode, pixels and text chunks: two encodings of one PNG."""
    with Image.open(candidate) as a, Image.open(reference) as b:
        if (a.size, a.mode, a.info) != (b.size, b.mode, b.info):
            return False
    return compare_images(candidate, reference).identical


def pdftoppm_available() -> bool:
    return shutil.which(PDFTOPPM) is not None


def rasterize_pdf(pdf: Path, png: Path, dpi: int = RASTER_DPI) -> Path:
    """Render the first page of ``pdf`` to ``png`` (needs poppler's pdftoppm on PATH)."""
    root = png.with_suffix("")
    subprocess.run(
        [PDFTOPPM, "-r", str(dpi), "-png", "-singlefile", "-f", "1", "-l", "1", str(pdf), str(root)],
        check=True,
        capture_output=True,
    )
    return root.with_suffix(".png")


def compare_pdf_pages(candidate: Path, reference: Path, work_dir: Path, dpi: int = RASTER_DPI) -> RasterDiff:
    """Pixel comparison of the first pages of two PDFs at ``dpi``."""
    ours = rasterize_pdf(candidate, work_dir / "candidate.png", dpi)
    theirs = rasterize_pdf(reference, work_dir / "reference.png", dpi)
    return compare_images(ours, theirs)
