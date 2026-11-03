# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The paper machine's drawing environment, reproduced headlessly, and the version pins it depends on.

The paper's figures were drawn with matplotlib 3.10.8 on macOS. Two properties of that machine change a
figure's bytes, and both are emulated here:

* The macOS backend on a Retina display gives every pyplot canvas a device-pixel ratio of 2. The figure dpi
  doubles while ``tight_layout`` measures text, but ``_original_dpi`` (used for PDFs and ``dpi="figure"``
  images) does not. Agg with the same ratio reproduces this exactly.
* matplotlib stamps PDFs with a naive local CreationDate and the zone offset of ``time.altzone``, so even
  files drawn under PST say -07'00'. The registry pins each date string exactly as the paper's file prints
  it, which also makes renders independent of the local time zone.

Every render starts from matplotlib's built-in rcParams on Agg and closes its figures afterwards, so
artifacts cannot leak style into one another.

Compression is a property of the platform's builds, not of the drawing: CPython's zlib writes PDF streams
and Pillow's zlib writes PNGs. zlib 1.2.12 (macOS) and 1.3.1 (Linux) deflate identically, but the macOS
Pillow wheel bundles zlib-ng and the manylinux one plain zlib, so PNG bytes differ while pixels do not.
"""

import functools
import os
import platform
import re
import subprocess
import warnings
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib import metadata

import matplotlib
import matplotlib.pyplot as plt
from matplotlib import ft2font
from matplotlib.figure import Figure
from PIL import features

from generative_curation.registry import RenderSpec
from generative_curation.render.fonts import FONT_PINS, font_status

ANY_VERSION = "*"
_TOOL_TIMEOUT = 30
PDF_ZLIB = "1.2.12"  # CPython's zlib on the paper machine
PNG_ZLIB = "1.3.1.zlib-ng"  # Pillow's zlib on the paper machine

# Distribution -> (paper version, what a different version can change).
_PACKAGES = {
    "matplotlib": ("3.10.8", "all drawing"),
    "numpy": ("2.3.5", "plotted values"),
    "scipy": ("1.17.0", "smoothing and fits"),
    "pandas": ("2.2.2", "cache loading"),
    "seaborn": ("0.13.2", "seaborn styling"),
    "fonttools": ("4.61.1", "PDF font subsets"),
    "pillow": ("13.0.0", "PNG encoding"),
    "contourpy": ("1.3.3", "contours"),
    "kiwisolver": ("1.4.9", "constrained layout"),
    "pyparsing": ("3.3.1", "mathtext"),
    "cycler": ("0.12.1", "style cycles"),
}


@contextmanager
def paper_render(spec: RenderSpec) -> Iterator[None]:
    """Draw as the paper's machine did: Agg, its device-pixel ratio, pinned PDF dates, default rcParams."""
    plt.switch_backend("agg")
    plt.close("all")
    make_figure, savefig = plt.figure, Figure.savefig
    with matplotlib.rc_context(), warnings.catch_warnings():
        matplotlib.rcdefaults()
        # matplotlib accepts a verbatim date string but warns that it is not a datetime.
        warnings.filterwarnings("ignore", message="Bad value for infodict keyword (CreationDate|ModDate)")
        plt.figure = _with_device_pixel_ratio(make_figure, spec.dpr)
        Figure.savefig = _with_pdf_dates(savefig, spec)
        try:
            yield
        finally:
            plt.figure, Figure.savefig = make_figure, savefig
            plt.close("all")


def _with_device_pixel_ratio(make_figure: Callable[..., Figure], ratio: int) -> Callable[..., Figure]:
    # pyplot.subplots and friends look `figure` up in pyplot's namespace, so this covers them too.
    if ratio == 1:
        return make_figure

    @functools.wraps(make_figure)
    def figure(*args, **kwargs):
        fig = make_figure(*args, **kwargs)
        fig.canvas._set_device_pixel_ratio(ratio)
        return fig

    return figure


def _with_pdf_dates(savefig: Callable[..., None], spec: RenderSpec) -> Callable[..., None]:
    pinned = {key: value for key, value in (("CreationDate", spec.creation_date), ("ModDate", spec.mod_date)) if value}

    @functools.wraps(savefig)
    def patched(self, fname, *args, **kwargs):
        if pinned and _saves_pdf(fname, kwargs):
            kwargs["metadata"] = {**(kwargs.get("metadata") or {}), **pinned}
        return savefig(self, fname, *args, **kwargs)

    return patched


def _saves_pdf(fname: object, kwargs: dict) -> bool:
    if kwargs.get("format"):
        return str(kwargs["format"]).lower() == "pdf"
    if isinstance(fname, str | os.PathLike):
        return os.fspath(fname).lower().endswith(".pdf")
    return matplotlib.rcParams["savefig.format"] == "pdf"


@dataclass(frozen=True)
class Compression:
    """Whether this machine compresses PDF streams and PNG data with the paper machine's libraries."""

    pdf: bool
    png: bool


def compression() -> Compression:
    return Compression(pdf=zlib.ZLIB_RUNTIME_VERSION == PDF_ZLIB, png=features.version("zlib") == PNG_ZLIB)


@dataclass(frozen=True)
class Pin:
    name: str
    pinned: str  # ANY_VERSION accepts any installed version
    found: str | None  # None when not installed
    required: bool  # a mismatch can change the bytes or streams of Tier 0 output
    effect: str

    @property
    def ok(self) -> bool:
        return self.found is not None and self.pinned in (ANY_VERSION, self.found)


def environment_pins() -> list[Pin]:
    """Every pin of the paper's render environment, with what this machine has."""
    pins = [
        Pin("python", "3.12.11", platform.python_version(), required=False, effect="none known"),
        Pin("zlib (python)", PDF_ZLIB, zlib.ZLIB_RUNTIME_VERSION, required=False, effect="PDF bytes; streams checked"),
        Pin("FreeType (matplotlib)", "2.6.1", ft2font.__freetype_version__, required=True, effect="glyph shapes"),
        Pin("zlib (pillow)", PNG_ZLIB, features.version("zlib"), required=False, effect="PNG bytes; pixels checked"),
    ]
    pins += [
        Pin(name, version, _installed(name), required=True, effect=effect)
        for name, (version, effect) in _PACKAGES.items()
    ]
    for pin in FONT_PINS:
        status = font_status(pin)
        found = None if status.path is None else ("pinned file" if status.ok else status.detail)
        pins.append(
            Pin(
                f"font {pin.family} ({pin.weight})",
                "pinned file",
                found,
                required=pin.required,
                effect="text layout; artifacts drawn with it drop to values",
            )
        )
    pins += [
        Pin("pdfcrop", "1.40", _tool_version(["pdfcrop", "--version"], r"v(\d+\.\d+)"), False, "crop wrappers"),
        Pin("ghostscript", "9.55.0", _tool_version(["gs", "--version"], r"(\S+)"), False, "crop bounding boxes"),
        Pin(
            "pdfTeX",
            "1.40.24 (TeX Live 2022)",
            _tool_version(["pdftex", "--version"], r"-(\d+\.\d+\.\d+ \(TeX Live \d+\))"),
            False,
            "crop wrappers",
        ),
        Pin("pdftoppm", ANY_VERSION, _tool_version(["pdftoppm", "-v"], r"version (\S+)"), False, "raster checks"),
        Pin("node", "v23.11.0", _tool_version(["node", "--version"], r"(v\S+)"), False, "Tier 1 planner series"),
    ]
    return pins


def _installed(distribution: str) -> str | None:
    try:
        return metadata.version(distribution)
    except metadata.PackageNotFoundError:
        return None


def _tool_version(command: list[str], pattern: str) -> str | None:
    """The version a tool reports, or None when it is not on PATH."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=_TOOL_TIMEOUT, check=False)
    except FileNotFoundError:
        return None
    match = re.search(pattern, done.stdout + done.stderr)
    return None if match is None else match.group(1)
