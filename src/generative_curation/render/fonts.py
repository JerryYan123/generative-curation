# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Font checks: matplotlib's bundled DejaVu Sans for most figures, the macOS system Arial for one.

Byte and stream identity need the exact font files, so each pin is the sha256 of the file the paper's
machine used. A DejaVu Sans of another version, or a metric-compatible Arial substitute, changes glyph
outlines and the text extents that layout measures.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from matplotlib import font_manager

from generative_curation.cache import sha256_file


@dataclass(frozen=True)
class FontPin:
    family: str
    weight: str
    sha256: str
    required: bool  # DejaVu Sans ships with matplotlib; Arial is a macOS system font, not redistributable


FONT_PINS = (
    # matplotlib 3.10.8 mpl-data/fonts/ttf/DejaVuSans.ttf and DejaVuSans-Bold.ttf.
    FontPin("DejaVu Sans", "normal", "3fdf69cabf06049ea70a00b5919340e2ce1e6d02b0cc3c4b44fb6801bd1e0d22", required=True),
    FontPin("DejaVu Sans", "bold", "b184b89e3c1075f22f6b71575b6fc20d4972b3cfd3b23322ca6fd596dcaef167", required=True),
    # macOS /System/Library/Fonts/Supplemental/Arial.ttf and Arial Bold.ttf (embedded as ArialMT, Arial-BoldMT).
    FontPin("Arial", "normal", "525979822591a3447cfc49d943d6f7683508e25543407871c0ed8fed05fd2bd9", required=False),
    FontPin("Arial", "bold", "d72db21f9242aedd6b917d8549ad5921766b24d5f8d0becfda2ff4c620b3c2e0", required=False),
)


@dataclass(frozen=True)
class FontStatus:
    pin: FontPin
    path: Path | None
    ok: bool
    detail: str


def font_status(pin: FontPin) -> FontStatus:
    """Where matplotlib resolves ``pin``'s family and weight, and whether that file is the pinned one."""
    props = font_manager.FontProperties(family=pin.family, weight=pin.weight)
    try:
        path = Path(font_manager.findfont(props, fallback_to_default=False))
    except ValueError:
        return FontStatus(pin, None, ok=False, detail="not installed")
    if sha256_file(path) != pin.sha256:
        return FontStatus(pin, path, ok=False, detail=f"{path} is another version of the font")
    return FontStatus(pin, path, ok=True, detail="pinned file")


def unavailable_fonts(families: Iterable[str]) -> set[str]:
    """The families among ``families`` with a pinned weight that does not resolve to its pinned file here."""
    wanted = set(families)
    return {s.pin.family for s in (font_status(p) for p in FONT_PINS if p.family in wanted) if not s.ok}
