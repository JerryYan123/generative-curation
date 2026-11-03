# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import time

import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

from generative_curation.registry import RenderSpec
from generative_curation.render.env import paper_render
from generative_curation.render.fonts import FONT_PINS, font_status, unavailable_fonts


def _spec(dpr: int = 1, creation_date: str | None = None, mod_date: str | None = None) -> RenderSpec:
    return RenderSpec(dpr=dpr, creation_date=creation_date, mod_date=mod_date, crop=False, fonts=("DejaVu Sans",))


def test_retina_ratio_doubles_layout_dpi_but_not_saved_dpi(tmp_path):
    with paper_render(_spec(dpr=2)):
        fig, _ = plt.subplots(figsize=(3, 2))
        layout_dpi, original_dpi = fig.dpi, fig._original_dpi
        fig.savefig(tmp_path / "a.png")  # savefig.dpi defaults to "figure", i.e. the original dpi
    assert (layout_dpi, original_dpi) == (2 * matplotlib.rcParamsDefault["figure.dpi"], 100)
    with Image.open(tmp_path / "a.png") as image:
        assert image.size == (300, 200)


def test_pinned_dates_are_written_verbatim_in_any_time_zone(tmp_path, monkeypatch):
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    try:
        with paper_render(_spec(creation_date="D:20260526023310-07'00'", mod_date="D:20260526023311-07'00'")):
            fig, ax = plt.subplots()
            ax.plot([0, 1])
            fig.savefig(tmp_path / "a.pdf")
    finally:
        monkeypatch.undo()
        time.tzset()
    pdf = (tmp_path / "a.pdf").read_bytes()
    assert b"/CreationDate (D:20260526023310-07'00')" in pdf
    assert b"/ModDate (D:20260526023311-07'00')" in pdf


def test_each_render_starts_from_default_rcparams_and_restores_the_caller_s(tmp_path):
    with matplotlib.rc_context({"lines.linewidth": 9.0}):
        with paper_render(_spec()):
            inside = matplotlib.rcParams["lines.linewidth"]
            plt.rcParams.update({"font.size": 37})
            plt.figure()
        after = (matplotlib.rcParams["lines.linewidth"], matplotlib.rcParams["font.size"])
    assert inside == matplotlib.rcParamsDefault["lines.linewidth"]
    assert after == (9.0, matplotlib.rcParamsDefault["font.size"])
    assert plt.get_fignums() == []


def test_bundled_dejavu_sans_is_the_pinned_file():
    for pin in FONT_PINS:
        if pin.family == "DejaVu Sans":
            status = font_status(pin)
            assert status.ok, status.detail
    assert unavailable_fonts(["DejaVu Sans"]) == set()
