# Render environment

The paper's figures were drawn with matplotlib 3.10.8 on macOS arm64. Byte identity depends on the library
versions, the font files, the display's device-pixel ratio, the PDF dates and, for three figures, the pdfcrop
build. `src/generative_curation/render/` reproduces that machine headlessly, and `gencur env check` compares the
current machine with it:

```bash
uv run gencur env check
```

It prints one row per pin (paper, here, state, what a mismatch affects), then the artifacts this machine checks at
a lower level. It exits 1 when a required pin differs.

## Pins

Required pins change the drawing; `pyproject.toml` installs them at these versions.

| Pin | Version | A mismatch affects |
|---|---|---|
| matplotlib | 3.10.8, with its bundled FreeType 2.6.1 | all drawing; glyph shapes |
| numpy / scipy / pandas | 2.3.5 / 1.17.0 / 2.2.2 | plotted values, smoothing and fits, cache loading |
| seaborn | 0.13.2 | seaborn styling (`fig:token-counts`) |
| fontTools | 4.61.1 | PDF font subsets |
| Pillow | 13.0.0 | PNG encoding |
| contourpy, kiwisolver, pyparsing, cycler | 1.3.3, 1.4.9, 3.3.1, 0.12.1 | contours, constrained layout, mathtext, style cycles |
| DejaVu Sans, normal and bold | matplotlib 3.10.8's `mpl-data/fonts/ttf/DejaVuSans.ttf` and `DejaVuSans-Bold.ttf`, pinned by sha256 | text layout of every data figure except `fig:token-counts` |

Optional pins:

| Pin | Version | Effect |
|---|---|---|
| Python | 3.12.11 (`.python-version`) | none known; `pyproject.toml` accepts any 3.12 |
| zlib used by Python | 1.2.12 | PDF stream compression; see Compression below |
| zlib used by Pillow | 1.3.1.zlib-ng (the macOS wheel) | PNG compression; see Compression below |
| Arial, normal and bold | macOS `/System/Library/Fonts/Supplemental/Arial.ttf` and `Arial Bold.ttf`, pinned by sha256, embedded as `ArialMT` and `Arial-BoldMT` | `fig:token-counts` only. Its label fitting measures Arial, so without the pinned files it is checked at `values` |
| pdfcrop / Ghostscript / pdfTeX | pdfcrop 1.40, Ghostscript 9.55.0, pdfTeX 1.40.24 (TeX Live 2022) | the crop wrappers of the three cropped figures |
| pdftoppm | any | page rasters in the diagnosis of a differing PDF |
| Node | v23.11.0 | the Tier 1 planner series behind `fig:cascade`, `tab:arch-sweep` and `tab:config-sweep` |

Arial is a macOS system font and is not redistributable. A metric-compatible substitute or another Arial version
changes glyph outlines and text extents, so it does not satisfy the pin.

## What `paper_render` sets

Every figure renders inside `generative_curation.render.env.paper_render(spec)`, with the `render` block of its
registry entry:

- **Backend and style.** Agg, starting from matplotlib's built-in rcParams (`rcdefaults()` inside `rc_context`);
  all figures are closed before and after, so one artifact cannot leak style into another.
- **Device-pixel ratio.** The macOS backend on a Retina display gives every pyplot canvas a device-pixel ratio of
  2. The figure dpi doubles while `tight_layout` measures text, but `_original_dpi` (used for PDFs and
  `dpi="figure"` images) does not. Wrapping `pyplot.figure` (which also covers `subplots`) to call
  `fig.canvas._set_device_pixel_ratio(2)` reproduces this under Agg. Four figures were drawn this way (`dpr: 2`):
  `fig:domain-comparison-1b`, `fig:domain-comparison-157`, `fig:scaling_pool_results` and `fig:winner_regions`.
- **PDF dates.** matplotlib stamps a PDF with a naive local `CreationDate` and the zone offset of `time.altzone` (the
  daylight-saving offset), so files drawn in winter print the summer offset: `-07'00'` under US/Pacific, `-04'00'` under
  US/Eastern. The registry pins each date string exactly as the paper's file prints
  it, and the render passes it to `savefig` as metadata, which also makes renders independent of the local time
  zone. A pinned date that the reference file does not print is reported as a problem before rendering. For a
  cropped figure the pinned date is the inner figure's.

| Figure | `CreationDate` | `dpr` | Crop | Font |
|---|---|---|---|---|
| `fig:headline-figure (the scatter panel)` | `D:20261128002236-04'00'` | 1 |  | DejaVu Sans |
| `fig:cascade` | `D:20260925000321-07'00'` | 1 |  | DejaVu Sans |
| `fig:main-results` | `D:20261128001358-04'00'` | 1 |  | DejaVu Sans |
| `fig:domain-comparison-1b` | `D:20261130105745-04'00'` | 2 | yes | DejaVu Sans |
| `fig:main-results-uncheatable` | `D:20261130104932-04'00'` | 1 |  | DejaVu Sans |
| `fig:domain-comparison-157` | `D:20261130105744-04'00'` | 2 | yes | DejaVu Sans |
| `fig:single_spec` | `D:20261130104957-04'00'` | 1 |  | DejaVu Sans |
| `fig:token-counts` | `D:20261130100924-04'00'` | 1 | yes | Arial |
| `fig:natural-mix` | `D:20261130091109-04'00'` | 1 |  | DejaVu Sans |
| `fig:filter-ablation` | `D:20261114161610-07'00'` | 1 |  | DejaVu Sans |
| `fig:extractor-ablation` | `D:20261114161610-07'00'` | 1 |  | DejaVu Sans |
| `fig:alt-baselines-olmix` | `D:20261130105504-04'00'` | 1 |  | DejaVu Sans |
| `fig:alt-baselines-uncheatable` | `D:20261130105514-04'00'` | 1 |  | DejaVu Sans |
| `fig:alt-baselines-natural` | `D:20261130105400-04'00'` | 1 |  | DejaVu Sans |
| `fig:scaling_pool_results` | `D:20260526023310-07'00'` | 2 |  | DejaVu Sans |
| `fig:winner_regions` | `D:20260526030700-07'00'` | 2 |  | DejaVu Sans |

`fig:curation-examples` and the composite of `fig:headline-figure` are Keynote exports shipped as `copy`.

## Crop wrappers

The paper's files of `fig:domain-comparison-1b`, `fig:domain-comparison-157` and `fig:token-counts` are pdfcrop
wrappers: pdfcrop measures the inked bounding box with Ghostscript and re-wraps the page with pdfTeX, so the
wrapper's bytes carry pdfTeX's dates and `/ID` while the drawing inside is the figure's. These figures are checked
at `stream`, which holds with or without a crop.

- The two bar figures are cropped (`pdfcrop --margins 0`) only where pdfcrop and Ghostscript match the pins, since
  other versions can move the bounding box. Elsewhere the PDF stays uncropped, with the same drawing.
- `fig:token-counts` is cropped whenever pdfcrop is installed. `SOURCE_DATE_EPOCH` is set to the paper crop's time,
  2026-11-30T15:09:24Z, so the wrapper is identical from run to run, though not to the paper's.

## Compression

Compression comes from the platform's builds, not from the drawing. CPython's zlib writes PDF streams and Pillow's
zlib writes PNGs. zlib 1.2.12 (macOS) and 1.3.1 (Linux) deflate identically. The macOS Pillow wheel bundles
zlib-ng and the manylinux wheel plain zlib, so PNG bytes differ while pixels do not. On a machine whose zlib differs
from the paper machine's, a `byte` output passes when its decoded content equals the reference: PDF streams, Info
and `/ID`, or PNG pixels and text chunks.

## Platforms

- **macOS arm64** with the pins above (the paper's machine): every artifact checks at its registry level.
- **Linux x86_64**: checked on Debian 13 with `uv sync --frozen` under both uv's CPython 3.12.11 and Debian's
  CPython 3.12.16, on `fig:cascade`, `fig:main-results` and `fig:scaling_pool_results`. Their PDFs are
  byte-identical to the paper's files; the PNG twins differ in bytes and are pixel-identical. Agg and FreeType
  rasterize identically on both platforms. `fig:token-counts` drops to `values` (no Arial), and the bar figures stay
  uncropped unless TeX Live 2022 and Ghostscript 9.55.0 are installed.
