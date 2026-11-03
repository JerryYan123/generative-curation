# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The pdfcrop wrapper the paper applied to some figures (TeX Live 2022 pdfcrop 1.40 with Ghostscript 9.55.0).

pdfcrop measures the inked bounding box with Ghostscript and re-wraps the page with pdfTeX, so a wrapper's
own bytes carry pdfTeX's dates and /ID while the drawing inside is the figure's, stream for stream. Pass
``source_date_epoch`` for a wrapper that is identical from run to run (it still differs from the paper's).
"""

import os
import subprocess
from pathlib import Path

PDFCROP = "pdfcrop"
PDFCROP_MARGINS = "0"


def pdfcrop(source: Path, target: Path, *, source_date_epoch: int | None = None) -> None:
    """Crop ``source`` to its inked bounding box with zero margins, writing ``target``."""
    env = dict(os.environ)
    if source_date_epoch is not None:
        env.update(SOURCE_DATE_EPOCH=str(source_date_epoch), FORCE_SOURCE_DATE="1")
    subprocess.run(
        [PDFCROP, "--margins", PDFCROP_MARGINS, str(source), str(target)], check=True, capture_output=True, env=env
    )
