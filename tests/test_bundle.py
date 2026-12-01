# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import json
from pathlib import Path

from generative_curation.cache import sha256_file

ROOT = Path(__file__).resolve().parents[1]


def test_bundle_pins_every_manifest():
    bundle = json.loads((ROOT / "BUNDLE.json").read_text())
    manifests = [ROOT / "references" / "MANIFEST.tsv", *sorted(ROOT.glob("sections/*/cache/**/MANIFEST.tsv"))]
    assert {m.relative_to(ROOT).as_posix(): sha256_file(m) for m in manifests} == bundle["manifests"]
