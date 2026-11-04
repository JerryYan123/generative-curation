# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fig:token-counts Tier 1, offline: the as-run script's own tally step over the frozen store artifacts."""

import importlib.util
import json
from pathlib import Path

SECTION = Path(__file__).parent.parent / "sections" / "sec6_analyses"
SOURCES = SECTION / "cache" / "fig6" / "sources"


class FrozenGcs:
    """Opens the paper's GCS objects from their frozen copies in the cache."""

    def __init__(self, files: dict[str, Path]):
        self._files = files

    def open(self, uri: str):
        return self._files[uri].open()


def _figures_module():
    spec = importlib.util.spec_from_file_location("gencur_test_sec6_figures", SECTION / "figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_store_artifacts_tally_to_the_cached_tally():
    script = _figures_module()._script_module()
    files = {script.TOPIC_NAMES_DISTRIBUTION: SOURCES / "gridv1" / "dclm_10k.json"}
    files |= {script.STORE_ARTIFACT.format(corpus=c): SOURCES / "stores" / f"{c}.json" for c in script.CORPUS_LABELS}
    script.filesystem = lambda _protocol: FrozenGcs(files)
    cached = json.loads((SECTION / "cache" / "fig6" / "topic_share_tally.json").read_text())
    assert script.read_tally() == cached
