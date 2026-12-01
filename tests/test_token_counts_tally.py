# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""fig:token-counts Tier 1, offline: the rerun's tally step over the frozen store artifacts."""

import importlib.util
import json
import runpy
from pathlib import Path

from generative_curation.cache import read_manifest

SECTION = Path(__file__).parent.parent / "sections" / "sec6_analyses"
CACHE = SECTION / "cache"
SOURCES = CACHE / "fig6_rerun" / "sources"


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


def test_the_rerun_store_artifacts_tally_to_the_cached_tally():
    figures = _figures_module()
    with figures.panel_module() as panel:
        # As plot_fig6_rerun.py patches the paper script: per-corpus store regions and the rerun corpora.
        rerun = runpy.run_path(str(figures.RERUN_SCRIPT), run_name="gencur_test_plot_fig6_rerun")
        panel.STORE_ARTIFACT = rerun["_StorePath"]()
        panel.CORPUS_LABELS = {corpus: label for corpus, (label, _) in rerun["CORPORA"].items()}
        files = {panel.TOPIC_NAMES_DISTRIBUTION: SOURCES / "gridv1" / "dclm_10k.json"}
        files |= {panel.STORE_ARTIFACT.format(corpus=c): SOURCES / "stores" / f"{c}.json" for c in panel.CORPUS_LABELS}
        panel.filesystem = lambda _protocol: FrozenGcs(files)
        tally = panel.read_tally()
    assert tally == json.loads(figures.TALLY.read_text())
    rows = {e.path: e.source_uri for e in read_manifest(CACHE / "MANIFEST.tsv")}
    assert {rows[path.relative_to(CACHE).as_posix()] for path in files.values()} == set(files)
