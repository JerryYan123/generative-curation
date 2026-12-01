# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Which current paper artifacts each run of the paper's original (``paper-asrun``) tree feeds.

The main results, the domain comparison, the natural-mix figure and the topic shares now plot the c075 corpora and
the reproduced baselines (families of the ``rerun-asrun-20261201`` pin). The original runs still feed the
alt-baselines appendix (the released datasets filtered to the pool), the single-spec arm, and the data-curation
ablations (old-dedup Resiliparse, GC-Cascade, GC-LLM and GC-LLM's documents re-extracted with the Cascade
Extractor). The paper-pin family generator (:mod:`generative_curation.bridge.build_cells`) labels its cells with
these maps; a run or corpus that no current artifact uses maps to no label.
"""

GENERAL = "_mix_olmixexact_lambda0p01"
ALT_MIX = ("fig:alt-baselines-olmix", "fig:alt-baselines-uncheatable")
ALT_NATURAL = ("fig:alt-baselines-natural",)
DOMAIN = ("fig:domain-comparison-1b", "fig:domain-comparison-157")
FILTER = ("fig:filter-ablation",)
EXTRACTOR = ("fig:extractor-ablation",)

# grid corpus -> artifacts its swarm, fits and grid store feed (through its general Olmix arm)
GRID_CORPUS_ARTIFACTS: dict[str, tuple[str, ...]] = {
    "dclm_10k": ALT_MIX,
    "nemotron_full_10k": ALT_MIX,
    "fineweb_cc_10k": ALT_NATURAL,  # its Olmix arm's mixing gain is stated with the alt-baselines natural figure
    "fineweb_edu_10k": ALT_NATURAL,
    "high_quality_10k": ("fig:single_spec",),
    "lpv11_10k": (*EXTRACTOR, *FILTER),  # the re-extracted arm keeps GC-LLM's labels and mixture
    "lpv11_forkrs_10k": (*EXTRACTOR, *FILTER),
    "lpv11_fastpipe_v2_10k": FILTER,
    "resiliparse_10k": FILTER,
}
# training method -> artifacts its runs are plotted in
METHOD_ARTIFACTS: dict[str, tuple[str, ...]] = {
    **{f"{corpus}{GENERAL}": arts for corpus, arts in GRID_CORPUS_ARTIFACTS.items() if corpus != "lpv11_10k"},
    f"lpv11_10k{GENERAL}": EXTRACTOR,
    "dclm_10k": ALT_NATURAL,
    "nemotron_10k": ALT_NATURAL,
    "fineweb_cc_10k": ALT_NATURAL,
    "fineweb_edu_10k": (*ALT_NATURAL, *DOMAIN),  # the domain-comparison figures' natural FineWeb-Edu row
}


def method_artifacts(method: str) -> list[str]:
    return sorted(METHOD_ARTIFACTS.get(method, ()))


def grid_corpus_artifacts(corpus: str) -> list[str]:
    return sorted(GRID_CORPUS_ARTIFACTS.get(corpus, ()))


def run_method(stem: str) -> str:
    """``curation-<method>-expFM_natural-<budget>-...`` -> ``<method>``."""
    return stem.removeprefix("curation-").split("-expFM_natural-")[0]
