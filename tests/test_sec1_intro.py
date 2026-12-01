# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Figure 1's scatter panel: the rerun arms' pool sizes and the markers the replayed render plots."""

import importlib.util
from pathlib import Path

SECTION = Path(__file__).resolve().parents[1] / "sections" / "sec1_intro"
ARM = "_10k_mix_olmixexact_lambda0p01"


def _figures():
    spec = importlib.util.spec_from_file_location("gencur_test_sec1_figures", SECTION / "figures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_comprehension_built_arms_get_their_base_cache_s_size():
    tokens = _figures().rerun_pool_tokens(SECTION / "vendored" / "rerun_20261201" / "curation_plan.py")
    assert {c: tokens[f"{c}{ARM}"] for c in ("nemotron_repro_full", "gc_cascade_c075", "dclm_repro")} == {
        "nemotron_repro_full": 95_246_536_426,  # built in a **{...} comprehension
        "gc_cascade_c075": 103_539_122_178,  # built in a **{...} comprehension
        "dclm_repro": 9_474_936_557,  # a literal entry
    }
    assert tokens["nemotron_repro_org_10k_mix_mmlu_stem_clp_r100k20_lambda0p05"] == 69_179_291_184


def test_panel_markers_are_each_rerun_arm_s_lowest_loss_up_to_2_9b():
    figures = _figures()
    with figures.rerun_tree() as tree:
        markers = figures.panel_markers(tree)
    assert {arm: (tokens, round(loss, 6)) for arm, (tokens, loss) in markers.items()} == {
        "dclm_repro": (9_474_936_557, 2.602081),
        "nemotron_repro_full": (95_246_536_426, 2.738802),
        "nemotron_repro_org": (69_179_291_184, 2.919594),
        "fineweb_repro": (44_754_216_144, 3.173775),
        "resiliparse_c075": (387_530_349_605, 2.615102),
        "gc_llm_c075": (128_306_662_707, 2.597205),
        "gc_cascade_c075": (103_539_122_178, 2.420704),
    }
