# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import sys

from generative_curation.metrics.vendored_code import vendored_module


def test_vendored_scripts_import_without_leaving_sys_path_changed():
    before = list(sys.path)
    fidelity = vendored_module("content_fidelity")  # it inserts its parent directory into sys.path on import
    assert sys.path == before
    # The gold marks each post with a bare "Username:" line; recall counts the speakers a prediction keeps.
    gold = "Alice:\nhello there everyone, welcome to the forum\nBob:\nthanks for having me here today friends\n"
    assert fidelity.score_doc(gold, gold)["WHO"] == 1.0
    assert fidelity.score_doc(gold, "Alice:\nhello there everyone, welcome to the forum")["WHO"] == 0.5
