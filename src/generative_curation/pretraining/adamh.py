# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The AdamH recipe of Table ``tab:adamh-formulas``, read from the as-run ``completed_adamh.py``.

The module imports Levanter, Fray and Marin, so it is parsed, not imported: the reference point and fixed
settings are the literal field defaults of ``CompletedAdamHHeuristic``, the step target is the module
constant ``STEPS_PER_RUN``, and the learning rate's token exponent is the literal power in
``_compute_learning_rate``.
"""

import ast
import math

from generative_curation.pretraining.asrun import TAG, class_constants, constant

SOURCE = TAG / "completed_adamh.py"
HEURISTIC = "CompletedAdamHHeuristic"
LEARNING_RATE_LAW = "_compute_learning_rate"
PERCENT = 100


def recipe() -> dict[str, float]:
    """The table's printed numbers, keyed by the field each comes from."""
    fields = class_constants(SOURCE, HEURISTIC)
    return {
        "lr_base": fields["lr_base"],
        "lr_token_exponent": _learning_rate_token_exponent(),
        "adam_lr_base": fields["adam_lr_base"],
        "epsilon_base": fields["epsilon_base"],
        "beta2_base": fields["beta2_base"],
        "min_beta2": fields["min_beta2"],
        "max_beta2": fields["max_beta2"],
        "beta1": fields["beta1"],
        "reference_batch_size": fields["reference_batch_size"],
        "steps_per_run_log2": math.log2(constant(SOURCE, "STEPS_PER_RUN")),
        "max_grad_norm": fields["max_grad_norm"],
        "warmup_percent": fields["warmup"] * PERCENT,
        "decay_percent": fields["decay"] * PERCENT,
        "min_lr_ratio": fields["min_lr_ratio"],
        "z_loss_weight": fields["z_loss_weight"],
        "max_learning_rate": fields["max_learning_rate"],
    }


def _learning_rate_token_exponent() -> float:
    """The constant power in ``lr = lr0 * sqrt(B/B0) * (T0/T)**0.3``."""
    tree = ast.parse(SOURCE.read_text())
    [law] = [
        node
        for cls in tree.body
        if isinstance(cls, ast.ClassDef) and cls.name == HEURISTIC
        for node in cls.body
        if isinstance(node, ast.FunctionDef) and node.name == LEARNING_RATE_LAW
    ]
    [power] = [
        node.right.value
        for node in ast.walk(law)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow) and isinstance(node.right, ast.Constant)
    ]
    return power
