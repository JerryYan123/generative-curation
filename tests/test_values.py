# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import pytest

from generative_curation.verify.values import (
    Rounding,
    format_value,
    matches,
    max_abs_diff,
    parse_format,
    rounding_margin,
)


@pytest.mark.parametrize(
    ("value", "text", "rule", "via"),
    [
        (0.7835, "0.783", Rounding.HALF_EVEN, None),  # the binary value sits just below the midpoint
        (0.7835, "0.784", Rounding.HALF_UP, None),
        (0.858485, "0.859", Rounding.DOUBLE, 4),  # 4 places, then 3
        (36.51, "36", Rounding.DOUBLE, 1),  # 36.5 is a binary tie, so it goes to even
        (1.6657, "1.6", Rounding.FLOOR, None),
        (12.501, "12", Rounding.TRUNC, None),
        (12.501, "13", Rounding.CEIL, None),
        (1934, "1,934", Rounding.HALF_EVEN, None),
        (1.7753e26, "1.78e26", Rounding.HALF_EVEN, None),
        (-2.2364297, "-2.236", Rounding.HALF_EVEN, None),
    ],
)
def test_prints_as_the_paper_did(value, text, rule, via):
    assert matches(value, text, rule, via)


def test_single_rounding_misses_a_double_rounded_cell():
    assert format_value(0.858485, parse_format("0.859"), Rounding.HALF_EVEN) == "0.858"


def test_rounding_margin_flags_values_near_a_boundary():
    assert rounding_margin(0.870507, 3) == pytest.approx(7e-6, abs=1e-12)
    assert rounding_margin(0.873541, 3) == pytest.approx(4.1e-5, abs=1e-12)
    assert rounding_margin(0.8714190, 3) > 5e-5


def test_rejects_text_that_is_not_a_plain_number():
    with pytest.raises(ValueError, match="plain printed number"):
        parse_format("~20T")


def test_double_rounding_needs_a_finer_intermediate_precision():
    with pytest.raises(ValueError, match="via"):
        format_value(0.5, parse_format("0.5"), Rounding.DOUBLE, via=1)


def test_max_abs_diff_compares_equal_length_point_lists():
    assert max_abs_diff([1.0, 2.0], [1.0, 2.0 + 1e-9]) == pytest.approx(1e-9)
    with pytest.raises(ValueError):
        max_abs_diff([1.0], [1.0, 2.0])


@pytest.mark.parametrize("rule", [Rounding.HALF_EVEN, Rounding.HALF_UP, Rounding.CEIL])
def test_a_value_that_rounds_to_zero_prints_unsigned(rule):
    # tab:fx-contrasts prints the Olmix 2.9B "Upstream -> our fork" mean, -0.000335, as 0.000.
    assert format_value(-0.000335, parse_format("0.000"), rule) == "0.000"
