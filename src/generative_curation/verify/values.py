# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Print-precision checks: format a computed value the way the paper printed it.

The paper used several rounding rules, and some printed digits depend on the rule: the extraction-quality
table reproduces only with double rounding through Python floats (4 places, then 3), "up to 12x" truncates
12.50, and two cascade-sweep cells sit within 5e-5 of a 3-place boundary. Each rule is explicit here and
none substitutes for another.
"""

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_DOWN, ROUND_FLOOR, ROUND_HALF_UP, Decimal
from enum import StrEnum

# Vector points extracted from the paper's PDFs agree with the cache to this absolute tolerance.
POINT_TOLERANCE = 1e-8

_NUMBER_RE = re.compile(
    r"^-?(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?(?:e(?P<exp>-?\d+))?$",
)


class Rounding(StrEnum):
    # Python float formatting (f"{x:.3f}", round()): the exact binary value, ties to even. 0.7835 is stored
    # just below the midpoint, so it prints 0.783.
    HALF_EVEN = "half_even"
    # Decimal half-up on the shortest repr: 0.7835 prints 0.784.
    HALF_UP = "half_up"
    # Toward -inf / +inf / zero on the shortest repr: 1.6657 floors to 1.6; 12.501 truncates to 12.
    FLOOR = "floor"
    CEIL = "ceil"
    TRUNC = "trunc"
    # HALF_EVEN to `via` places, then HALF_EVEN to the printed places: 0.858485 -> 0.8585 -> 0.859, where
    # single rounding gives 0.858; 36.51 -> 36.5 -> 36 (a binary tie, to even).
    DOUBLE = "double"


_DECIMAL_MODES = {
    Rounding.HALF_UP: ROUND_HALF_UP,
    Rounding.FLOOR: ROUND_FLOOR,
    Rounding.CEIL: ROUND_CEILING,
    Rounding.TRUNC: ROUND_DOWN,
}


@dataclass(frozen=True)
class NumberFormat:
    """The shape of a printed number: places after the point, thousands commas, scientific notation."""

    decimals: int
    thousands: bool
    scientific: bool  # e.g. 1.78e26; `decimals` then counts mantissa places


def parse_format(text: str) -> NumberFormat:
    match = _NUMBER_RE.match(text)
    if match is None:
        raise ValueError(f"{text!r} is not a plain printed number (digits, optional commas, point, e-exponent)")
    scientific = match["exp"] is not None
    thousands = "," in match["int"]
    if scientific and thousands:
        raise ValueError(f"{text!r} mixes thousands separators with an exponent")
    return NumberFormat(decimals=len(match["frac"] or ""), thousands=thousands, scientific=scientific)


def format_value(value: float, fmt: NumberFormat, rule: Rounding, via: int | None = None) -> str:
    """Print ``value`` with ``fmt``'s shape under ``rule``; ``via`` is the intermediate precision of DOUBLE.

    A value that rounds to zero prints unsigned (``0.000``, never ``-0.000``), as LaTeX tables and the paper do.
    """
    value = float(value)
    if (rule == Rounding.DOUBLE) != (via is not None):
        raise ValueError("`via` goes with Rounding.DOUBLE, and only with it")
    if fmt.scientific:
        if rule != Rounding.HALF_EVEN:
            raise ValueError(f"scientific notation is printed with half_even only, not {rule}")
        mantissa, exponent = f"{value:z.{fmt.decimals}e}".split("e")
        return f"{mantissa}e{int(exponent)}"
    group = "," if fmt.thousands else ""
    if rule == Rounding.HALF_EVEN:
        return f"{value:z{group}.{fmt.decimals}f}"
    if rule == Rounding.DOUBLE:
        if via <= fmt.decimals:
            raise ValueError(f"double rounding needs via > {fmt.decimals} printed places, got {via}")
        return f"{float(f'{value:.{via}f}'):z{group}.{fmt.decimals}f}"
    quantum = Decimal(1).scaleb(-fmt.decimals)
    rounded = Decimal(repr(value)).quantize(quantum, rounding=_DECIMAL_MODES[rule])
    return f"{rounded:z{group}.{fmt.decimals}f}"


def matches(value: float, text: str, rule: Rounding, via: int | None = None) -> bool:
    """Whether ``value`` prints as ``text`` under ``rule``."""
    return format_value(value, parse_format(text), rule, via) == text


def rounding_margin(value: float, decimals: int) -> float:
    """Distance from ``value`` to the nearest rounding boundary at ``decimals`` places (small = fragile)."""
    scaled = float(value) * 10**decimals
    return abs(scaled - math.floor(scaled) - 0.5) / 10**decimals


def max_abs_diff(a: Sequence[float], b: Sequence[float]) -> float:
    """Largest absolute difference between two equally long point sequences."""
    if len(a) != len(b):
        raise ValueError(f"{len(a)} points vs {len(b)}")
    return max((abs(x - y) for x, y in zip(a, b, strict=True)), default=0.0)
