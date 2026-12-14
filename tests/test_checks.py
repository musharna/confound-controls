"""as_index: the one check every position and count argument goes through (#39)."""

import re
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

from confound_controls._checks import as_index


def _refusal(name, value):
    return (
        f"{name} must be an integer, got {type(value).__name__} {value!r}; "
        f"positions and counts are not rounded or truncated"
    )


@pytest.mark.parametrize(
    "value",
    [
        2.0,
        2.5,
        np.float64(2.0),
        np.float32(2.0),
        float("nan"),
        "2",
        None,
        Fraction(4, 2),
        Decimal(2),
        np.array([2]),
        np.array(2.0),
        2 + 0j,
    ],
    ids=[
        "whole-float",
        "fractional-float",
        "np.float64",
        "np.float32",
        "nan",
        "str",
        "None",
        "whole-Fraction",
        "whole-Decimal",
        "1-element-array",
        "0-d-float-array",
        "complex",
    ],
)
def test_a_non_integer_is_refused_by_name_and_never_rounded(value):
    # Only values every supported numpy refuses. np.bool_ is not among them:
    # numpy 2.2 (the lock's pick for Python 3.10) still gives it a deprecated
    # __index__, later versions do not, and as_index defers to operator.index
    # on whichever numpy is installed, as a slice does.
    # Called directly with values no caller in the package passes on purpose:
    # whole-number floats, Fractions and Decimals are refused, not rounded, and
    # the message names the argument it was given, not a fixed one.
    with pytest.raises(TypeError, match="^" + re.escape(_refusal("start", value)) + "$"):
        as_index(value, "start")
    with pytest.raises(TypeError, match="^" + re.escape(_refusal("n", value)) + "$"):
        as_index(value, "n")
    # Positive control: the integer it would have been is accepted.
    assert as_index(2, "start") == 2


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, 0),
        (-3, -3),
        (2**70, 2**70),
        (np.int64(5), 5),
        (np.uint8(255), 255),
        (np.array(7), 7),
        (True, 1),
    ],
    ids=["zero", "negative", "beyond-int64", "np.int64", "np.uint8", "0-d-int-array", "bool"],
)
def test_an_integer_comes_back_as_the_same_python_int(value, expected):
    # Exactly what Python's own slicing accepts (operator.index), returned as a
    # plain int so a numpy scalar does not travel further than the entry point.
    # Range checks are the caller's: 0 and negatives pass through untouched.
    out = as_index(value, "x")
    assert out == expected
    assert type(out) is int
