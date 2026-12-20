"""as_float: confounds that are times are read as times, in every form they arrive in.

`tests/test_audit_timelocale.py` pins the datetime64/timedelta64 arrays and a
time-zone-aware frame column. These cover the other forms the same cast met:
an object array from a frame that mixes a date column with a numeric one,
Python datetime/date/timedelta cells, pandas Timedelta and NaT cells, and
calendar units (months, years). Each was seen to fail on the plain
`np.asarray(x, dtype=float)` cast.
"""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

_MISSING = (
    "neg_vecs has NaN or infinite values; a missing or infinite confound cannot be matched on"
)
EPOCH = np.datetime64("1970-01-01", "D")

POS = np.array(["2020-01-10", "2020-06-10"], dtype="M8[D]")
NEG = np.array(["2020-06-11", "2020-01-11", "2020-03-01", "2020-09-01"], dtype="M8[D]")
NEG_IDS = ["a", "b", "c", "d"]
GC_POS, GC_NEG = [0.40, 0.55], [0.56, 0.41, 0.70, 0.30]


def _days(dates: np.ndarray) -> np.ndarray:
    return (dates - EPOCH) / np.timedelta64(1, "D")


def _frame(dates, gc) -> pd.DataFrame:
    return pd.DataFrame({"when": pd.to_datetime(dates), "gc": gc})


def test_a_frame_mixing_a_date_with_a_number_is_matched_on_both():
    """`frame[["when", "gc"]].to_numpy()` is an object array of Timestamps and floats.

    Old code: TypeError: float() argument must be a string or a real number,
    not 'Timestamp'.
    """
    pos, neg = _frame(POS, GC_POS), _frame(NEG, GC_NEG)
    assert pos.to_numpy().dtype == object  # the case under test
    by_days = cc.match_negatives(np.c_[_days(POS), GC_POS], NEG_IDS, np.c_[_days(NEG), GC_NEG])
    mixed = cc.match_negatives(pos.to_numpy(), NEG_IDS, neg.to_numpy())
    assert mixed.matched_ids == by_days.matched_ids == ["b", "a"]
    assert mixed.distances == pytest.approx(by_days.distances, rel=1e-9)
    # A missing date in that object array is a missing confound, as a NaN is.
    neg.loc[3, "when"] = pd.NaT
    with pytest.raises(ValueError) as refusal:
        cc.match_negatives(pos.to_numpy(), NEG_IDS, neg.to_numpy())
    assert str(refusal.value) == _MISSING


def test_python_datetimes_are_matched_on_their_instants():
    """Aware datetimes in two zones, naive ones and dates, as an object array.

    Old code: TypeError from float() for each.
    """
    plus5 = dt.timezone(dt.timedelta(hours=5))

    def as_datetimes(dates, tz):
        out = [dt.datetime.fromisoformat(str(d)).replace(tzinfo=dt.timezone.utc) for d in dates]
        return np.array([[t.astimezone(tz) if tz else t.replace(tzinfo=None)] for t in out])

    reference = cc.match_negatives(POS.reshape(-1, 1), NEG_IDS, NEG.reshape(-1, 1))
    for pos_tz, neg_tz in ((dt.timezone.utc, plus5), (None, None), (plus5, None)):
        got = cc.match_negatives(as_datetimes(POS, pos_tz), NEG_IDS, as_datetimes(NEG, neg_tz))
        assert got.matched_ids == reference.matched_ids == ["b", "a"]
        assert got.distances == pytest.approx(reference.distances, rel=1e-9)
    dates = np.array([[d.item()] for d in NEG], dtype=object)
    assert isinstance(dates[0, 0], dt.date)
    got = cc.match_negatives(POS.reshape(-1, 1), NEG_IDS, dates)
    assert got.matched_ids == ["b", "a"]


def test_timedelta_cells_are_durations_and_their_nat_is_missing():
    """pandas Timedelta and Python timedelta cells; NaT among them.

    Old code: TypeError from float() for the Timedelta and timedelta cells.
    """
    pos = np.array([1, 2], dtype="m8[s]")
    neg = np.array([1, 3], dtype="m8[s]")
    expected = cc.standardized_mean_differences(pos, neg)
    assert expected == pytest.approx([-1 / np.sqrt(5)], rel=1e-12)
    as_pandas = np.array([pd.Timedelta(seconds=1), pd.Timedelta(seconds=2)], dtype=object)
    as_python = np.array([dt.timedelta(seconds=1), dt.timedelta(seconds=3)], dtype=object)
    assert cc.standardized_mean_differences(as_pandas, as_python) == pytest.approx(
        expected, rel=1e-12
    )
    with_gap = np.array([pd.Timedelta(seconds=1), pd.NaT, pd.Timedelta(seconds=3)], dtype=object)
    assert np.isnan(cc.standardized_mean_differences(as_pandas, with_gap)[0])


def test_month_dates_are_matched_with_day_dates_as_dates():
    """A date at month resolution is the first of that month.

    Old code: the months' raw count (601) was compared with the days' (18000s).
    """
    pos = np.array([["2020-01"], ["2020-06"]], dtype="M8[M]")
    neg = np.array([["2020-06-02"], ["2020-01-02"], ["2020-03-15"], ["2020-09-15"]], "M8[D]")
    same = cc.match_negatives(pos.astype("M8[D]"), NEG_IDS, neg)
    assert same.matched_ids == ["b", "a"]
    mixed = cc.match_negatives(pos, NEG_IDS, neg)
    assert mixed.matched_ids == same.matched_ids
    assert mixed.distances == pytest.approx(same.distances, rel=1e-9)


def test_a_duration_in_months_is_refused_by_name():
    """A month has no fixed length in seconds. Old code: matched on the raw month count."""
    days = np.array([[30], [60]], dtype="m8[D]")
    assert cc.match_negatives(days, ["a", "b"], days[::-1]).matched_ids == ["b", "a"]
    with pytest.raises(TypeError) as refusal:
        cc.match_negatives(np.array([[1], [2]], dtype="m8[M]"), ["a", "b"], days)
    assert str(refusal.value) == (
        "pos_vecs holds durations in months, which have no fixed length in seconds; "
        "convert them to days or finer first"
    )
