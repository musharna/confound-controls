"""Audit: time, time zones, locale and paths at the package's entry points.

The package reads no files, parses no dates and formats no locale-dependent
numbers, so its time surface is what a caller hands it: a confound column of
dates (a collection date is a textbook batch confound) or durations, and
timestamps given to `assert_ablation_changed_input`. Every entry point that
matches on, standardises or models confounds casts them with
`np.asarray(..., dtype=float)`. numpy allows that cast for datetime64 and
timedelta64 -- pandas deliberately refuses it ("Cannot cast DatetimeArray to
dtype float64") -- and what it produces is a raw count of the array's own
unit, with NaT as the int64 minimum. Three things follow, each pinned below:

- a missing date or duration (NaT) becomes -9.2e18, a finite number, so the
  NaN/inf refusal that exists for missing confounds (#39) never sees it;
- the unit is dropped, so the same dates at two resolutions (days in one
  frame, seconds in another) are compared as numbers 86400x apart;
- a time-zone-aware column, which pandas hands over as an object array of
  Timestamps, cannot be cast at all and leaks float()'s TypeError, although
  the same instants without a zone are matched.

Tests that pin a real bug are strict xfails whose `raises=` is the exception
the bug produces today, so each fails for its stated reason and turns into an
XPASS (a failure, under strict) the day it is fixed. Every test also holds a
positive control on the legitimate path.
"""

from __future__ import annotations

import datetime as dt
import os
import subprocess
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import numpy as np
import pandas as pd
import pytest

import confound_controls as cc

_REPO = Path(__file__).resolve().parents[1]

try:
    NY = ZoneInfo("America/New_York")
except ZoneInfoNotFoundError:  # no system tz database (and no tzdata wheel)
    NY = None
needs_tz = pytest.mark.skipif(NY is None, reason="no IANA time zone database on this host")

# A strict xfail fails "for the stated reason" only if the exception it
# expects is the one the bug raises: DID NOT RAISE is pytest's Failed, a
# BaseException, and a pytest.raises(match=...) on the wrong message is an
# AssertionError.
DID_NOT_RAISE = pytest.fail.Exception

_MISSING = (
    "neg_vecs has NaN or infinite values; a missing or infinite confound cannot be matched on"
)

# Positives on 10 Jan and 10 Jun 2020. "a" sits a day after the June positive
# and "b" a day after the January one; "c" and "d" are far from both, so the
# match is selective and its only correct answer is a for June, b for January.
POS_DATES = np.array([["2020-01-10"], ["2020-06-10"]], dtype="M8[D]")
NEG_DATES = np.array(
    [["2020-06-11"], ["2020-01-11"], ["2020-03-01"], ["2020-09-01"]], dtype="M8[D]"
)
NEG_IDS = ["a", "b", "c", "d"]
EPOCH = np.datetime64("1970-01-01", "D")


def _days(dates: np.ndarray) -> np.ndarray:
    """Days since the epoch as float, computed in datetime arithmetic, not by a cast."""
    return (dates - EPOCH) / np.timedelta64(1, "D")


# --------------------------------------------------------------------------
# Dates as confounds: what works, and must keep working
# --------------------------------------------------------------------------


def test_a_date_confound_is_matched_as_its_days_since_the_epoch():
    by_date = cc.match_negatives(POS_DATES, NEG_IDS, NEG_DATES)
    by_days = cc.match_negatives(_days(POS_DATES), NEG_IDS, _days(NEG_DATES))
    assert by_days.matched_ids == by_date.matched_ids == ["b", "a"]
    assert by_days.matched_positions == by_date.matched_positions == [0, 1]
    assert by_date.complete and by_date.selective
    # Not compared bit for bit: a fix for the NaT and resolution bugs below
    # may well convert every time to one finer unit first.
    assert by_date.distances == pytest.approx(by_days.distances, rel=1e-12)
    assert by_date.distances == pytest.approx([0.011429587437057132] * 2, rel=1e-12)


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_a_date_confound_matches_the_same_at_every_resolution(unit):
    """Both groups at one finer resolution: the standardisation is unit-free."""
    reference = cc.match_negatives(POS_DATES, NEG_IDS, NEG_DATES)
    fine = cc.match_negatives(
        POS_DATES.astype(f"M8[{unit}]"), NEG_IDS, NEG_DATES.astype(f"M8[{unit}]")
    )
    assert fine.matched_ids == reference.matched_ids == ["b", "a"]
    assert fine.matched_positions == reference.matched_positions
    assert fine.distances == pytest.approx(reference.distances, rel=1e-9)


def test_smd_of_dates_is_the_smd_of_their_days_at_any_resolution():
    pos, neg = _days(POS_DATES).ravel(), _days(NEG_DATES).ravel()
    pooled = np.sqrt((pos.var(ddof=1) + neg.var(ddof=1)) / 2)
    by_hand = (pos.mean() - neg.mean()) / pooled
    assert by_hand == pytest.approx(-0.3205740716828341, rel=1e-12)
    for unit in ("D", "s", "ns"):
        smd = cc.standardized_mean_differences(
            POS_DATES.astype(f"M8[{unit}]"), NEG_DATES.astype(f"M8[{unit}]")
        )
        assert smd == pytest.approx([by_hand], rel=1e-12), unit


# --------------------------------------------------------------------------
# NaT: a missing date is read as a date 2**63 units before the epoch
# --------------------------------------------------------------------------


def _with_missing(dates: np.ndarray, row: int) -> np.ndarray:
    out = dates.copy()
    out[row, 0] = np.datetime64("NaT", "D")
    return out


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="match_negatives casts NaT to -9.2e18, so a missing date passes the NaN/inf refusal",
)
def test_match_negatives_refuses_a_missing_date_as_it_refuses_a_missing_number():
    # Positive controls: the clean dates match, and the same gap as a NaN in
    # float days is refused by name.
    assert cc.match_negatives(POS_DATES, NEG_IDS, NEG_DATES).matched_ids == ["b", "a"]
    days = _days(NEG_DATES)
    days[3, 0] = np.nan
    with pytest.raises(ValueError) as nan_refusal:
        cc.match_negatives(_days(POS_DATES), NEG_IDS, days)
    assert str(nan_refusal.value) == _MISSING
    # Today: MatchResult(matched_ids=['b', 'a'], complete, selective), the NaT
    # pool member silently read as a date 2**63 days before the epoch.
    with pytest.raises(ValueError, match="^neg_vecs has NaN"):
        cc.match_negatives(POS_DATES, NEG_IDS, _with_missing(NEG_DATES, 3))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="propensity_logit blames a missing (NaT) date on separation, not on the gap",
)
def test_propensity_logit_refuses_a_missing_date_by_name():
    pos_logit, neg_logit = cc.propensity_logit(POS_DATES, NEG_DATES)
    assert pos_logit.shape == (2,) and neg_logit.shape == (4,)
    days = _days(NEG_DATES)
    days[3, 0] = np.nan
    with pytest.raises(ValueError) as nan_refusal:
        cc.propensity_logit(_days(POS_DATES), days)
    assert str(nan_refusal.value) == _MISSING
    # Today: "the propensity model did not converge: the confounds separate
    # positives from negatives (almost) perfectly ..." -- a finding about the
    # data that the data does not support.
    with pytest.raises(ValueError, match="^neg_vecs has NaN"):
        cc.propensity_logit(POS_DATES, _with_missing(NEG_DATES, 3))


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="standardized_mean_differences reads a NaT duration as -9.2e18 and returns a finite SMD",
)
def test_smd_with_a_missing_duration_is_not_a_finite_number():
    pos = np.array([1, 2], dtype="m8[s]")
    # Positive controls: no gap gives the hand-computed -1/sqrt(5); the same
    # gap as a float NaN gives NaN, which no caller mistakes for a measurement.
    clean = cc.standardized_mean_differences(pos, np.array([1, 3], dtype="m8[s]"))
    assert clean == pytest.approx([-1 / np.sqrt(5)], rel=1e-12)
    assert np.isnan(cc.standardized_mean_differences([1.0, 2.0], [1.0, np.nan, 3.0])[0])
    # Today: [0.816496580927726] (= sqrt(2/3)), finite and of the opposite
    # sign to the clean answer.
    with_gap = cc.standardized_mean_differences(pos, np.array([1, "NaT", 3], dtype="m8[s]"))
    assert np.isnan(with_gap[0]), with_gap


def _dated_frame(when) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": [f"s{i}" for i in range(10)],
            "label": [1, 1, 1, 0, 0, 0, 0, 0, 0, 0],
            "when": when,
        }
    )


_WHEN = pd.to_datetime(
    [
        "2020-01-10", "2020-03-10", "2020-06-10",  # positives
        "2020-01-12", "2020-03-08", "2020-06-15",  # their near negatives
        "2020-09-01", "2020-10-01", "2020-11-01", "2020-12-01",
    ]
)  # fmt: skip
_PROBS = dict(zip([f"s{i}" for i in range(10)], [0.9, 0.7, 0.8, 0.6, 0.2, 0.3, 0.1, 0.4, 0.2, 0.1]))


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="evaluate_confound runs on a frame whose date column holds NaT, matching it as a date",
)
def test_evaluate_confound_refuses_a_frame_with_a_missing_collection_date():
    kwargs = {"max_smd": None, "bootstrap_n": 200}
    clean = cc.evaluate_confound(_dated_frame(_WHEN), _PROBS, ["when"], 0.8, **kwargs)
    assert clean.match_complete and clean.n_matched_negatives == 3
    days = pd.Series((_WHEN - pd.Timestamp("1970-01-01")).days, dtype=float)
    days[9] = np.nan
    with pytest.raises(ValueError) as nan_refusal:
        cc.evaluate_confound(_dated_frame(days), _PROBS, ["when"], 0.8, **kwargs)
    assert str(nan_refusal.value) == _MISSING
    gap = pd.Series(_WHEN)
    gap[9] = pd.NaT
    # Today: a ConfoundResult whose balance.smd_before was computed with s9
    # dated 2**63 of the column's units (us on pandas 3, ns on 2) before the epoch.
    with pytest.raises(ValueError, match="^neg_vecs has NaN"):
        cc.evaluate_confound(_dated_frame(gap), _PROBS, ["when"], 0.8, **kwargs)


def _incremental_data():
    """Confound = a timestamp 5 days later for positives; feature = noise + label."""
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(40, int), np.zeros(40, int)]
    start = np.datetime64("2020-01-01T00:00:00", "s")

    def stamps():
        offset = rng.integers(0, 86400 * 30, len(y)) + y * 86400 * 5
        return (start + offset.astype("m8[s]")).reshape(-1, 1)

    x_train, x_test = stamps(), stamps()
    f_train, f_test = rng.normal(size=len(y)) + y, rng.normal(size=len(y)) + y
    return x_train, x_test, f_train, f_test, y, y.copy()


@pytest.mark.xfail(
    strict=True,
    raises=DID_NOT_RAISE,
    reason="incremental_validity casts NaT to -9.2e18, which scikit-learn accepts as a value",
)
def test_incremental_validity_refuses_a_missing_date_in_the_confounds():
    x_train, x_test, f_train, f_test, y_train, y_test = _incremental_data()
    clean = cc.incremental_validity(x_train, x_test, f_train, f_test, y_train, y_test, n=200)
    assert clean.verdict == cc.ADDS
    as_float = x_test.astype(float)
    as_float[3, 0] = np.nan
    # Refused by incremental_validity by name; scikit-learn's own "Input X
    # contains NaN" named no argument, and assume_finite=True turned it off.
    with pytest.raises(ValueError, match="^X_test_confounds has NaN"):
        cc.incremental_validity(
            x_train.astype(float), as_float, f_train, f_test, y_train, y_test, n=200
        )
    gap = x_test.copy()
    gap[3, 0] = np.datetime64("NaT", "s")
    # Today: DeltaResult(verdict='adds-signal'), row 3 scored as a timestamp
    # 2**63 seconds (~292 billion years) before the epoch.
    with pytest.raises(ValueError):
        cc.incremental_validity(x_train, gap, f_train, f_test, y_train, y_test, n=200)


# --------------------------------------------------------------------------
# Mixed resolutions: the unit is dropped by the float cast
# --------------------------------------------------------------------------


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="match_negatives casts each group's dates in its own unit, so days vs seconds mismatch",
)
def test_match_negatives_matches_dates_given_at_two_resolutions_as_dates():
    # Positive control: both groups in days, or both in seconds, match a/b.
    assert cc.match_negatives(POS_DATES, NEG_IDS, NEG_DATES).matched_ids == ["b", "a"]
    seconds = NEG_DATES.astype("M8[s]")
    assert np.array_equal(seconds, NEG_DATES)  # numpy: the same instants
    assert cc.match_negatives(POS_DATES.astype("M8[s]"), NEG_IDS, seconds).matched_ids == [
        "b",
        "a",
    ]
    # Today: ['b', 'c'] -- the June positive is paired with 1 March, at a
    # reported distance of 2.11 standard deviations, because its 18423 days
    # were compared with 1.58e9 seconds.
    mixed = cc.match_negatives(POS_DATES, NEG_IDS, seconds)
    assert mixed.matched_ids == ["b", "a"]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="standardized_mean_differences compares minutes with seconds as bare numbers",
)
def test_smd_of_equal_durations_in_different_units_is_zero():
    minutes = np.array([1, 2, 4], dtype="m8[m]")
    seconds = np.array([60, 120, 240], dtype="m8[s]")
    assert np.array_equal(minutes, seconds)  # numpy: the same durations
    assert cc.standardized_mean_differences(minutes, minutes.astype("m8[s]").astype("m8[m]")) == [
        0.0
    ]
    # Positive control that the test can see a real difference.
    assert cc.standardized_mean_differences(minutes, minutes + np.timedelta64(1, "m"))[0] < 0
    # Today: [-2.1239478122091993].
    assert cc.standardized_mean_differences(minutes, seconds) == [0.0]


@pytest.mark.xfail(
    strict=True,
    raises=AssertionError,
    reason="incremental_validity fits on seconds and scores millisecond timestamps 1000x off",
)
def test_incremental_validity_scores_test_dates_at_another_resolution_as_dates():
    x_train, x_test, f_train, f_test, y_train, y_test = _incremental_data()
    same = cc.incremental_validity(x_train, x_test, f_train, f_test, y_train, y_test, n=200)
    assert same.verdict == cc.ADDS and same.auroc_base > 0.6
    ms = x_test.astype("M8[ms]")
    assert np.array_equal(ms, x_test)  # numpy: the same instants
    # Today: auroc_base=0.5, auroc_augmented=0.5, verdict 'no-added-signal' --
    # every test timestamp sits 1000x beyond the training range, so both
    # models predict one class.
    mixed = cc.incremental_validity(x_train, ms, f_train, f_test, y_train, y_test, n=200)
    assert mixed == same


# --------------------------------------------------------------------------
# Time zones and DST
# --------------------------------------------------------------------------


def _spring_forward_frame(tz) -> pd.DataFrame:
    """One positive at 01:30 EST on 14 Mar 2021, the night clocks went 02:00 -> 03:00.

    "near" is 03:20 EDT, 50 minutes LATER in elapsed time but 110 on the
    wall clock; "wall" is 00:20 EST, 70 minutes earlier on both. Matching on
    instants picks "near"; matching on wall-clock readings picks "wall".
    """
    when = pd.to_datetime(
        ["2021-03-14 01:30", "2021-03-14 03:20", "2021-03-14 00:20", "2021-03-20 12:00"]
    ).tz_localize(NY)
    frame = pd.DataFrame({"id": ["p", "near", "wall", "far"], "label": [1, 0, 0, 0], "when": when})
    if tz == "utc-naive":
        frame["when"] = frame["when"].dt.tz_convert("UTC").dt.tz_localize(None)
    elif tz == "wall-naive":
        frame["when"] = frame["when"].dt.tz_localize(None)
    return frame


def _match_frame(frame: pd.DataFrame):
    # As evaluate_confound feeds match_negatives (battery.py:112-116).
    pos, neg = frame[frame.label == 1], frame[frame.label == 0]
    return cc.match_negatives(
        pos[["when"]].to_numpy(), neg["id"].tolist(), neg[["when"]].to_numpy()
    )


@needs_tz
@pytest.mark.xfail(
    strict=True,
    raises=TypeError,
    reason="a tz-aware date column leaks float()'s TypeError; the same instants naive are matched",
)
def test_a_time_zone_aware_date_confound_is_matched_on_its_instants():
    # Positive controls: the instants as naive UTC match "near"; the wall-clock
    # readings match "wall", so the expectation below tells the two apart.
    assert _match_frame(_spring_forward_frame("utc-naive")).matched_ids == ["near"]
    assert _match_frame(_spring_forward_frame("wall-naive")).matched_ids == ["wall"]
    # Today: TypeError: float() argument must be a string or a real number,
    # not 'Timestamp' -- from numpy's cast, naming neither the argument nor
    # the function.
    assert _match_frame(_spring_forward_frame("aware")).matched_ids == ["near"]


_IDENTICAL = (
    "ablation: the ablated input is identical to the real input, so the ablation did "
    "nothing. Every downstream comparison would report the model as surviving it -- the "
    "strongest possible result, obtained by doing nothing."
)


@needs_tz
def test_an_ablation_that_only_changed_the_time_zone_changed_nothing():
    instants = pd.Series(pd.to_datetime(["2021-03-14 06:30Z", "2021-11-07 05:30Z"]))
    in_new_york = instants.dt.tz_convert(NY)  # 01:30 EST, and 01:30 EDT in the fold
    with pytest.raises(ValueError) as refusal:
        cc.assert_ablation_changed_input(instants, in_new_york)
    assert str(refusal.value) == _IDENTICAL
    # Positive control: the same zone change plus one real hour is a change.
    assert cc.assert_ablation_changed_input(instants, in_new_york + pd.Timedelta(hours=1)) is None


@needs_tz
def test_pandas_tells_the_two_readings_of_the_dst_fold_apart():
    """01:30 EDT and 01:30 EST on 7 Nov 2021 are an hour apart; pandas compares instants."""
    first = dt.datetime(2021, 11, 7, 1, 30, tzinfo=NY, fold=0)
    second = (first.astimezone(dt.timezone.utc) + dt.timedelta(hours=1)).astimezone(NY)
    assert (second.hour, second.minute, second.fold) == (1, 30, 1)
    assert second.timestamp() - first.timestamp() == 3600.0
    assert cc.assert_ablation_changed_input(pd.Series([first]), pd.Series([second])) is None
    with pytest.raises(ValueError) as refusal:
        cc.assert_ablation_changed_input(pd.Series([first]), pd.Series([first]))
    assert str(refusal.value) == _IDENTICAL


@needs_tz
@pytest.mark.xfail(
    strict=True,
    raises=ValueError,
    reason="assert_ablation_changed_input refuses an hour-shift across the DST fold as identical",
)
def test_an_ablation_across_the_dst_fold_changed_its_input():
    """Python compares same-zone datetimes on the wall clock and ignores `fold` (PEP 495).

    So datetime objects in an object array -- `np.array(list_of_datetimes)`
    -- that were each moved one real hour, from the first 01:xx to the second,
    compare equal, and a working ablation is refused as one that did nothing.
    Minor: it needs every element inside the ambiguous hour, and it errs by
    refusing, not by passing a broken ablation.
    """
    real = [dt.datetime(2021, 11, 7, 1, m, tzinfo=NY, fold=0) for m in (5, 30, 55)]
    shifted = [(t.astimezone(dt.timezone.utc) + dt.timedelta(hours=1)).astimezone(NY) for t in real]
    assert [t.timestamp() - r.timestamp() for r, t in zip(real, shifted)] == [3600.0] * 3
    # Positive controls: the guard refuses the truly identical array and
    # accepts a wall-clock shift that is visible outside the fold.
    with pytest.raises(ValueError) as refusal:
        cc.assert_ablation_changed_input(np.array(real), np.array(real))
    assert str(refusal.value) == _IDENTICAL
    later = [t + dt.timedelta(hours=2) for t in real]
    assert cc.assert_ablation_changed_input(np.array(real), np.array(later)) is None
    # Today: ValueError(_IDENTICAL).
    cc.assert_ablation_changed_input(np.array(real), np.array(shifted))


@pytest.mark.parametrize(
    "real, same, changed",
    [
        pytest.param(
            np.array(["2020-01-01T00:00:00"], "M8[s]"),
            np.array(["2020-01-01T00:00:00.000"], "M8[ms]"),
            np.array(["2020-01-01T00:00:00.500"], "M8[ms]"),
            id="datetime-resolution",
        ),
        pytest.param(
            np.array([60, 90], "m8[s]"),
            np.array([60_000, 90_000], "m8[ms]"),
            np.array([61, 90], "m8[s]"),
            id="timedelta-units",
        ),
        pytest.param(
            np.array(["NaT", "2021-03-14"], "M8[D]"),
            np.array(["NaT", "2021-03-14"], "M8[D]"),
            np.array(["2021-03-14", "NaT"], "M8[D]"),
            id="nat-position",
        ),
    ],
)
def test_ablation_compares_times_by_value_not_by_unit(real, same, changed):
    assert np.array_equal(real, same, equal_nan=True)
    with pytest.raises(ValueError) as refusal:
        cc.assert_ablation_changed_input(real, same)
    assert str(refusal.value) == _IDENTICAL
    assert cc.assert_ablation_changed_input(real, changed) is None


# --------------------------------------------------------------------------
# Locale and encoding: real execution under an ASCII POSIX locale
# --------------------------------------------------------------------------


_CHILD = """
import numpy as np
import confound_controls as cc
from confound_controls.balance import balance_report
balance = balance_report([[0.0], [1.0], [2.0]], [[0.5], [1.5], [2.5], [9.0]],
                         [[0.0], [1.0]], [[0.5], [1.5]], columns=["gc"])
result = cc.ConfoundResult("gc", cc.AurocCI(0.75, 0.6, 0.9), 0.5, cc.PARTIAL, 2, 2,
                           False, True, [2], balance)
print(cc.format_battery({"gc": result}, 0.8))
print(balance.format())
try:
    cc.match_negatives([[0.0]], ["a", "b"], [[1.0], [float("nan")]])
except ValueError as e:
    print(e)
"""


def _run_ascii_posix(code: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LC_", "PYTHON"))}
    env.update(
        LANG="C",
        LC_ALL="POSIX",
        PYTHONCOERCECLOCALE="0",  # keep the C locale; do not coerce to C.UTF-8
        PYTHONUTF8="0",
        PYTHONIOENCODING="ascii:strict",
        PYTHONPATH=str(_REPO),
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        check=False,
        cwd=_REPO,
        env=env,
        timeout=120,
    )


def test_reports_and_refusals_print_under_an_ascii_posix_locale():
    """The printed battery, the balance table and a refusal are pure ASCII.

    Run in a child interpreter whose stdout is strict ASCII: a non-ASCII
    character anywhere in them (a µ, an en dash, a curly quote) would crash
    the caller's print, not just look odd. Compared whole against the same
    text produced in this process, so the child is shown to run the real code.
    """
    # Positive control: the child's stdout really is strict ASCII.
    control = _run_ascii_posix("print('\\u00b5')")
    assert control.returncode != 0 and b"UnicodeEncodeError" in control.stderr

    child = _run_ascii_posix(_CHILD)
    assert child.returncode == 0, child.stderr.decode("ascii", "replace")
    balance = cc.balance_report(
        [[0.0], [1.0], [2.0]],
        [[0.5], [1.5], [2.5], [9.0]],
        [[0.0], [1.0]],
        [[0.5], [1.5]],
        columns=["gc"],
    )
    result = cc.ConfoundResult(
        "gc", cc.AurocCI(0.75, 0.6, 0.9), 0.5, cc.PARTIAL, 2, 2, False, True, [2], balance
    )
    expected = "\n".join(
        [
            cc.format_battery({"gc": result}, 0.8),
            balance.format(),
            _MISSING,
            "",
        ]
    )
    assert child.stdout.decode("ascii") == expected
    assert "AUROC=0.7500 CI[0.6000,0.9000]" in expected  # a '.' decimal, not a ','


# --------------------------------------------------------------------------
# Windows vs POSIX paths as sample ids
# --------------------------------------------------------------------------


def _path_frame(ids) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "id": ids,
            "label": [1, 1, 0, 0, 0, 0, 0, 0],
            "x": [0.0, 1.0, 0.1, 1.1, 3.0, 4.0, 5.0, 6.0],
        }
    )


def test_path_ids_follow_their_own_platform_rules_for_duplicates():
    """Windows paths are case- and separator-insensitive; POSIX paths are not."""
    posix = [PurePosixPath(f"/data/S{i}.fa") for i in range(7)] + [PurePosixPath("/data/s0.fa")]
    probs = dict(zip(posix, [0.9, 0.8, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1]))
    ok = cc.evaluate_confound(_path_frame(posix), probs, ["x"], 0.8, bootstrap_n=50, max_smd=None)
    assert (ok.n_positives, ok.n_matched_negatives, ok.ci.point) == (2, 2, 1.0)

    windows = [PureWindowsPath(f"C:\\data\\S{i}.fa") for i in range(7)]
    windows.append(PureWindowsPath("c:/DATA/s0.FA"))  # the same file as S0 on Windows
    probs = dict(zip(windows, [0.9, 0.8, 0.2, 0.3, 0.1, 0.1, 0.1, 0.1]))
    with pytest.raises(ValueError) as refusal:
        cc.evaluate_confound(_path_frame(windows), probs, ["x"], 0.8, bootstrap_n=50, max_smd=None)
    assert str(refusal.value).startswith(
        "confound: 1 duplicate id(s) in column 'id' (e.g. [PureWindowsPath('c:/DATA/s0.FA')])."
    )
