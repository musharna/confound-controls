"""Paired-delta tests against data with a known answer."""

import dataclasses
import re
import warnings

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from confound_controls import (
    ADDS,
    HARMS,
    NO_EFFECT,
    UNDERPOWERED,
    incremental_validity,
    paired_delta_auroc,
)
from confound_controls.incremental import _fit_predict


def _scores(n=400, seed=0):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    weak = y + rng.normal(0, 1.6, n)
    strong = y + rng.normal(0, 0.4, n)
    return y, weak, strong


def test_a_better_model_reports_adds_signal():
    y, weak, strong = _scores()
    res = paired_delta_auroc(y, weak, strong)
    assert res.verdict == ADDS
    assert res.delta > 0 and res.lo > 0
    assert res.excludes_zero


def test_a_worse_model_reports_harms_not_no_effect():
    # The source collapsed this into "no-added-signal". An augmented model that
    # is reliably WORSE is a finding, not an absence of one.
    y, weak, strong = _scores()
    res = paired_delta_auroc(y, strong, weak)  # augmented is the weak one
    assert res.verdict == HARMS
    assert res.hi < 0


def test_identical_scores_report_no_effect():
    y, weak, _ = _scores()
    res = paired_delta_auroc(y, weak, weak)
    assert res.verdict == NO_EFFECT
    assert res.delta == 0.0
    assert not res.excludes_zero


def test_a_wide_interval_is_underpowered_only_when_opted_in():
    # 20 rows: the delta interval is far too wide to distinguish anything.
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(10, int), np.zeros(10, int)]
    a = y + rng.normal(0, 1.0, 20)
    b = y + rng.normal(0, 1.0, 20)
    default = paired_delta_auroc(y, a, b, n=500)
    assert default.verdict in (NO_EFFECT, ADDS, HARMS)
    wide = paired_delta_auroc(y, a, b, n=500, max_ci_width=0.05)
    assert wide.verdict == UNDERPOWERED


def test_the_delta_is_paired_not_two_independent_intervals():
    """The reason this function exists.

    Two independent intervals on two AUROCs overlap far more often than the
    paired interval on their difference includes zero, because the pair shares
    resampled rows and the common variance cancels. If this ever inverts, the
    implementation has stopped pairing.
    """
    from confound_controls import bootstrap_auroc

    # Tuned so the two independent intervals genuinely overlap -- measured
    # A=[0.632,0.778] B=[0.760,0.874] -- while the paired delta still excludes
    # zero at +0.021. A wider gap would separate the independent intervals too
    # and the test would prove nothing.
    rng = np.random.default_rng(3)
    n = 200
    y = np.r_[np.ones(n // 2, int), np.zeros(n // 2, int)]
    weak = y + rng.normal(0, 1.0, n)
    strong = y + rng.normal(0, 0.85, n)
    ci_a = bootstrap_auroc(y, weak, n=800)
    ci_b = bootstrap_auroc(y, strong, n=800)
    independent_overlap = ci_a.hi >= ci_b.lo and ci_b.hi >= ci_a.lo

    paired = paired_delta_auroc(y, weak, strong, n=800)
    assert independent_overlap, "fixture no longer exercises the distinction"
    assert paired.lo > 0, (
        "the paired delta must resolve a difference the two independent intervals cannot"
    )


def test_degenerate_inputs_raise():
    y, weak, strong = _scores()
    with pytest.raises(ValueError, match="lengths differ"):
        paired_delta_auroc(y, weak[:-1], strong)
    with pytest.raises(ValueError, match="both classes"):
        paired_delta_auroc(np.ones(10), np.arange(10.0), np.arange(10.0))


def test_incremental_validity_detects_a_feature_that_adds_nothing():
    rng = np.random.default_rng(1)
    n = 500
    y_tr = rng.integers(0, 2, n)
    y_te = rng.integers(0, 2, n)
    conf_tr = np.column_stack([y_tr + rng.normal(0, 0.6, n), rng.normal(0, 1, n)])
    conf_te = np.column_stack([y_te + rng.normal(0, 0.6, n), rng.normal(0, 1, n)])
    noise_tr, noise_te = rng.normal(0, 1, n), rng.normal(0, 1, n)

    res = incremental_validity(conf_tr, conf_te, noise_tr, noise_te, y_tr, y_te, n=500)
    assert res.verdict in (NO_EFFECT, HARMS), res

    # Positive control in the same test: a feature that DOES carry the label is
    # detected by the same call, so the null above is not a dead harness.
    good_tr, good_te = y_tr + rng.normal(0, 0.3, n), y_te + rng.normal(0, 0.3, n)
    res2 = incremental_validity(conf_tr, conf_te, good_tr, good_te, y_tr, y_te, n=500)
    assert res2.verdict == ADDS, res2


# --- Exact pins for paired_delta_auroc (#16: 27 surviving mutants) ---------
#
# The tests above check verdicts and signs, which a wrong default, a reseeded
# RNG, a shifted percentile or a dropped result field all still satisfy. These
# pin the exact values. The bootstrap uses np.random.RandomState, whose stream
# numpy guarantees stable across versions, so the pins are exact; floats are
# compared at 1e-12 only to absorb last-bit differences in roc_auc_score.

EXACT = 1e-12


def test_default_call_is_pinned_exactly():
    # Defaults n=2000, seed=42. Every field of the result is pinned: a changed
    # default, an unseeded RNG, a moved percentile or a field set to None fails.
    y, weak, strong = _scores()
    res = paired_delta_auroc(y, weak, strong)
    assert res.auroc_base == pytest.approx(0.70475, abs=EXACT)
    assert res.auroc_augmented == pytest.approx(0.961825, abs=EXACT)
    assert res.delta == pytest.approx(0.257075, abs=EXACT)
    assert res.lo == pytest.approx(0.2042952651883975, abs=EXACT)
    assert res.hi == pytest.approx(0.31330278247950044, abs=EXACT)
    assert res.p_delta_le_0 == 0.0
    assert res.verdict == ADDS
    assert res.n_resamples_used == 2000
    # Determinism: the same call twice is the same result, not merely close.
    assert paired_delta_auroc(y, weak, strong) == res


def _too_few(k, n, n_pos, n_neg):
    return (
        rf"^only {k} of {n} resamples contained both classes; the interval would "
        rf"rest on too few replicates to mean anything \(n_pos={n_pos}, n_neg={n_neg}\)$"
    )


def test_resample_floor_is_a_true_half_of_n_and_inclusive():
    # Two rows, one per class: a resample has both classes with probability
    # 1/2, so the count of usable resamples straddles half of n. With n=9 the
    # bar is 4.5: 5 usable passes, 4 is refused. (Until #16 the bar was
    # `n // 2` = 4, which let 4 of 9 through.)
    y = np.array([1, 0])
    p_base, p_aug = np.array([0.2, 0.8]), np.array([0.8, 0.2])

    # seed 1: 5 usable, the fewest an odd n=9 accepts. Every usable resample
    # is counted, not only those before the first unusable draw.
    ok = paired_delta_auroc(y, p_base, p_aug, n=9, seed=1)
    assert ok.n_resamples_used == 5
    assert ok.auroc_base == 0.0
    assert ok.auroc_augmented == 1.0
    assert (ok.delta, ok.lo, ok.hi) == (1.0, 1.0, 1.0)
    assert ok.p_delta_le_0 == 0.0
    assert ok.verdict == ADDS

    # seed 0: 4 usable, exactly the old floored bar -> now refused.
    with pytest.raises(ValueError, match=_too_few(4, 9, 1, 1)):
        paired_delta_auroc(y, p_base, p_aug, n=9, seed=0)
    # seed 13: 3 usable -> refused, with the counts named.
    with pytest.raises(ValueError, match=_too_few(3, 9, 1, 1)):
        paired_delta_auroc(y, p_base, p_aug, n=9, seed=13)


def test_even_n_accepts_exactly_half_and_refuses_one_fewer():
    y = np.array([1, 0])
    p_base, p_aug = np.array([0.2, 0.8]), np.array([0.8, 0.2])
    # seed 0, n=10: 5 usable, exactly half -> accepted.
    ok = paired_delta_auroc(y, p_base, p_aug, n=10, seed=0)
    assert ok.n_resamples_used == 5
    assert ok.verdict == ADDS
    # seed 3, n=10: 4 usable -> refused.
    with pytest.raises(ValueError, match=_too_few(4, 10, 1, 1)):
        paired_delta_auroc(y, p_base, p_aug, n=10, seed=3)


# Four rows, one positive: under RandomState(seed) the lone n=1 resample misses
# the positive for seed 4 and holds both classes for seed 0.
_Y4 = np.array([1, 0, 0, 0])
_BASE4 = np.array([0.9, 0.1, 0.2, 0.3])
_AUG4 = np.array([0.8, 0.2, 0.1, 0.3])


def test_a_single_unusable_resample_is_a_ValueError_not_an_IndexError():
    # Regression: `len(deltas) < n // 2` floored the bar to 0 at n=1, so a run
    # whose only resample missed a class reached np.percentile([]) and leaked
    # IndexError instead of the "too few replicates" refusal.
    with pytest.raises(ValueError, match=_too_few(0, 1, 1, 3)):
        paired_delta_auroc(_Y4, _BASE4, _AUG4, n=1, seed=4)
    # Positive control: the same rows and n=1 with a usable resample succeed.
    ok = paired_delta_auroc(_Y4, _BASE4, _AUG4, n=1, seed=0)
    assert ok.n_resamples_used == 1
    assert ok.lo == ok.hi


@pytest.mark.parametrize("n", [0, -3])
def test_a_non_positive_resample_count_is_refused(n):
    # Regression: n <= 0 ran zero resamples and leaked IndexError.
    with pytest.raises(ValueError, match=rf"^n must be at least 1 resample, got {n}$"):
        paired_delta_auroc(_Y4, _BASE4, _AUG4, n=n, seed=0)
    # Positive control: the smallest valid n runs.
    assert paired_delta_auroc(_Y4, _BASE4, _AUG4, n=1, seed=0).n_resamples_used == 1


def _not_an_integer_n(value):
    return (
        "^"
        + re.escape(
            f"n must be an integer, got {type(value).__name__} {value!r}; "
            f"positions and counts are not rounded or truncated"
        )
        + "$"
    )


@pytest.mark.parametrize(
    "n", [1.0, 2.5, np.float64(1.0)], ids=["whole", "fractional", "np.float64"]
)
def test_a_non_integer_resample_count_is_refused_by_name(n):
    # Regression (#39): a float n reached range() and leaked Python's own
    # "'float' object cannot be interpreted as an integer", naming nothing.
    with pytest.raises(TypeError, match=_not_an_integer_n(n)):
        paired_delta_auroc(_Y4, _BASE4, _AUG4, n=n, seed=0)
    # Positive control: n=1 as a numpy integer is the same run as a Python 1.
    assert paired_delta_auroc(_Y4, _BASE4, _AUG4, n=np.int64(1), seed=0) == paired_delta_auroc(
        _Y4, _BASE4, _AUG4, n=1, seed=0
    )


def test_too_few_resamples_message_names_the_class_counts():
    # Unequal classes (1 positive, 2 negatives) so a message that counts the
    # wrong class, or the complement, reads differently.
    y = np.array([1, 0, 0])
    p_base, p_aug = np.array([0.2, 0.8, 0.1]), np.array([0.8, 0.2, 0.1])
    msg = (
        "only 1 of 4 resamples contained both classes; the interval would rest "
        "on too few replicates to mean anything (n_pos=1, n_neg=2)"
    )
    with pytest.raises(ValueError) as exc:
        paired_delta_auroc(y, p_base, p_aug, n=4, seed=3)
    assert str(exc.value) == msg

    # Positive control on the same rows: seed 0 keeps 3 of 4, one of which is
    # an exact tie (delta 0), so p_delta_le_0 counts it: 2 of 3, not 1 of 3.
    ok = paired_delta_auroc(y, p_base, p_aug, n=4, seed=0)
    assert ok.n_resamples_used == 3
    assert (ok.auroc_base, ok.auroc_augmented, ok.delta) == (0.5, 1.0, 0.5)
    assert ok.lo == 0.0
    assert ok.hi == pytest.approx(0.95, abs=EXACT)
    assert ok.p_delta_le_0 == pytest.approx(2 / 3, abs=EXACT)
    assert ok.verdict == NO_EFFECT


def test_single_class_message_is_exact_and_two_classes_pass():
    with pytest.raises(ValueError, match=r"^AUROC needs both classes present in y$"):
        paired_delta_auroc(np.ones(10), np.arange(10.0), np.arange(10.0))
    # Positive control: flip one label and the same scores are accepted.
    y = np.r_[np.zeros(1), np.ones(9)]
    res = paired_delta_auroc(y, np.arange(10.0), np.arange(10.0), n=50)
    assert res.verdict == NO_EFFECT
    assert res.delta == 0.0


def test_underpowered_threshold_is_the_interval_width_strictly_exceeded():
    # Straddling interval: lo < 0 < hi, so its width (hi - lo) and hi + lo
    # differ, and a cap set exactly at the width is the > / >= boundary.
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(10, int), np.zeros(10, int)]
    a = y + rng.normal(0, 1.0, 20)
    b = y + rng.normal(0, 1.0, 20)
    base = paired_delta_auroc(y, a, b, n=500)
    assert base.lo == pytest.approx(-0.11954761904761911, abs=EXACT)
    assert base.hi == pytest.approx(0.48421578421578415, abs=EXACT)
    assert base.p_delta_le_0 == pytest.approx(0.168, abs=EXACT)
    assert base.verdict == NO_EFFECT
    width = base.hi - base.lo

    # A cap equal to the width is not exceeded: still NO_EFFECT.
    assert paired_delta_auroc(y, a, b, n=500, max_ci_width=width).verdict == NO_EFFECT
    # One ulp under the width is exceeded: UNDERPOWERED. hi + lo (~0.365) is
    # far below this cap, so reading the sum instead of the width would miss it.
    just_under = float(np.nextafter(width, 0.0))
    assert paired_delta_auroc(y, a, b, n=500, max_ci_width=just_under).verdict == UNDERPOWERED


# --- Exact pins for incremental_validity (#16: 28 surviving mutants) -------
#
# incremental_validity is glue: cast the inputs to float, check row counts,
# fit a confound-only and a confound+feature model, and hand both models'
# test-set predictions to paired_delta_auroc. Its survivors were all wiring no
# test looked at: the defaults, the float cast, which shape each error message
# names, and whether seed, n and max_ci_width reach the bootstrap.
#
# Each result is compared exactly, field by field, with paired_delta_auroc run
# on the two models' predictions rebuilt from _fit_predict. That holds on any
# scikit-learn or SciPy. A literal AUROC holds only while L-BFGS-B's last
# digits do: they agree today on the three locked CI stacks, but Dependabot
# moves them weekly and tests.yml installs unlocked. Literals are pinned only
# where no model is involved: resample counts, messages, and verdicts at a cap
# taken from the same run.


def _iv_data(seed, n_train=200, n_test=200):
    """Two confounds that carry the label, and a feature that carries none.

    RandomState, not default_rng: its stream is frozen (NEP 19), so the
    fixture properties these tests rely on hold on every numpy.
    """
    rng = np.random.RandomState(seed)
    y_tr = np.r_[np.ones(n_train // 2, int), np.zeros(n_train - n_train // 2, int)]
    y_te = np.r_[np.ones(n_test // 2, int), np.zeros(n_test - n_test // 2, int)]

    def confounds(y):
        return np.column_stack([y + rng.normal(0, 1, len(y)), 0.5 * y + rng.normal(0, 1, len(y))])

    conf_tr, conf_te = confounds(y_tr), confounds(y_te)
    return conf_tr, conf_te, rng.normal(0, 1, n_train), rng.normal(0, 1, n_test), y_tr, y_te


def _iv_reference(conf_tr, conf_te, f_tr, f_te, y_tr, y_te, **kwargs):
    """incremental_validity rebuilt from its parts: what it must equal exactly."""
    p_base = _fit_predict(conf_tr, y_tr, conf_te)
    p_aug = _fit_predict(np.column_stack([conf_tr, f_tr]), y_tr, np.column_stack([conf_te, f_te]))
    return paired_delta_auroc(y_te, p_base, p_aug, **kwargs)


def test_incremental_validity_defaults_are_seed_42_and_2000_resamples():
    data = _iv_data(seed=0)
    res = incremental_validity(*data)
    assert res.n_resamples_used == 2000
    assert res == _iv_reference(*data, n=2000, seed=42, max_ci_width=None)


def test_incremental_validity_passes_seed_n_and_max_ci_width_to_the_bootstrap():
    data = _iv_data(seed=1)
    res = incremental_validity(*data, seed=7, n=300)
    assert res.n_resamples_used == 300
    assert res == _iv_reference(*data, n=300, seed=7)
    # The feature is noise and the interval straddles zero, so the cap below
    # is what decides between NO_EFFECT and UNDERPOWERED.
    assert res.lo < 0 < res.hi
    assert res.verdict == NO_EFFECT

    # The cap arrives unchanged: the interval's own width is not exceeded, one
    # ulp under it is, and the verdict is the only field that moves.
    width = res.hi - res.lo
    assert incremental_validity(*data, seed=7, n=300, max_ci_width=width) == res
    just_under = float(np.nextafter(width, 0.0))
    capped = incremental_validity(*data, seed=7, n=300, max_ci_width=just_under)
    assert capped == dataclasses.replace(res, verdict=UNDERPOWERED)


def test_incremental_validity_computes_in_float64_whatever_the_input_dtype():
    # float16 inputs give exactly the result for the same numbers held as
    # float64. Without the up-front cast, StandardScaler keeps float16 and
    # rounds the scaled confounds -- the training rows or the test rows -- and
    # on 3000 test rows that reorders enough pairs to move auroc_base.
    conf_tr, conf_te, f_tr, f_te, y_tr, y_te = _iv_data(seed=4, n_test=3000)
    half = [a.astype(np.float16) for a in (conf_tr, conf_te, f_tr, f_te)]
    res = incremental_validity(*half, y_tr, y_te, n=20)
    assert res.n_resamples_used == 20
    full = [a.astype(np.float64) for a in half]
    assert res == _iv_reference(*full, y_tr, y_te, n=20, seed=42)


def test_incremental_validity_rejects_mismatched_row_counts():
    # Full messages, train side and test side: each names both ROW counts.
    # The confounds have 2 columns and the feature 1, so a message built from
    # a column count reads differently.
    conf_tr, conf_te, f_tr, f_te, y_tr, y_te = _iv_data(seed=3, n_train=50, n_test=40)
    with pytest.raises(ValueError, match=r"^train rows differ: confounds=50, feature=49$"):
        incremental_validity(conf_tr, conf_te, f_tr[:-1], f_te, y_tr, y_te)
    with pytest.raises(ValueError, match=r"^test rows differ: confounds=40, feature=41$"):
        incremental_validity(conf_tr, conf_te, f_tr, np.r_[f_te, 0.0], y_tr, y_te)

    # Positive control: the same arrays with their rows aligned are accepted.
    ok = incremental_validity(conf_tr, conf_te, f_tr, f_te, y_tr, y_te, n=50)
    assert ok.n_resamples_used == 50
    assert ok == _iv_reference(conf_tr, conf_te, f_tr, f_te, y_tr, y_te, n=50, seed=42)


_IV_ARRAYS = ("X_train_confounds", "X_test_confounds", "feature_train", "feature_test")


@pytest.mark.parametrize("position", range(4), ids=_IV_ARRAYS)
def test_complex_input_is_refused_not_cast_to_its_real_part(position):
    # Regression (#16): np.asarray(..., dtype=float) kept only the real part of
    # complex input, with nothing but a numpy ComplexWarning, so the verdict
    # described numbers the caller never passed. scikit-learn -- and so
    # paired_delta_auroc -- refuses complex data; so does this, by name.
    data = list(_iv_data(seed=5))
    # Positive control: the same values, real, are accepted.
    ok = incremental_validity(*data, n=50)
    assert ok == _iv_reference(*data, n=50, seed=42)

    data[position] = data[position] + 1j
    name = _IV_ARRAYS[position]
    msg = rf"^{name} is complex; casting it to float would drop the imaginary part$"
    with pytest.raises(ValueError, match=msg):
        incremental_validity(*data, n=50)


def _object_of(values, cell):
    """`values` as an OBJECT array of cell(value): numpy keeps each cell as given."""
    out = np.empty(np.shape(values), dtype=object)
    for index, value in np.ndenumerate(values):
        out[index] = cell(value)
    return out


@pytest.mark.parametrize(
    "cell",
    [np.complex128, complex, np.array],
    ids=["numpy-scalars", "python-numbers", "0-d-arrays"],
)
@pytest.mark.parametrize("position", range(4), ids=_IV_ARRAYS)
def test_complex_cells_of_an_object_array_are_refused_too(position, cell):
    # Regression (fail-loud audit): the check above asked np.iscomplexobj,
    # which reads only the dtype, so numpy complex scalars or 0-d arrays in an
    # object array were fitted on their real parts with only a ComplexWarning;
    # Python's complex leaked the cast's bare TypeError.
    data = list(_iv_data(seed=5))
    real_cell = np.float64 if cell is np.complex128 else (float if cell is complex else np.array)
    # Positive control: real cells in an object array are accepted, as floats.
    as_object = list(data)
    as_object[position] = _object_of(data[position], real_cell)
    assert as_object[position].dtype == object  # the input this test is about
    assert incremental_validity(*as_object, n=50) == _iv_reference(*data, n=50, seed=42)

    as_object[position] = _object_of(data[position] + 1j, cell)
    assert as_object[position].dtype == object  # the dtype still shows nothing
    name = _IV_ARRAYS[position]
    msg = rf"^{name} is complex; casting it to float would drop the imaginary part$"
    with pytest.raises(ValueError, match=msg):
        incremental_validity(*as_object, n=50)


def test_a_nan_max_ci_width_is_refused_not_ignored():
    # Regression (fail-loud audit): `(hi - lo) > nan` is False, so a NaN cap
    # reported NO_EFFECT for an interval of any width, as if it were off.
    # The straddling interval of the boundary test above, about 0.6 wide.
    rng = np.random.default_rng(3)
    y = np.r_[np.ones(10, int), np.zeros(10, int)]
    a = y + rng.normal(0, 1.0, 20)
    b = y + rng.normal(0, 1.0, 20)
    # Positive control: a real cap on this wide interval reports UNDERPOWERED.
    assert paired_delta_auroc(y, a, b, n=200).verdict == NO_EFFECT
    assert paired_delta_auroc(y, a, b, n=200, max_ci_width=0.05).verdict == UNDERPOWERED
    message = (
        "max_ci_width is NaN; every comparison with NaN is False, so it would "
        "decide every result the same way without saying so"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        paired_delta_auroc(y, a, b, n=200, max_ci_width=np.nan)
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        incremental_validity(*_iv_data(seed=5), n=50, max_ci_width=np.nan)


# --- Exact pins for _fit_predict (#16: 7 surviving mutants) ----------------
#
# _fit_predict standardises the training confounds, fits a class-balanced
# logistic regression (lbfgs, at most 2000 iterations) and returns P(y=1) for
# each test row. The suite above fits it 40 times: no fit needs more than 9
# lbfgs iterations, every training set but one has exactly as many positives
# as negatives -- where balanced weights are all 1 -- and the exception only
# checks verdicts. The exact pins above compare _fit_predict with itself. So
# class_weight, max_iter and the seed could each be dropped with no test
# failing. Each test below uses an input on which one of them shows.


def test_fit_predict_weights_both_classes_equally():
    # A confound that is constant in the training rows carries no
    # information: its coefficient stays 0 and only the intercept is fitted.
    # Balanced weights give each class half the total weight, which puts that
    # intercept at exactly 0, lbfgs's starting point, so every test row -- at
    # the training value or far from it -- gets exactly 0.5. Unweighted, the
    # fit would return the share of positives, to lbfgs's tolerance: about
    # 0.25 for 2:6 and 0.75 for 6:2.
    X_test = np.array([[-50.0], [0.0], [3.0], [1e6]])
    for n_pos, n_neg in ((2, 6), (6, 2)):
        y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
        p = _fit_predict(np.full((n_pos + n_neg, 1), 3.0), y, X_test)
        assert p.tolist() == [0.5, 0.5, 0.5, 0.5]


def test_fit_predict_passes_its_seed_to_logistic_regression():
    # lbfgs draws no random numbers, so every valid seed gives the same
    # predictions bit for bit, and which seed is the default cannot be
    # observed. The seed still reaches LogisticRegression, whose parameter
    # check refuses an invalid one instead of letting it be ignored.
    rng = np.random.RandomState(0)
    y = np.r_[np.ones(30, int), np.zeros(60, int)]
    X_train = np.column_stack([y + rng.normal(0, 1, 90), rng.normal(0, 1, 90)])
    X_test = rng.normal(0, 1, (10, 2))

    # Positive control: valid seeds are accepted, and agree exactly.
    p = _fit_predict(X_train, y, X_test)
    for seed in (0, 7, 2**32 - 1):
        assert np.array_equal(_fit_predict(X_train, y, X_test, seed=seed), p)

    msg = r"^The 'random_state' parameter of LogisticRegression must be .*\. Got -1 instead\.$"
    with pytest.raises(ValueError, match=msg):
        _fit_predict(X_train, y, X_test, seed=-1)


def test_fit_predict_runs_lbfgs_to_convergence_past_the_default_100_iterations():
    # 200 columns, each the one before plus one more random step, and a label
    # along the walk's roughest (alternating-sign) direction. Even
    # standardised, the columns are so collinear that lbfgs needs about 200
    # iterations (214 on each locked CI stack): more than scikit-learn's
    # default max_iter=100, which stops short with a ConvergenceWarning.
    rng = np.random.RandomState(0)
    steps = rng.normal(0, 1, (1000, 200))
    X = np.cumsum(steps, axis=1)
    z = steps @ np.tile([-1.0, 1.0], 100)
    y = (rng.rand(1000) < 1 / (1 + np.exp(-8 * z / z.std()))).astype(int)

    # The same model with no iteration cap: where lbfgs stops on its own.
    scaler = StandardScaler().fit(X)
    uncapped = LogisticRegression(class_weight="balanced", max_iter=10**6)
    uncapped.fit(scaler.transform(X), y)
    assert 100 < uncapped.n_iter_[0] <= 2000, "fixture must need 101 to 2000 lbfgs iterations"

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        p = _fit_predict(X, y, X)
    assert np.array_equal(p, uncapped.predict_proba(scaler.transform(X))[:, 1])


# --- Edge inputs found in the incremental.py correctness review -------------


@pytest.mark.parametrize("position", range(4), ids=_IV_ARRAYS)
@pytest.mark.parametrize(
    "make_complex",
    [np.complex128, complex],
    ids=["numpy-complex-scalar", "python-complex"],
)
def test_complex_values_in_an_object_array_are_refused_not_cast(position, make_complex):
    # Regression: the guard asked np.iscomplexobj of the array, which looks at
    # the dtype only. An object array -- a DataFrame with a bool column and an
    # object one, say, through .to_numpy() -- holding numpy complex scalars
    # passed it, and the float cast kept each real part with nothing but a
    # ComplexWarning: an imaginary part that carried the label perfectly went
    # unseen. Python complex scalars leaked float()'s own TypeError instead.
    # propensity_logit and balance_report already look at each cell (#16).
    data = list(_iv_data(seed=5))
    y_tr, y_te = data[4], data[5]
    labels = y_tr if position in (0, 2) else y_te

    # Positive control: the same real values, held in an object array, are
    # accepted and analysed exactly as the float array is.
    real = np.asarray(data[position], dtype=object)
    as_object = data.copy()
    as_object[position] = real
    ok = incremental_validity(*as_object, n=50)
    assert ok == _iv_reference(*data, n=50, seed=42)

    # The imaginary part is the label itself; the real part is unchanged.
    flat = data[position].reshape(len(labels), -1)
    cells = [[make_complex(v, 5.0 * lab) for v in row] for row, lab in zip(flat, labels)]
    bad = np.empty(flat.shape, dtype=object)
    bad[...] = cells
    data[position] = bad.reshape(data[position].shape)
    name = _IV_ARRAYS[position]
    msg = rf"^{name} is complex; casting it to float would drop the imaginary part$"
    with pytest.raises(ValueError, match=msg):
        incremental_validity(*data, n=50)


# Three rows: one positive, two negatives, under each spelling of the labels.
# roc_auc_score takes the larger of the two labels as the positive class.
_LABEL_SPELLINGS = {
    "0/1": np.array([1, 0, 0]),
    "-1/1": np.array([1, -1, -1]),
    "1/2": np.array([2, 1, 1]),
    "bool": np.array([True, False, False]),
    "str": np.array(["pos", "neg", "neg"]),
}


@pytest.mark.parametrize("spelling", list(_LABEL_SPELLINGS), ids=list(_LABEL_SPELLINGS))
def test_too_few_resamples_message_counts_the_classes_auroc_uses(spelling):
    # Regression: the message counted `y == 1` and `y == 0`, so labels spelled
    # any other way were miscounted: -1/1 read n_neg=0, 1/2 read n_pos=2 (the
    # negatives) and n_neg=0, and string labels read n_pos=0, n_neg=0 -- a
    # refusal that blamed an absent class on data holding both.
    y = _LABEL_SPELLINGS[spelling]
    p_base, p_aug = np.array([0.2, 0.8, 0.1]), np.array([0.8, 0.2, 0.1])
    with pytest.raises(ValueError, match=_too_few(1, 4, 1, 2)):
        paired_delta_auroc(y, p_base, p_aug, n=4, seed=3)
    # Positive control: every spelling gives the 0/1 result exactly.
    reference = paired_delta_auroc(_LABEL_SPELLINGS["0/1"], p_base, p_aug, n=4, seed=0)
    assert paired_delta_auroc(y, p_base, p_aug, n=4, seed=0) == reference


def test_more_than_two_classes_is_refused_by_name():
    # Regression: a three-class y passed the "both classes" check and reached
    # roc_auc_score, whose refusal -- "multi_class must be in ('ovo', 'ovr')"
    # -- names an argument paired_delta_auroc does not have.
    y, weak, strong = _scores(n=40)
    y3 = y.copy()
    y3[0] = 2
    msg = r"^AUROC needs a binary y; got 3 classes: \[0, 1, 2\]$"
    with pytest.raises(ValueError, match=msg):
        paired_delta_auroc(y3, weak, strong, n=20)
    # A y of scores rather than labels lists the first five values, not all.
    msg = r"^AUROC needs a binary y; got 40 classes: \[0, 1, 2, 3, 4\] \.\.\.$"
    with pytest.raises(ValueError, match=msg):
        paired_delta_auroc(np.arange(40), weak, strong, n=20)
    # Positive control: the same scores with two classes are accepted.
    assert paired_delta_auroc(y, weak, strong, n=20).n_resamples_used == 20


@pytest.mark.parametrize("side", ["feature_train", "feature_test"])
def test_a_multi_column_feature_is_refused_by_its_shape(side):
    # Regression: the feature was flattened with reshape(-1, 1), so a
    # (rows, 2) feature became 2*rows rows and was refused as "train rows
    # differ: confounds=50, feature=100" -- a row count the caller's array
    # does not have. It is one feature: one value per row.
    conf_tr, conf_te, f_tr, f_te, y_tr, y_te = _iv_data(seed=6, n_train=50, n_test=40)
    feats = {"feature_train": f_tr, "feature_test": f_te}
    two = np.column_stack([feats[side], feats[side]])
    bad = dict(feats, **{side: two})
    msg = (
        rf"^{side} must hold one value per row \(a 1-D array, a single column or "
        rf"a single row\); got shape \({len(feats[side])}, 2\)$"
    )
    with pytest.raises(ValueError, match=msg):
        incremental_validity(
            conf_tr, conf_te, bad["feature_train"], bad["feature_test"], y_tr, y_te
        )

    # Positive control: the feature as a 1-D array, a column or a row is the
    # same analysis, exactly.
    reference = _iv_reference(conf_tr, conf_te, f_tr, f_te, y_tr, y_te, n=40, seed=42)
    for shape in ((-1,), (-1, 1), (1, -1)):
        shaped = dict(feats, **{side: feats[side].reshape(shape)})
        res = incremental_validity(
            conf_tr, conf_te, shaped["feature_train"], shaped["feature_test"], y_tr, y_te, n=40
        )
        assert res == reference


# --- Table-driven properties ------------------------------------------------
#
# Hypothesis is not a locked dependency (tests/test_properties.py is skipped
# without it), so the module's invariants are checked over a fixed table of
# generated cases instead: few rows and many ties, so the resample floor, tied
# scores and exact zeros are all reached, and both outcomes -- a result, or the
# "too few replicates" refusal -- occur in the table (asserted below).

_PROPERTY_SEEDS = range(24)
_RESAMPLES = 20


def _property_case(seed):
    """Labels and two tied, correlated score vectors; sizes from 2 to 30 rows."""
    rng = np.random.RandomState(1000 + seed)
    # A quarter of the table has 2 to 4 rows, where a resample often misses a
    # class and the replicate floor is reached.
    rows = int(rng.randint(2, 5)) if seed % 4 == 0 else int(rng.randint(5, 31))
    n_pos = int(rng.randint(1, rows))
    y = np.r_[np.ones(n_pos, int), np.zeros(rows - n_pos, int)]
    rng.shuffle(y)
    base = np.round(y * rng.uniform(0, 2) + rng.normal(0, 1, rows), int(rng.randint(0, 3)))
    aug = np.round(base + y * rng.uniform(-1, 1) + rng.normal(0, 0.5, rows), 1)
    cap = [None, 0.0, 0.1, 0.5, np.inf][seed % 5]
    return y, base, aug, int(rng.randint(0, 2**31 - 1)), cap


def _delta_or_refusal(y, base, aug, **kwargs):
    try:
        return paired_delta_auroc(y, base, aug, **kwargs)
    except ValueError as exc:
        # The only refusal a two-class y can reach is the replicate floor, and
        # its counts are the classes that are present.
        n_neg, n_pos = np.unique(y, return_counts=True)[1]
        assert str(exc).endswith(f"(n_pos={n_pos}, n_neg={n_neg})"), exc
        assert str(exc).startswith("only "), exc
        return None


def test_the_property_table_reaches_both_outcomes():
    # Positive control for the table itself: a table that only ever refused,
    # or never did, would leave one branch of every property below untested.
    outcomes = set()
    for seed in _PROPERTY_SEEDS:
        y, base, aug, rs, cap = _property_case(seed)
        res = _delta_or_refusal(y, base, aug, n=_RESAMPLES, seed=rs, max_ci_width=cap)
        outcomes.add("refused" if res is None else res.verdict)
    assert {"refused", ADDS, NO_EFFECT, UNDERPOWERED} <= outcomes, outcomes


@pytest.mark.parametrize("seed", _PROPERTY_SEEDS)
def test_paired_delta_properties(seed):
    y, base, aug, rs, cap = _property_case(seed)
    kwargs = {"n": _RESAMPLES, "seed": rs, "max_ci_width": cap}
    res = _delta_or_refusal(y, base, aug, **kwargs)
    if res is None:
        return

    # An ordered interval of AUROC differences, from at least half the draws.
    assert -1.0 <= res.lo <= res.hi <= 1.0
    assert 0.0 <= res.auroc_base <= 1.0 and 0.0 <= res.auroc_augmented <= 1.0
    assert res.delta == res.auroc_augmented - res.auroc_base
    assert 0.0 <= res.p_delta_le_0 <= 1.0
    assert _RESAMPLES <= 2 * res.n_resamples_used and res.n_resamples_used <= _RESAMPLES

    # The verdict is a function of the interval and the cap, and nothing else.
    if res.lo > 0:
        expected = ADDS
    elif res.hi < 0:
        expected = HARMS
    elif cap is not None and res.hi - res.lo > cap:
        expected = UNDERPOWERED
    else:
        expected = NO_EFFECT
    assert res.verdict == expected
    assert res.excludes_zero == (res.verdict in (ADDS, HARMS))

    # Deterministic: the same call is the same result.
    assert paired_delta_auroc(y, base, aug, **kwargs) == res

    # AUROC reads ranks only: scores replaced by their ranks, ties kept, give
    # the same result exactly.
    from scipy.stats import rankdata

    assert paired_delta_auroc(y, rankdata(base), rankdata(aug), **kwargs) == res

    # The labels' spelling does not matter, only their order.
    for spelled in (2 * y - 1, y + 1, y.astype(bool), np.where(y == 1, "pos", "neg")):
        assert paired_delta_auroc(spelled, base, aug, **kwargs) == res

    # Paired: swapping the models replays the same resamples with every
    # difference negated, so the interval reflects through zero.
    swapped = paired_delta_auroc(y, aug, base, **kwargs)
    assert swapped.n_resamples_used == res.n_resamples_used
    assert (swapped.auroc_base, swapped.auroc_augmented) == (res.auroc_augmented, res.auroc_base)
    assert swapped.delta == pytest.approx(-res.delta, abs=EXACT)
    assert swapped.lo == pytest.approx(-res.hi, abs=EXACT)
    assert swapped.hi == pytest.approx(-res.lo, abs=EXACT)
    # P(d <= 0) + P(d >= 0) = 1 + P(d == 0).
    assert res.p_delta_le_0 + swapped.p_delta_le_0 >= 1.0 - EXACT
    if min(abs(res.lo), abs(res.hi)) > 1e-9:
        mirrored = {ADDS: HARMS, HARMS: ADDS}.get(res.verdict, res.verdict)
        assert swapped.verdict == mirrored

    # A model compared with itself differs by exactly nothing.
    same = paired_delta_auroc(y, base, base, **kwargs)
    assert (same.delta, same.lo, same.hi, same.p_delta_le_0) == (0.0, 0.0, 0.0, 1.0)
    assert same.verdict == NO_EFFECT
    assert same.n_resamples_used == res.n_resamples_used


@pytest.mark.parametrize("seed", range(6))
def test_incremental_validity_properties(seed):
    rng = np.random.RandomState(2000 + seed)
    n_train, n_test, k = int(rng.randint(12, 60)), int(rng.randint(12, 60)), int(rng.randint(1, 4))
    y_tr = np.arange(n_train) % 2
    y_te = np.arange(n_test) % 2
    rng.shuffle(y_tr)
    rng.shuffle(y_te)
    conf_tr = rng.normal(size=(n_train, k)) + y_tr[:, None] * rng.uniform(0, 1, k)
    conf_te = rng.normal(size=(n_test, k)) + y_te[:, None] * rng.uniform(0, 1, k)
    gain = rng.uniform(0, 2)
    f_tr, f_te = gain * y_tr + rng.normal(size=n_train), gain * y_te + rng.normal(size=n_test)
    kwargs = {"n": 30, "seed": int(rng.randint(0, 2**31 - 1))}

    res = incremental_validity(conf_tr, conf_te, f_tr, f_te, y_tr, y_te, **kwargs)
    # It is exactly the paired delta of the two models' test predictions.
    assert res == _iv_reference(conf_tr, conf_te, f_tr, f_te, y_tr, y_te, **kwargs)
    assert -1.0 <= res.lo <= res.hi <= 1.0

    # Containers do not matter: lists, object arrays of floats and the feature
    # as a column or a row are the same analysis.
    as_lists = [a.tolist() for a in (conf_tr, conf_te, f_tr, f_te, y_tr, y_te)]
    assert incremental_validity(*as_lists, **kwargs) == res
    as_objects = [a.astype(object) for a in (conf_tr, conf_te, f_tr, f_te)]
    assert incremental_validity(*as_objects, y_tr, y_te, **kwargs) == res
    assert (
        incremental_validity(conf_tr, conf_te, f_tr[:, None], f_te[None, :], y_tr, y_te, **kwargs)
        == res
    )

    # Nor does the labels' spelling, as long as train and test spell them alike.
    for spell in (lambda v: 2 * v - 1, lambda v: np.where(v == 1, "pos", "neg")):
        relabelled = incremental_validity(
            conf_tr, conf_te, f_tr, f_te, spell(y_tr), spell(y_te), **kwargs
        )
        assert relabelled == res
