"""bootstrap_auroc: refusals read whole, thresholds tested at the boundary."""

import numpy as np
import pytest

from confound_controls import AurocCI, bootstrap_auroc


def _too_few(k, n, n_pos, n_neg):
    return (
        rf"^only {k} of {n} bootstrap resamples contained both classes; the interval "
        rf"would be built from too few replicates to mean anything "
        rf"\(n_pos={n_pos}, n_neg={n_neg}\)$"
    )


# Four rows, one positive: under RandomState(seed) the lone n=1 resample is
# rows [0, 3, 1, 0] for seed 0 (both classes) and misses the positive for
# seed 4. Seed 0's resample has AUROC 0.5 while the full data has 1/3, so an
# interval that echoed the point estimate would read differently.
_Y4 = np.array([1, 0, 0, 0])
_P4 = np.array([0.2, 0.1, 0.9, 0.3])

# Two rows, one per class: a resample has both classes with probability 1/2,
# so the count of usable resamples straddles half of n. Every usable resample
# has AUROC 0 (the positive scores lower), so an accepted run is (0, 0, 0).
_Y2 = np.array([1, 0])
_P2 = np.array([0.2, 0.8])


def _assert_lone_usable_resample(ci):
    # roc_auc_score's trapezoid gives 1/3 to within rounding, not bit-exactly.
    assert ci.point == pytest.approx(1 / 3, abs=1e-12)
    assert (ci.lo, ci.hi) == (0.5, 0.5)


def test_a_single_unusable_resample_is_a_ValueError_not_an_IndexError():
    # Regression: `len(stats) < n // 2` floored the bar to 0 at n=1, so a run
    # whose only resample missed a class reached np.percentile([]) and leaked
    # IndexError instead of the "too few replicates" refusal.
    with pytest.raises(ValueError, match=_too_few(0, 1, 1, 3)):
        bootstrap_auroc(_Y4, _P4, n=1, seed=4)
    # Positive control: the same rows and n=1 with a usable resample succeed,
    # and the interval is that resample's AUROC, not the point estimate.
    _assert_lone_usable_resample(bootstrap_auroc(_Y4, _P4, n=1, seed=0))


@pytest.mark.parametrize("n", [0, -3])
def test_a_non_positive_resample_count_is_refused(n):
    # Regression: n <= 0 ran zero resamples and leaked IndexError.
    with pytest.raises(ValueError, match=rf"^n must be at least 1 resample, got {n}$"):
        bootstrap_auroc(_Y4, _P4, n=n, seed=0)
    # Positive control: the smallest valid n runs.
    _assert_lone_usable_resample(bootstrap_auroc(_Y4, _P4, n=1, seed=0))


def test_resample_floor_is_a_true_half_of_n_for_odd_n():
    # n=9: the bar is 4.5, so 5 usable passes and 4 is refused. (Until #16 the
    # bar was `n // 2` = 4, which let 4 of 9 through.)
    # seed 1: 5 usable, the fewest an odd n=9 accepts.
    assert bootstrap_auroc(_Y2, _P2, n=9, seed=1) == AurocCI(0.0, 0.0, 0.0)
    # seed 0: 4 usable, exactly the old floored bar -> now refused.
    with pytest.raises(ValueError, match=_too_few(4, 9, 1, 1)):
        bootstrap_auroc(_Y2, _P2, n=9, seed=0)
    # seed 13: 3 usable -> refused.
    with pytest.raises(ValueError, match=_too_few(3, 9, 1, 1)):
        bootstrap_auroc(_Y2, _P2, n=9, seed=13)


def test_even_n_accepts_exactly_half_and_refuses_one_fewer():
    # seed 0, n=10: 5 usable, exactly half -> accepted.
    assert bootstrap_auroc(_Y2, _P2, n=10, seed=0) == AurocCI(0.0, 0.0, 0.0)
    # seed 3, n=10: 4 usable -> refused.
    with pytest.raises(ValueError, match=_too_few(4, 10, 1, 1)):
        bootstrap_auroc(_Y2, _P2, n=10, seed=3)
