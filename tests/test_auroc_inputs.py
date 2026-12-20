"""The AUROC entry points' shared check of y, scores and seed (_checks.py).

bootstrap_auroc, paired_delta_auroc and ablation_control each checked their
inputs differently, and left the rest to scikit-learn: a scalar, a
predict_proba matrix, a third class, a NaN and a float seed each leaked an
error that named the wrong argument or none, and a NaN was not refused at all
under sklearn.set_config(assume_finite=True). The strict xfails that pinned
those are ordinary tests now (test_audit_*). These cover what the shared check
added beside them: the shapes it still takes, a missing cell of an object
column, and incremental_validity's own features.
"""

import numpy as np
import pytest
import sklearn

import confound_controls as cc

_Y = np.array([0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 0])
_P = np.array([0.1, 0.8, 0.35, 0.4, 0.9, 0.2, 0.55, 0.7, 0.6, 0.3, 0.45, 0.05])
_OTHER = _P[::-1].copy()

# entry -> (call(y, score), the score argument's name)
_ENTRIES = {
    "bootstrap_auroc": (lambda y, s: cc.bootstrap_auroc(y, s, n=50, seed=1).point, "p"),
    "paired_delta_auroc": (
        lambda y, s: cc.paired_delta_auroc(y, s, _OTHER, n=50, seed=1).auroc_base,
        "p_base",
    ),
    "ablation_control": (
        lambda y, s: cc.ablation_control(y, s, _OTHER, n=50, seed=1).auroc_real,
        "p_real",
    ),
}


@pytest.mark.parametrize("entry", list(_ENTRIES))
def test_a_single_column_is_one_entry_per_sample_and_a_wider_matrix_is_refused(entry):
    call, score_name = _ENTRIES[entry]
    want = call(_Y, _P)
    # Positive control: scikit-learn took an (n, 1) column for labels or
    # scores, and the shared check still does, with the same answer.
    assert call(_Y[:, None], _P) == want
    assert call(_Y, _P[:, None]) == want
    with pytest.raises(ValueError, match=rf"^{score_name} must hold one entry per sample"):
        call(_Y, np.c_[_P, _P, _P])


@pytest.mark.parametrize("entry", list(_ENTRIES))
def test_a_missing_cell_in_an_object_score_column_is_refused_whatever_the_sklearn_config(entry):
    call, score_name = _ENTRIES[entry]
    # Positive control: an object array of the same floats (a pandas column
    # beside a non-numeric one) is scored as the float array is.
    assert call(_Y, _P.astype(object)) == call(_Y, _P)
    # None is how an object column holds a missing score. scikit-learn read
    # it as NaN and refused it, but not under assume_finite, which then
    # ranked it as a number.
    missing = _P.astype(object)
    missing[3] = None
    refused = pytest.raises(ValueError, match=rf"^{score_name} has NaN or infinite values")
    with sklearn.config_context(assume_finite=True), refused:
        call(_Y, missing)


def _incremental(**override):
    rng = np.random.RandomState(0)
    y = np.array([0, 1] * 20)
    args = {
        "X_train_confounds": rng.normal(size=(40, 2)),
        "X_test_confounds": rng.normal(size=(40, 2)),
        "feature_train": rng.normal(size=40) + y,
        "feature_test": rng.normal(size=40) + y,
        "y_train": y,
        "y_test": y,
    }
    args.update(override)
    return cc.incremental_validity(**args, n=50, seed=1)


@pytest.mark.parametrize(
    "name", ["X_train_confounds", "X_test_confounds", "feature_train", "feature_test"]
)
def test_incremental_validity_names_the_input_that_holds_a_nan(name):
    # Positive control: finite inputs give a result.
    assert isinstance(_incremental(), cc.DeltaResult)
    rng = np.random.RandomState(0)
    bad = rng.normal(size=(40, 2) if name.startswith("X_") else 40)
    bad.flat[5] = np.nan
    # scikit-learn's own refusal said "Input X contains NaN", naming neither
    # the argument nor which of the two models it was fitting.
    with pytest.raises(ValueError, match=rf"^{name} has NaN or infinite values"):
        _incremental(**{name: bad})
