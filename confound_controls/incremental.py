"""Does the new feature add anything beyond the confounds?

Extracted from an internal incremental-validity script
(byte-identical in a second internal project). Fit a confound-only model and a
confound+feature model, evaluate both on the same held-out rows, and put a
paired bootstrap interval on the AUROC difference.

Paired is the point. Two independent intervals on two AUROCs overlap far more
often than the interval on their difference excludes zero, because the pair is
computed on the SAME resampled rows and the shared variance cancels. Comparing
two separately-reported AUROCs by eye is the error the paired delta exists to
prevent.

The source's verdict was two-valued:

    verdict = "FM-adds-signal" if lo > 0 else "no-added-signal"

so an interval straddling zero, an interval too wide to say anything, and an
interval lying entirely BELOW zero -- the augmented model actively worse --
all reported as "no-added-signal". The last of those is not an absence of
signal, it is a finding, and it was being discarded.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

from ._checks import (
    as_float,
    as_index,
    as_seed,
    binary_classes,
    one_per_sample,
    refuse_complex,
    require_finite,
    require_threshold,
)

ADDS = "adds-signal"
HARMS = "harms"
NO_EFFECT = "no-added-signal"
UNDERPOWERED = "underpowered"


@dataclass(frozen=True)
class DeltaResult:
    auroc_base: float
    auroc_augmented: float
    delta: float
    lo: float
    hi: float
    p_delta_le_0: float
    verdict: str
    n_resamples_used: int

    @property
    def excludes_zero(self) -> bool:
        return self.lo > 0 or self.hi < 0


def paired_delta_auroc(
    y,
    p_base,
    p_augmented,
    n: int = 2000,
    seed: int = 42,
    max_ci_width: float | None = None,
) -> DeltaResult:
    """Bootstrap the AUROC difference on paired resamples.

    `max_ci_width` opts in to reporting UNDERPOWERED rather than NO_EFFECT when
    the interval is too wide to distinguish the two. Off by default, because
    turning it on silently would reclassify existing results.
    """
    # A scalar, or a one-shot iterator, leaked len()'s "len() of unsized
    # object"; the checks are shared with bootstrap_auroc and ablation_control.
    y = one_per_sample(y, "y")
    p_base = one_per_sample(p_base, "p_base")
    p_augmented = one_per_sample(p_augmented, "p_augmented")
    if not (len(y) == len(p_base) == len(p_augmented)):
        raise ValueError(
            f"lengths differ: y={len(y)}, base={len(p_base)}, augmented={len(p_augmented)}"
        )
    for name, values in (("y", y), ("p_base", p_base), ("p_augmented", p_augmented)):
        require_finite(values, name)
    negative, positive = binary_classes(y)
    n = as_index(n, "n")  # a float leaked range()'s TypeError (#39)
    if n < 1:
        raise ValueError(f"n must be at least 1 resample, got {n}")
    seed = as_seed(seed)
    # `(hi - lo) > nan` is False, so a NaN cap reported NO_EFFECT for an
    # interval of any width: the opt-in was off, and nothing said so.
    if max_ci_width is not None:
        require_threshold(max_ci_width, "max_ci_width")

    base = roc_auc_score(y, p_base)
    aug = roc_auc_score(y, p_augmented)

    rng = np.random.RandomState(seed)
    idx = np.arange(len(y))
    deltas = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        # Same rows for both models -- that is what makes it paired.
        deltas.append(roc_auc_score(y[b], p_augmented[b]) - roc_auc_score(y[b], p_base[b]))

    # Fewer than half, exactly. The bar was `n // 2`, which floors to 0 at n=1:
    # a run whose only resample missed a class then took percentiles of an
    # empty list and leaked IndexError. For odd n it also accepted 4 of 9.
    if 2 * len(deltas) < n:
        raise ValueError(
            f"only {len(deltas)} of {n} resamples contained both classes; the "
            f"interval would rest on too few replicates to mean anything "
            f"(n_pos={int((y == positive).sum())}, n_neg={int((y == negative).sum())})"
        )

    deltas_arr = np.asarray(deltas)
    lo, hi = np.percentile(deltas_arr, [2.5, 97.5])
    p_le0 = float(np.mean(deltas_arr <= 0))

    if lo > 0:
        verdict = ADDS
    elif hi < 0:
        # Not "no signal" -- the augmented model is reliably WORSE, which the
        # source folded into its no-signal branch and never surfaced.
        verdict = HARMS
    elif max_ci_width is not None and (hi - lo) > max_ci_width:
        verdict = UNDERPOWERED
    else:
        verdict = NO_EFFECT

    return DeltaResult(
        auroc_base=float(base),
        auroc_augmented=float(aug),
        delta=float(aug - base),
        lo=float(lo),
        hi=float(hi),
        p_delta_le_0=p_le0,
        verdict=verdict,
        n_resamples_used=len(deltas),
    )


def _fit_predict(X_train, y_train, X_test, seed: int = 42):
    # StandardScaler squares each column's raw deviations: below ~1e-162 the
    # variance underflows to 0 and the column is left unscaled, above ~1e154 it
    # overflows to inf and the column is zeroed, so a predictive feature in
    # tiny or huge units read as no-added-signal. In units of the largest power
    # of two at or below each training column's largest magnitude, every value
    # is under 1 in magnitude and the squares stay in range. A power of two
    # divides exactly, so ordinary data give the same predictions bit for bit;
    # a NaN or infinite column gets exponent 0 and reaches scikit-learn as is.
    exponent = np.frexp(np.abs(X_train).max(axis=0, initial=0.0))[1]
    X_train, X_test = np.ldexp(X_train, -exponent), np.ldexp(X_test, -exponent)
    scaler = StandardScaler().fit(X_train)
    model = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed)
    model.fit(scaler.transform(X_train), y_train)
    return model.predict_proba(scaler.transform(X_test))[:, 1]


def incremental_validity(
    X_train_confounds,
    X_test_confounds,
    feature_train,
    feature_test,
    y_train,
    y_test,
    *,
    seed: int = 42,
    n: int = 2000,
    max_ci_width: float | None = None,
) -> DeltaResult:
    """Confound-only vs confound+feature, compared with a paired delta.

    `feature_train` must be out-of-fold. Fitting the feature on the same rows
    the confound model is evaluated against leaks the label into the augmented
    model and manufactures the very lift this control is testing for -- the
    source computed it with GroupKFold for exactly that reason.
    """
    # The float cast below keeps only the real part of complex input, and numpy
    # merely warns, so both models were fitted and scored on numbers the caller
    # never passed. scikit-learn refuses complex data, and so does
    # paired_delta_auroc; refuse it here too, before the cast, by name. Asking
    # only the dtype let an object array of complex cells through to the cast.
    for name, values in (
        ("X_train_confounds", X_train_confounds),
        ("X_test_confounds", X_test_confounds),
        ("feature_train", feature_train),
        ("feature_test", feature_test),
    ):
        refuse_complex(values, name)
    # Both models' fits and predictions are seeded with it; LogisticRegression's
    # refusal of a float named `random_state`, which the caller never passed.
    seed = as_seed(seed)

    X_train_confounds = as_float(X_train_confounds, "X_train_confounds")
    X_test_confounds = as_float(X_test_confounds, "X_test_confounds")
    feature_train = np.asarray(feature_train, dtype=float)
    feature_test = np.asarray(feature_test, dtype=float)
    # Left to scikit-learn, a NaN was refused without its argument's name, and
    # not at all under sklearn.set_config(assume_finite=True).
    for name, values in (
        ("X_train_confounds", X_train_confounds),
        ("X_test_confounds", X_test_confounds),
        ("feature_train", feature_train),
        ("feature_test", feature_test),
    ):
        require_finite(values, name)
    # One feature: one value per row. Flattening a (rows, 2) feature gave it
    # 2 * rows rows, and the row check below then named a count the caller's
    # array does not have. A single row is accepted, as it always was.
    for name, values in (("feature_train", feature_train), ("feature_test", feature_test)):
        if sum(d > 1 for d in values.shape) > 1:
            raise ValueError(
                f"{name} must hold one value per row (a 1-D array, a single column "
                f"or a single row); got shape {values.shape}"
            )
    feature_train = feature_train.reshape(-1, 1)
    feature_test = feature_test.reshape(-1, 1)
    # The question is what the feature adds BEYOND the confounds; with no
    # confound columns there is no base model, and scikit-learn's "0
    # feature(s)" error named neither argument.
    for name, values in (
        ("X_train_confounds", X_train_confounds),
        ("X_test_confounds", X_test_confounds),
    ):
        if values.ndim == 2 and values.shape[1] == 0:
            raise ValueError(
                f"{name} has no columns (shape {values.shape}); incremental validity "
                f"needs at least one confound to measure the feature against"
            )
    # y_train was handed to scikit-learn unchecked, whose "inconsistent
    # numbers of samples: [20, 19]" named neither y_train nor the function.
    y_train = np.asarray(y_train)
    n_labels = y_train.shape[0] if y_train.ndim else "a scalar"

    if X_train_confounds.shape[0] != feature_train.shape[0]:
        raise ValueError(
            f"train rows differ: confounds={X_train_confounds.shape[0]}, "
            f"feature={feature_train.shape[0]}"
        )
    if n_labels != X_train_confounds.shape[0]:
        raise ValueError(
            f"train rows differ: confounds={X_train_confounds.shape[0]}, y_train={n_labels}"
        )
    if X_test_confounds.shape[0] != feature_test.shape[0]:
        raise ValueError(
            f"test rows differ: confounds={X_test_confounds.shape[0]}, "
            f"feature={feature_test.shape[0]}"
        )

    p_base = _fit_predict(X_train_confounds, y_train, X_test_confounds, seed)
    p_aug = _fit_predict(
        np.column_stack([X_train_confounds, feature_train]),
        y_train,
        np.column_stack([X_test_confounds, feature_test]),
        seed,
    )
    return paired_delta_auroc(y_test, p_base, p_aug, n=n, seed=seed, max_ci_width=max_ci_width)
