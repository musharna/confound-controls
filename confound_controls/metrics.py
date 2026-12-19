"""AUROC with a bootstrap interval, and the anchored verdict built on it.

Extracted from an internal probe-common module (bootstrap)
and aim3_matched_negatives.py (recovery/verdict). The maths is unchanged; the
study constants are gone.

The original had

    ANCHOR = 0.629

as a module-level constant -- one study's own baseline AUROC, compiled into the
library. Every verdict the module produced was relative to it, and importing
the module anywhere else silently scored against that number. It is now a
required argument, because there is no defensible default for "what does good
look like in your problem".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import roc_auc_score

from ._checks import as_index, is_finite_number, require_threshold, restore_and_check

# Verdict vocabulary. `INCONCLUSIVE` has no counterpart in the source, which
# had no way to say "this interval is too wide to decide" and folded those
# cases into `confound-driven` -- reporting an absent measurement as a finding.
ROBUST = "confound-robust"
DRIVEN = "confound-driven"
PARTIAL = "partial"
INCONCLUSIVE = "inconclusive"
INVERTED = "inverted"  # the interval sits entirely BELOW chance


@dataclass(frozen=True)
class AurocCI:
    point: float
    lo: float
    hi: float

    def __post_init__(self) -> None:
        # Any three numbers used to be accepted, and verdict classified them: a
        # 0.45-0.60 interval with its bounds swapped read as INVERTED, and an
        # all-NaN one -- no measurement at all -- as confound-driven (#16).
        # An infinite value satisfies lo <= hi but is no more a measurement:
        # AurocCI(inf, 0.6, 0.9) read as ROBUST (review, #42).
        if not (all(map(is_finite_number, (self.point, self.lo, self.hi))) and self.lo <= self.hi):
            raise ValueError(
                f"AurocCI needs finite values with lo <= hi; got "
                f"point={self.point}, lo={self.lo}, hi={self.hi}"
            )
        # Every field is an AUROC. An interval in percent constructed, and its
        # own excludes_chance called AurocCI(50, 45, 55) -- chance -- a result;
        # only verdict, through recovery, refused it, and only by its point.
        if not (0.0 <= self.lo and self.hi <= 1.0 and 0.0 <= self.point <= 1.0):
            raise ValueError(
                f"AurocCI holds AUROCs, so point, lo and hi must lie in [0, 1]; got "
                f"point={self.point}, lo={self.lo}, hi={self.hi}. An interval in "
                f"percent would read as clearing chance."
            )

    def __setstate__(self, state) -> None:
        restore_and_check(self, state)

    @property
    def excludes_chance(self) -> bool:
        return self.lo > 0.5 or self.hi < 0.5


def bootstrap_auroc(y, p, n: int = 2000, seed: int = 42) -> AurocCI:
    """Percentile bootstrap CI for AUROC.

    Resamples that end up single-class are skipped -- AUROC is undefined for
    them. If too many are skipped the interval is not trustworthy, so this
    raises rather than returning a confident-looking number computed from a
    handful of replicates.
    """
    y = np.asarray(y)
    p = np.asarray(p)
    # A scalar reached `.shape[0]` on a 0-d array and leaked a bare
    # "IndexError: tuple index out of range", naming neither argument.
    for name, arr in (("y", y), ("p", p)):
        if arr.ndim == 0:
            raise TypeError(
                f"{name} must be a sequence with one entry per sample, got a scalar {arr.item()!r}"
            )
    if y.shape[0] != p.shape[0]:
        raise ValueError(f"y has {y.shape[0]} entries, p has {p.shape[0]}")
    classes = np.unique(y)
    if len(classes) < 2:
        raise ValueError("AUROC needs both classes present in y")
    n = as_index(n, "n")  # a float leaked range()'s TypeError (#39)
    if n < 1:
        raise ValueError(f"n must be at least 1 resample, got {n}")

    point = roc_auc_score(y, p)
    rng = np.random.RandomState(seed)
    idx = np.arange(len(y))
    stats = []
    for _ in range(n):
        b = rng.choice(idx, len(idx), replace=True)
        if len(np.unique(y[b])) < 2:
            continue
        stats.append(roc_auc_score(y[b], p[b]))

    # Fewer than half, exactly. The bar was `n // 2`, which floors to 0 at n=1:
    # a run whose only resample missed a class then took percentiles of an
    # empty list and leaked IndexError. For odd n it also accepted 4 of 9.
    if 2 * len(stats) < n:
        # roc_auc_score accepted y above, so it holds exactly two labels, and
        # it scores the larger as positive. Counting `y == 1` and `y == 0`
        # said n_neg=0 on {-1, 1} labels and swapped the classes on {1, 2}.
        neg, pos = classes
        raise ValueError(
            f"only {len(stats)} of {n} bootstrap resamples contained both "
            f"classes; the interval would be built from too few replicates to "
            f"mean anything (n_pos={int((y == pos).sum())}, "
            f"n_neg={int((y == neg).sum())})"
        )
    lo, hi = np.percentile(stats, [2.5, 97.5])
    return AurocCI(float(point), float(lo), float(hi))


def recovery(auroc: float, anchor: float) -> float:
    """How much of the anchor's above-chance signal survived, in [0, 1]-ish.

    `anchor` is the unmatched/uncontrolled AUROC this result is being compared
    against. An anchor at or below chance makes the ratio meaningless rather
    than merely large, so it is refused. So is anything that is not an AUROC
    -- NaN, an infinity, a value outside [0, 1] -- in either argument.
    """
    # `anchor <= 0.5` is False for NaN, so a NaN anchor -- a baseline whose own
    # computation failed, as recent scikit-learn's roc_auc_score does on
    # single-class labels -- gave recovery NaN, and verdict, whose `>=` is False
    # for NaN too, classified the interval as if no recovery bar existed: a
    # confident "partial". An anchor passed as a percentage (62.9 for 0.629)
    # shrank every recovery a hundredfold, the same way, without a word.
    for arg, value in (("auroc", auroc), ("anchor", anchor)):
        if not (np.isfinite(value) and 0.0 <= value <= 1.0):
            raise ValueError(
                f"{arg} must be an AUROC, a finite number in [0, 1]; got {value}. "
                f"Recovery is a ratio of distances from chance, so NaN, an "
                f"infinity or a percentage would rescale every verdict silently."
            )
    if anchor <= 0.5:
        raise ValueError(
            f"anchor must be above chance to divide by its signal; got {anchor}. "
            f"An anchor at or below 0.5 has no above-chance signal to recover, "
            f"so the ratio is a non-quantity, not a small number."
        )
    # In Python floats: the arguments' own type did the maths and came back, so
    # a float32 anchor read from an .npz gave a float32 recovery, computed in
    # float32 and refused by json.dumps, and a float64 one an np.float64.
    return (float(auroc) - 0.5) / (float(anchor) - 0.5)


def verdict(
    ci: AurocCI,
    anchor: float,
    recovery_threshold: float = 0.70,
    max_ci_width: float | None = None,
) -> str:
    """Classify a controlled result against its anchor.

    - ROBUST: enough of the anchor's signal survived AND the interval clears chance
    - DRIVEN: the interval straddles chance -- the control removed the signal
    - PARTIAL: signal is real but diminished
    - INVERTED: the interval clears chance from BELOW -- the ranking reversed
    - INCONCLUSIVE: the interval is too wide to support any of the above

    `max_ci_width` is opt-in because the source had no such concept, and adding
    it silently would reclassify existing results.

    A bad `anchor` (see `recovery`) or a NaN threshold raises ValueError,
    whatever the interval.
    """
    # A NaN threshold fails every comparison: a NaN recovery_threshold made no
    # result robust, a NaN max_ci_width made none inconclusive, and either way
    # a verdict came back as if the threshold had been met or missed.
    require_threshold(recovery_threshold, "recovery_threshold")
    if max_ci_width is not None:
        require_threshold(max_ci_width, "max_ci_width")
    # The anchor is checked before the width cap too: it used to be checked
    # only past it, so a NaN or at-chance anchor came back INCONCLUSIVE for a
    # wide interval and raised for a narrow one.
    r = recovery(ci.point, anchor)
    if max_ci_width is not None and (ci.hi - ci.lo) > max_ci_width:
        return INCONCLUSIVE
    # ROBUST needs the interval to clear chance from ABOVE. This asked
    # `ci.excludes_chance`, which is True on either side of 0.5, and recovery
    # is scored on the point, which a percentile bootstrap can leave outside
    # its interval: so an interval wholly below chance with a high point --
    # the reversal INVERTED names -- read as confound-robust.
    if r >= recovery_threshold and ci.lo > 0.5:
        return ROBUST
    if not ci.excludes_chance:
        return DRIVEN
    if ci.hi < 0.5:
        # Excludes chance, but from below: the control did not diminish the
        # signal, it REVERSED it. Calling that "partial" ("signal is real but
        # diminished") reports a pathology as a weak positive.
        return INVERTED
    return PARTIAL
