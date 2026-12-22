"""Match negatives to positives on confounds, and say so when you cannot.

Extracted from an internal matched-negatives script (also present
byte-identical in a second internal project -- the code was copied between two
independent repos, which is what marked it as worth extracting).

The matching itself is unchanged. What changed is that it now reports whether
it achieved the 1:1 match it advertises. The original looped

    while True:
        ...
        if pick is not None: ...; break
        if k >= len(neg_ids): break     # <- silently gives up on this positive
        k *= 2

so once the negative pool was exhausted it returned FEWER negatives than
positives and said nothing. A caller comparing AUROC before and after matching
could not tell a clean 1:1 design from one that quietly dropped a third of its
positives -- and the drop is not random, it hits the positives in the densest
region of confound space, exactly where matching matters most.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from ._checks import as_float, refuse_complex


@dataclass(frozen=True)
class MatchResult:
    """Outcome of a matching attempt.

    `complete` is the question a caller actually needs answered: did every
    positive get its own negative? `unmatched_positions` gives the indices of
    the positives that did not, so the caller can inspect rather than guess.
    """

    matched_ids: list
    unmatched_positions: list
    n_positives: int
    n_pool: int = 0
    # Parallel to `matched_ids`: which positive each negative was matched to, and
    # how far apart they are in the space that was matched on (standardised
    # confounds, or the propensity logit). Without these a caller cannot rebuild
    # the pairs, and so cannot check what the match achieved.
    matched_positions: list = field(default_factory=list)
    distances: list = field(default_factory=list)
    # The caliper actually applied, in the units of `distances`; None = none.
    caliper: float | None = None

    @property
    def complete(self) -> bool:
        return not self.unmatched_positions

    @property
    def n_matched(self) -> int:
        return len(self.matched_ids)

    @property
    def selective(self) -> bool:
        """Did matching actually CHOOSE, or take the whole pool?

        1:1 matching without replacement from a pool the same size as the
        positive set consumes every negative, whatever the confound values are.
        The "matched" comparison is then byte-identical to the unmatched one,
        so the control is vacuous -- and a vacuous control does not report
        "inconclusive", it reports the original result, which reads as the
        confound having been ruled out.
        """
        return self.n_matched < self.n_pool

    def require_complete(self) -> MatchResult:
        """Raise unless every positive got its own negative, naming the cause.

        Greedy matching without a caliper leaves a positive unmatched only once
        every negative is used. A caliper applied and a negative still unused
        when a positive went unmatched means the caliper refused it -- the
        remedy is then a wider caliper, not more negatives, so the message says
        which one applies.
        """
        if not self.complete:
            unused = self.n_pool - self.n_matched
            if self.caliper is not None and unused > 0:
                cause = (
                    f"{unused} of {self.n_pool} negatives are unused, but none is "
                    f"within the caliper ({self.caliper:g}) of these positives"
                )
            else:
                cause = "the negative pool ran out"
            raise ValueError(
                f"matched only {self.n_matched} of {self.n_positives} positives; "
                f"{cause}. Unmatched positive positions: "
                f"{self.unmatched_positions[:10]}"
                f"{'...' if len(self.unmatched_positions) > 10 else ''}"
            )
        return self

    def require_selective(self) -> MatchResult:
        if not self.selective:
            raise ValueError(
                f"matching consumed the entire negative pool "
                f"({self.n_matched} matched from {self.n_pool} available), so it "
                f"selected nothing and the control is vacuous -- the matched "
                f"comparison equals the unmatched one and will report the "
                f"confound as ruled out. Supply more negatives than positives, "
                f"or pass require_selective_match=False if you intend this."
            )
        return self


METHODS = ("nearest", "propensity")
_NEWTON_MAX_ITER = 100
# |logit| this large is a fitted probability within 1e-13 of 0 or 1: the sample
# has no say left in where the coefficients settle.
_LOGIT_LIMIT = 30.0


def _require_finite(pos_vecs: np.ndarray, neg_vecs: np.ndarray) -> None:
    """Refuse NaN or infinite confounds, by argument name.

    One NaN or inf in a column made its standard deviation NaN; `sd > 0` is
    False for NaN, so propensity_logit dropped the column as if it were
    constant and matched every positive at distance 0 on an intercept-only
    model, silently (#39). "nearest" leaked scipy's KD-tree error instead.
    """
    for name, values in (("pos_vecs", pos_vecs), ("neg_vecs", neg_vecs)):
        if not np.isfinite(values).all():
            raise ValueError(
                f"{name} has NaN or infinite values; "
                f"a missing or infinite confound cannot be matched on"
            )


def _standardise(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each column of `x` centred and scaled to SD 1, and which columns vary.

    Returns `(z, varies)`. A constant column carries no information: it is
    all 0 in `z` and False in `varies`. `x` has at least one row.

    Everything is computed in units of `unit`, the largest power of two at or
    below each column's largest magnitude, where every value is under 2 in
    magnitude. In the column's own units a sum and a difference leave the
    float range although every value is in it: 256 values near 2**1020 sum
    past the largest float, so the mean was inf and the column was dropped as
    if constant (propensity_logit) or handed to the KD-tree as nan ("nearest");
    and 1.75 * 2**1023 deviates from a mean of -0.3 * 2**1023 by more than the
    largest float. In units of `unit` a mean is under 2 and a deviation under 4.

    `scale` is then the largest power of two at or below each column's largest
    deviation from the mean. The SD squares every deviation, and a square
    leaves the float range long before the deviation does: it is 0 below
    ~1e-162, so a column that varied only that little got sd == 0 and was
    treated as constant, and inf above ~1e154, so a column that varied that
    much dropped out; and an SD under the smallest float (~5e-324) is 0 however
    it is computed. In units of `scale` the largest deviation is in [1, 2), so
    the SD is 0 only when every deviation is.

    A power of two divides exactly, so wherever no value underflows to a
    subnormal on the way, these are the same bits as the same steps taken in
    the column's own units, where those stay in range.

    Whether a column is constant is decided by comparing its values, not by
    its computed SD. A floating-point mean need not equal the value it averages
    (twelve copies of 0.1 do not sum to exactly 12 * 0.1), so a constant column
    had deviations of an ulp, `scale` shrank to that ulp, and the SD came out
    near 1: propensity_logit kept the column beside the intercept and refused
    the data as collinear. A constant column has its own value as its mean, and
    every deviation exactly 0.

    Shared by both matchers: #33 fixed the squares in "nearest" only, and
    propensity_logit went on dropping a confound that varied below ~1e-162 and
    refusing one that varied above ~1e154 as perfectly separating.

    The column reductions run on a row-major copy. numpy sums down a column
    pairwise when the column is contiguous in memory (column-major input: a
    DataFrame's values, `np.asfortranarray`) and one row at a time when it is
    not, and the two orders round differently, so the same values gave a mean
    and SD a bit apart, and different tie-breaks downstream, by memory layout.
    """
    x = np.ascontiguousarray(x)
    constant = (x == x[:1]).all(0)
    unit = np.ldexp(0.5, np.frexp(np.abs(x).max(0))[1])
    u = x / unit
    deviation = u - np.where(constant, u[0], u.mean(0))
    scale = np.ldexp(0.5, np.frexp(np.abs(deviation).max(0))[1])
    sd = np.where(constant, 0.0, (u / scale).std(0))
    varies = sd > 0
    return deviation / scale / np.where(varies, sd, 1.0), varies


def _require_same_confounds(pos_vecs: np.ndarray, neg_vecs: np.ndarray) -> None:
    """Refuse groups that are not 2-D, or differ in number of confound columns.

    Shared by both entry points: propensity_logit stacked the groups without
    asking, and leaked np.vstack's message, which names neither argument. It
    stacked 1-D groups as rows -- one sample per group, labelled with one
    class per value -- and leaked numpy's broadcast error from the Newton
    loop; 3-D groups were fitted with their trailing axes as confounds and
    refused as "separation".
    """
    if pos_vecs.ndim != 2 or neg_vecs.ndim != 2:
        raise ValueError("pos_vecs and neg_vecs must both be 2-D")
    if pos_vecs.shape[1] != neg_vecs.shape[1]:
        raise ValueError(
            f"confound count differs: pos_vecs has {pos_vecs.shape[1]}, "
            f"neg_vecs has {neg_vecs.shape[1]}"
        )


def _require_confounds(n_confounds: int) -> None:
    """Refuse (n, 0) confound arrays.

    evaluate_confound refuses an empty column list (#36), but the matchers took
    zero columns: "nearest" leaked the KD-tree's IndexError, and "propensity"
    fitted an intercept-only model and matched every positive at distance 0 --
    a complete, selective match on nothing.
    """
    if n_confounds == 0:
        raise ValueError(
            "pos_vecs and neg_vecs have no confound columns; there is nothing to match on"
        )


def _require_real_caliper(caliper) -> None:
    """Refuse a caliper that is not a real number, by name.

    A caliper read from a config file or a command line arrives as a str, and
    `caliper > 0` leaked Python's "'>' not supported between instances of 'str'
    and 'int'", which names neither the argument nor the function. Any real
    number the arithmetic takes is a caliper: a Python or numpy int or float, a
    Fraction, or a 0-d real array.
    """
    real = isinstance(caliper, numbers.Real) or (
        isinstance(caliper, np.ndarray) and caliper.ndim == 0 and caliper.dtype.kind in "biuf"
    )
    if not real:
        raise TypeError(
            f"caliper must be a real number or None, got {type(caliper).__name__} {caliper!r}"
        )


def _require_distinct_ids(neg_ids: list) -> None:
    """Refuse two negatives that share an id.

    A matched id is how a caller finds the negative again. Two negatives under
    one id came back as that id matched twice, and rebuilding the matched set by
    id took every row under it -- 4 rows for 2 positives. An id that cannot be
    hashed cannot be looked up, nor checked against the others in one pass.
    """
    for i in neg_ids:
        try:
            hash(i)
        except TypeError:
            raise TypeError(
                f"neg_ids must be hashable, got {type(i).__name__} {i!r}; "
                f"a matched id is looked up by its hash"
            ) from None
    seen: set = set()
    repeated = [i for i in neg_ids if i in seen or seen.add(i)]
    if repeated:
        raise ValueError(
            f"neg_ids has duplicate ids {list(dict.fromkeys(repeated))[:10]!r}; each "
            f"negative needs an id of its own, or a matched id cannot say which it is"
        )


def _identical_rows(x: np.ndarray) -> tuple[np.ndarray, list, list, list]:
    """The rows of `x` grouped by value, for a search that skips used copies.

    Returns `(rows, members, start, end)`: group g's rows are
    `members[start[g]:end[g]]`, in increasing index; `rows[g]` is the index of
    its first row, and the groups are numbered in order of that first row, so
    where no two rows are equal group g is row g.
    """
    by_value = np.lexsort(x.T[::-1])  # stable: equal rows stay in index order
    xs = x[by_value]
    starts = np.flatnonzero(np.r_[True, (xs[1:] != xs[:-1]).any(axis=1)])
    ends = np.r_[starts[1:], len(x)]
    first = by_value[starts]
    numbering = np.argsort(first, kind="stable")
    return first[numbering], by_value.tolist(), starts[numbering].tolist(), ends[numbering].tolist()


def _separating(design: np.ndarray, eta: np.ndarray) -> bool:
    """The samples whose logits are not yet extreme no longer pin every coefficient.

    One extreme sample in classes that overlap is not separation: the others
    still hold the fit in place. When a direction separates the classes, every
    sample off the boundary runs away along it, and what is left short of the
    limit (nothing, or the ties on the boundary) says nothing about it. Newton
    can even stop there, on a gradient that has underflowed to 0.
    """
    held = design[np.abs(eta) <= _LOGIT_LIMIT]
    if len(held) == len(design):
        return False
    # Fewer samples than coefficients first: matrix_rank raises on no rows.
    return len(held) < design.shape[1] or np.linalg.matrix_rank(held) < design.shape[1]


def propensity_logit(pos_vecs, neg_vecs) -> tuple[np.ndarray, np.ndarray]:
    """Logit of P(positive | confounds) for each positive and each negative.

    An unpenalised logistic regression fitted by Newton's method, i.e. what R's
    `glm(..., binomial)` fits (it agrees with MatchIt's to 1e-7 on the lalonde
    data). Not scikit-learn's: its default L2 penalty shrinks the coefficients by
    an amount that depends on the units the confounds happen to be in. The logit
    rather than the probability because it is roughly normal, so a distance (and
    a caliper) means the same thing in the tails as in the middle.

    Raises if the confounds separate the classes perfectly. No propensity score
    exists then -- the likelihood has no maximum -- and no negative resembles
    any positive, which is an answer about the data and not something to match
    through. Complex input -- a complex array, or complex values in an object
    array -- is refused too, rather than fitted on its real part, and so is a
    NaN or infinite confound, rather than dropped from the model.
    """
    # The float cast below keeps only the real part of complex input, and numpy
    # merely warns, so the model was fitted to numbers the caller never passed:
    # an imaginary part that separated the classes went unseen.
    refuse_complex(pos_vecs, "pos_vecs")
    refuse_complex(neg_vecs, "neg_vecs")
    pos_vecs = as_float(pos_vecs, "pos_vecs")
    neg_vecs = as_float(neg_vecs, "neg_vecs")
    _require_finite(pos_vecs, neg_vecs)
    _require_same_confounds(pos_vecs, neg_vecs)
    x = np.vstack([pos_vecs, neg_vecs])
    y = np.r_[np.ones(len(pos_vecs)), np.zeros(len(neg_vecs))]
    if not len(pos_vecs) or not len(neg_vecs):
        raise ValueError("a propensity model needs both positives and negatives")
    _require_confounds(x.shape[1])
    z, varies = _standardise(x)
    # A constant column carries no information and is collinear with the intercept.
    design = np.column_stack([np.ones(len(x)), z[:, varies]])
    beta = np.zeros(design.shape[1])
    for _ in range(_NEWTON_MAX_ITER):
        eta = design @ beta
        with np.errstate(over="ignore"):  # exp(-eta) = inf is p = 0, as it should be
            p = 1.0 / (1.0 + np.exp(-eta))
        w = p * (1.0 - p)
        hessian = design.T @ (design * w[:, None])
        try:
            step = np.linalg.solve(hessian, design.T @ (y - p))
        except np.linalg.LinAlgError:
            step = None
        if step is None or not np.isfinite(step).all() or _separating(design, eta):
            break
        beta = beta + step
        if np.abs(step).max() < 1e-10:
            logit = design @ beta
            return logit[: len(pos_vecs)], logit[len(pos_vecs) :]
    raise ValueError(
        "the propensity model did not converge: the confounds separate positives "
        "from negatives (almost) perfectly, or are collinear. With no overlap "
        "there is no negative that resembles a positive on these confounds, so "
        "matching cannot control for them."
    )


def match_negatives(
    pos_vecs, neg_ids, neg_vecs, *, method: str = "nearest", caliper: float | None = None
) -> MatchResult:
    """Greedy 1:1 nearest-neighbour match without replacement.

    `method="nearest"` measures distance on the standardised confound columns
    (standardised over positives and negatives jointly, so a confound on a wide
    scale does not dominate through its units). `method="propensity"` collapses
    the confounds to one number first -- the logit of the propensity score --
    which is what keeps matching workable once there are many confounds and
    every sample is far from every other. Positives are then taken in order of
    decreasing propensity: the hardest to match choose first, while the
    negatives that could serve them are still available.

    A `caliper` refuses a pairing further apart than that many standard
    deviations -- of the standardised columns (i.e. raw units of distance) for
    "nearest", of the propensity logit for "propensity", where 0.2 standard
    deviations of the logit is the recommended width (Austin 2011,
    doi:10.1002/pst.433). A positive with no unused
    negative inside the caliper is left unmatched and reported, not paired with
    something that does not resemble it.

    Args:
        pos_vecs: (n_pos, n_confounds) confound values for the positives.
        neg_ids: identifiers for the negatives, parallel to `neg_vecs`: an
            ordered sequence (not a set) with no id repeated. Of several
            negatives equal on every confound, the one listed first is taken first.
        neg_vecs: (n_neg, n_confounds) confound values for the negatives.

    Returns:
        MatchResult -- inspect `.complete` before trusting a downstream metric,
        or call `.require_complete()` to make an incomplete match an error.
    """
    # The float casts below keep only the real part of complex input, and numpy
    # merely warns, so the match was made on numbers the caller never passed.
    # Asking only the dtype let an object array of complex cells through to
    # the cast: a match made on the real parts, with a ComplexWarning each.
    refuse_complex(pos_vecs, "pos_vecs")
    refuse_complex(neg_vecs, "neg_vecs")

    pos_vecs = as_float(pos_vecs, "pos_vecs")
    neg_vecs = as_float(neg_vecs, "neg_vecs")
    # Ids are paired with neg_vecs rows by position, and a set has no positions:
    # each process iterated it in its own hash order, so a matched id named a
    # different negative in each run. Its contents would be quoted in hash order
    # too, so the refusal names only its type.
    if isinstance(neg_ids, (set, frozenset)):
        raise TypeError(
            f"neg_ids must be ordered like neg_vecs' rows (a list, tuple or array), "
            f"got an unordered {type(neg_ids).__name__}"
        )
    neg_ids = list(neg_ids)

    _require_same_confounds(pos_vecs, neg_vecs)
    _require_confounds(pos_vecs.shape[1])
    if len(neg_ids) != neg_vecs.shape[0]:
        raise ValueError(
            f"neg_ids has {len(neg_ids)} entries but neg_vecs has {neg_vecs.shape[0]} rows"
        )
    _require_distinct_ids(neg_ids)
    _require_finite(pos_vecs, neg_vecs)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if caliper is not None:
        _require_real_caliper(caliper)
        if not caliper > 0:
            raise ValueError(f"caliper must be positive, got {caliper!r}")
    if not len(neg_ids):
        return MatchResult([], list(range(len(pos_vecs))), len(pos_vecs), 0)
    if not len(pos_vecs):
        return MatchResult([], [], 0, len(neg_ids))

    order = range(len(pos_vecs))
    limit = caliper
    if method == "propensity":
        pos_logit, neg_logit = propensity_logit(pos_vecs, neg_vecs)
        pos_s, neg_s = pos_logit.reshape(-1, 1), neg_logit.reshape(-1, 1)
        order = np.argsort(-pos_logit, kind="stable")
        if caliper is not None:
            # In SDs of the logit over every sample, positives and negatives
            # together -- the scale MatchIt's `std.caliper` uses. An infinite
            # caliper is infinite in any units: when every logit is equal (every
            # confound constant) the SD is 0, and inf * 0 is a nan that no
            # distance is within.
            spread = np.r_[pos_logit, neg_logit].std(ddof=1)
            limit = float(caliper) if math.isinf(caliper) else float(caliper * spread)
    else:
        # Standardised in units of a power of two, not the column's own: see
        # _standardise for the sums and squares that raw units lost (#16). A
        # confound constant across every sample is 0 throughout, not divided by
        # its zero spread into nan distances that match at random -- which looks
        # exactly like a successful match.
        z, _ = _standardise(np.vstack([pos_vecs, neg_vecs]))
        pos_s, neg_s = z[: len(pos_vecs)], z[len(pos_vecs) :]

    # The tree holds each distinct negative once, with a count of the copies
    # still free. With every copy its own point, positives tied on a confound
    # (a 0/1 flag) found the copies already taken nearest first, every time:
    # positive i stepped past i used negatives and asked for up to 4i
    # neighbours, O(n_pos**2) in all. A point now leaves the search only when
    # its last copy is taken, and a positive takes the free copy with the
    # lowest index. With no two negatives equal the points are the negatives,
    # in order, and the search is the one it always was.
    rows, members, start, end = _identical_rows(neg_s)
    tree = cKDTree(neg_s[rows])
    picks: dict[int, tuple[int, float]] = {}

    for position in order:
        p = pos_s[position]
        k = 1
        pick = None
        while True:
            k = min(k, len(rows))
            dists, idxs = tree.query(p, k=k)
            dists, idxs = np.atleast_1d(dists), np.atleast_1d(idxs)
            pick = next(
                ((int(i), float(d)) for d, i in zip(dists, idxs) if start[i] < end[i]), None
            )
            # Neighbours come back nearest first, so once the furthest one seen
            # is outside the caliper no unseen one can be inside it.
            beyond = limit is not None and dists[-1] > limit
            if pick is not None or k >= len(rows) or beyond:
                break
            k *= 2
        if pick is not None and (limit is None or pick[1] <= limit):
            point, distance = pick
            picks[int(position)] = (members[start[point]], distance)
            start[point] += 1

    # Report in the positives' own order whatever order they were matched in.
    positions = sorted(picks)
    return MatchResult(
        matched_ids=[neg_ids[picks[i][0]] for i in positions],
        unmatched_positions=[i for i in range(len(pos_s)) if i not in picks],
        n_positives=len(pos_s),
        n_pool=len(neg_ids),
        matched_positions=positions,
        distances=[picks[i][1] for i in positions],
        caliper=limit,
    )
