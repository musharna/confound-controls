"""Did the match balance the confound, or only pair things up?

`MatchResult.complete` and `.selective` answer "did every positive get its own
negative" and "did matching choose". Neither asks the question matching exists
to answer. Greedy 1:1 matching without replacement spends the negatives that
sit near the positives first; whoever is left is paired with whatever is left.
The result is a complete, selective match that is still confounded -- and a
classifier that still separates it is then reported as having survived the
control. On a classifier that was NOTHING BUT the confound, 0.3.2 returned
"confound-robust".

The standardized mean difference, with the variance ratio for continuous
confounds, is the usual check on a matched sample (Austin 2009,
doi:10.1002/sim.3697): the difference in group means in units of a standard
deviation, which unlike a t-test does not shrink just because matching threw
samples away. |SMD| < 0.1 is the conventional line for "balanced"; it is a
convention, and `max_smd` is a parameter.
"""

from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np

from ._checks import as_float, refuse_complex, require_threshold

_DENOMINATORS = ("pooled", "positives")


def _as_matrix(x, name: str) -> np.ndarray:
    # The float cast below keeps only the real part of complex input, and numpy
    # merely warns, so groups that differed only in their imaginary part read
    # as balanced (SMD 0.0). Refuse it here, before the cast, by name, as
    # propensity_logit does. The dtype is not enough: an object array (a
    # DataFrame's object column, say) can hold complex scalars, so each cell of
    # an object array is looked at.
    refuse_complex(x, name)
    a = as_float(x, name)
    if a.ndim == 1:
        a = a.reshape(-1, 1)
    if a.ndim != 2:
        # Named: balance_report reads five groups, and "got 3-D" alone left the
        # caller to guess which of them it was.
        raise ValueError(f"{name}: expected a 2-D (n_samples, n_confounds) array, got {a.ndim}-D")
    return a


def _as_groups(pos, neg, *, what: str = "") -> tuple:
    """Both groups as matrices, rejected unless each has rows and they share at least one column.

    Emptiness is checked first: `[]` becomes a (0, 1) matrix, so an empty group
    would otherwise be reported as having one confound."""
    pos, neg = _as_matrix(pos, f"{what}pos"), _as_matrix(neg, f"{what}neg")
    if not len(pos) or not len(neg):
        raise ValueError(
            f"{what}need both groups; got {len(pos)} positives and {len(neg)} negatives"
        )
    if pos.shape[1] != neg.shape[1]:
        raise ValueError(f"{what}confound count differs: {pos.shape[1]} vs {neg.shape[1]}")
    # (n, 0) groups passed both checks above, and balance_report then built a
    # report whose every summary (.balanced(), .format(), .worst_column) leaked
    # numpy's ValueError for a reduction over nothing.
    if not pos.shape[1]:
        raise ValueError(f"{what}no confound columns; there is nothing to balance")
    return pos, neg


def _is_binary(*columns: np.ndarray) -> bool:
    return bool(np.isin(np.concatenate(columns), (0.0, 1.0)).all())


def _exponent(*columns: np.ndarray) -> int:
    """The power of two that brings the largest finite magnitude in `columns` into [0.5, 1).

    An SMD and a variance ratio are ratios of the data to itself, but a
    variance squares it: in the confound's own units the squares overflow to
    inf above ~1e154 (every SMD then read 0.0, balanced) and underflow to 0
    below ~1e-162 (every SMD read +-inf). Dividing the groups by a power of
    two first is exact, so ordinary data give the same answer bit for bit."""
    magnitudes = np.abs(np.concatenate(columns))
    magnitudes = magnitudes[np.isfinite(magnitudes)]
    largest = float(magnitudes.max()) if magnitudes.size else 0.0
    return int(np.frexp(largest)[1])


def _mean(col: np.ndarray, exponent: int) -> float:
    """Mean of one group's column, in units of 2**exponent."""
    return float(np.ldexp(col, -exponent).mean())


def _variance(col: np.ndarray, binary: bool, exponent: int) -> float:
    """Variance of one group's column, in units of 2**(2 * exponent). A 0/1
    column uses p(1-p): its spread is a function of its mean, and the sample
    estimate only adds noise to that."""
    if binary:
        p = float(col.mean())
        return float(np.ldexp(p * (1.0 - p), -2 * exponent))
    return float(np.ldexp(col, -exponent).var(ddof=1)) if len(col) > 1 else 0.0


def _same_value(a, b) -> bool:
    """`a == b`, except that NaN equals NaN, element by element through lists."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(map(_same_value, a, b))
    if isinstance(a, float) and isinstance(b, float) and a != a and b != b:  # noqa: PLR0124
        return True
    return bool(a == b)


def _shown_above(value: float, threshold: float) -> str:
    """`value` to 3 places, or to as many more as it takes to read as above `threshold`.

    Rounded to 3 places, 0.1004 printed as 0.100: a refusal for exceeding 0.1
    then quoted a number that does not exceed it."""
    for places in range(3, 18):
        shown = f"{value:.{places}f}"
        if float(shown) > threshold:
            return shown
    return repr(value)


def standardized_mean_differences(pos, neg, *, denominator: str = "pooled", reference=None) -> list:
    """Per-confound (mean_pos - mean_neg) / sd.

    Args:
        pos, neg: (n, n_confounds) confound values of the two groups compared.
        denominator: "pooled" -- sqrt((var_pos + var_neg) / 2), symmetric in the
            groups; or "positives" -- the positives' SD, which is
            what MatchIt's `summary()` reports for 1:1 matching to a fixed group.
        reference: optional (pos, neg) pair the SD is taken FROM. Pass the
            unmatched groups when measuring a matched sample, so that before and
            after share one yardstick; otherwise matching can "improve" an SMD
            merely by changing the spread it is divided by.

    A confound with no spread gives 0.0 when the means agree and inf when they
    do not: the groups differ by something no amount of standardising can scale.
    A group holding NaN has no mean, and gives nan.
    Complex input -- a complex array, or complex values in an object array --
    is refused rather than compared on its real part.
    """
    if denominator not in _DENOMINATORS:
        raise ValueError(f"denominator must be one of {_DENOMINATORS}, got {denominator!r}")
    pos, neg = _as_groups(pos, neg)
    if reference is None:
        ref_pos, ref_neg = pos, neg
    else:
        # `*reference` unpacks whatever it is given by its first axis: an array
        # passed alone was split into its rows, so two rows were compared as
        # if they were the two groups (a silent SMD of -inf) and any other row
        # count leaked a TypeError about _as_groups' arguments.
        if not isinstance(reference, (tuple, list)) or len(reference) != 2:
            raise TypeError(
                f"reference must be a (pos, neg) pair of the unmatched groups, got "
                f"{type(reference).__name__}"
                + (f" of length {len(reference)}" if isinstance(reference, (tuple, list)) else "")
            )
        ref_pos, ref_neg = _as_groups(*reference, what="reference: ")
        if ref_pos.shape[1] != pos.shape[1]:
            raise ValueError(
                f"confound count differs: {pos.shape[1]} compared, "
                f"{ref_pos.shape[1]} in the reference"
            )
    out = []
    for j in range(pos.shape[1]):
        binary = _is_binary(ref_pos[:, j], ref_neg[:, j])
        # The difference and the SD each in a unit that fits its own groups: a
        # reference far smaller than the groups compared would underflow in
        # theirs. The quotient is then moved back by the units' ratio, exactly.
        e_diff = _exponent(pos[:, j], neg[:, j])
        e_sd = _exponent(ref_pos[:, j], ref_neg[:, j])
        v_pos = _variance(ref_pos[:, j], binary, e_sd)
        v_neg = _variance(ref_neg[:, j], binary, e_sd)
        sd = np.sqrt((v_pos + v_neg) / 2.0) if denominator == "pooled" else np.sqrt(v_pos)
        diff = _mean(pos[:, j], e_diff) - _mean(neg[:, j], e_diff)
        if sd == 0:
            # sign(nan) is nan; copysign(inf, nan) was a definite +-inf.
            out.append(0.0 if diff == 0 else float(np.sign(diff) * np.inf))
        else:
            out.append(float(np.ldexp(diff / float(sd), e_diff - e_sd)))
    return out


@dataclass(frozen=True)
class BalanceReport:
    """Confound balance before and after matching, one entry per column.

    The variance ratio of a 0/1 confound is NaN, by design (see
    `balance_report`). The generated `==` compared NaN with itself and said
    no, so a report -- and every `ConfoundResult` holding one -- was unequal to
    its own pickle round trip and its own deterministic rerun. Two reports are
    equal when every field is, NaN equal to NaN in the same place.
    """

    columns: list
    smd_before: list
    smd_after: list
    variance_ratio_after: list
    n_positives_after: int
    n_negatives_after: int
    denominator: str = "pooled"

    @property
    def max_abs_smd_before(self) -> float:
        return float(np.max(np.abs(self.smd_before)))

    @property
    def max_abs_smd_after(self) -> float:
        return float(np.max(np.abs(self.smd_after)))

    def __eq__(self, other):
        if other.__class__ is not self.__class__:
            return NotImplemented
        return all(_same_value(getattr(self, f.name), getattr(other, f.name)) for f in fields(self))

    @property
    def _worst(self) -> int:
        return int(np.argmax(np.abs(self.smd_after)))

    @property
    def worst_column(self):
        return self.columns[self._worst]

    def balanced(self, threshold: float = 0.1) -> bool:
        # `smd <= nan` is False, so a NaN threshold called every match
        # imbalanced, and require_balanced blamed the data for it.
        require_threshold(threshold, "threshold")
        return self.max_abs_smd_after <= threshold

    def require_balanced(self, threshold: float = 0.1, *, name: str = "match") -> BalanceReport:
        if not self.balanced(threshold):
            # Both numbers are the named column's own: the largest SMD before
            # matching may belong to another column entirely.
            worst = self._worst
            if np.isnan(self.smd_after[worst]):
                # `balance_report` gives nan for a NaN or infinite value, and
                # argmax takes nan over any number. The match itself may be fine.
                raise ValueError(
                    f"{name}: '{self.columns[worst]}' has missing or infinite values, so its "
                    f"|SMD| is nan and its balance cannot be judged. Drop or fill those rows "
                    f"in every group, then match again."
                )
            raise ValueError(
                f"{name}: matching did not balance '{self.columns[worst]}': "
                f"|SMD| = {_shown_above(abs(self.smd_after[worst]), threshold)} after "
                f"matching (was {abs(self.smd_before[worst]):.3f}) exceeds {threshold}. The matched "
                f"set is still confounded, so a classifier that separates it has not "
                f"been shown to be robust to this confound. Pass caliper=... to drop "
                f"positives with no close negative (try 0.2), supply a larger negative "
                f"pool, or pass max_smd=None to inspect the result anyway."
            )
        return self

    def format(self) -> str:
        # At least as wide as its own heading, or every value sits left of its label.
        width = max([len("confound"), *(len(str(c)) for c in self.columns)])
        lines = [f"  {'confound':{width}s}  SMD before  SMD after  var ratio"]
        for c, b, a, v in zip(
            self.columns, self.smd_before, self.smd_after, self.variance_ratio_after
        ):
            ratio = "        -" if np.isnan(v) else f"{v:9.3f}"
            lines.append(f"  {c!s:{width}s}  {b:10.3f}  {a:9.3f}  {ratio}")
        return "\n".join(lines)


def _nan_where_not_finite(smds: list, a, b) -> list:
    """`smds`, with nan for each column where group `a` or `b` holds NaN or inf.

    An infinite value over a finite spread, or over a one-row group's zero
    spread, gives inf: the value a real imbalance with no spread gives too."""
    finite = np.isfinite(a).all(axis=0) & np.isfinite(b).all(axis=0)
    return [v if ok else float("nan") for v, ok in zip(smds, finite)]


def balance_report(
    pos, neg, matched_pos, matched_neg, *, columns=None, denominator: str = "pooled"
) -> BalanceReport:
    """Balance of `matched_pos` vs `matched_neg`, against the unmatched `pos` vs `neg`.

    Both SMDs are standardised by the UNMATCHED groups' spread, and are nan for
    a column where a group compared holds NaN or an infinite value. The variance
    ratio (positives / negatives, after matching) is nan for a 0/1 column, where
    it is a restatement of the mean difference and reads as extra evidence.
    """
    # Every group is read by column POSITION. Frames that label their columns
    # must agree, or a reordered one is compared against the wrong confound
    # under the positives' label.
    labelled = [
        (role, list(group.columns))
        for role, group in zip(
            ("pos", "neg", "matched_pos", "matched_neg"), (pos, neg, matched_pos, matched_neg)
        )
        if hasattr(group, "columns")
    ]
    for role, labels in labelled[1:]:
        if labels != labelled[0][1]:
            raise ValueError(
                f"column labels differ: {labelled[0][0]} has {labelled[0][1]}, {role} has "
                f"{labels}. Groups are compared column by column by position; use the "
                f"same columns in the same order in each."
            )
    # A set's order follows the per-process string hash, so its names landed on
    # columns read by position in a different order in every interpreter.
    if isinstance(columns, (set, frozenset)):
        raise TypeError(
            "columns is a set, whose order changes from one process to the next; "
            "pass the names as a list, in the groups' column order"
        )
    names = list(columns) if columns is not None else list(getattr(pos, "columns", []))
    pos, neg = _as_groups(pos, neg, what="unmatched: ")
    matched_pos, matched_neg = _as_groups(matched_pos, matched_neg, what="matched: ")
    # Every shape check runs before any column is indexed: the SMDs validate
    # their inputs, and the variance-ratio loop below indexes all four groups.
    smd_before = standardized_mean_differences(pos, neg, denominator=denominator)
    smd_after = standardized_mean_differences(
        matched_pos, matched_neg, denominator=denominator, reference=(pos, neg)
    )
    smd_before = _nan_where_not_finite(smd_before, pos, neg)
    smd_after = _nan_where_not_finite(smd_after, matched_pos, matched_neg)
    if not names:
        names = [f"x{j}" for j in range(pos.shape[1])]
    if len(names) != pos.shape[1]:
        raise ValueError(f"{len(names)} column names for {pos.shape[1]} confounds")
    ratios = []
    for j in range(pos.shape[1]):
        if _is_binary(pos[:, j], neg[:, j]):
            ratios.append(float("nan"))
            continue
        e = _exponent(matched_pos[:, j], matched_neg[:, j])
        v_neg = _variance(matched_neg[:, j], False, e)
        v_pos = _variance(matched_pos[:, j], False, e)
        # A nan variance divides to nan; only a true 0 is the "no spread" case.
        ratios.append(v_pos / v_neg if v_neg != 0 else float("inf" if v_pos > 0 else "nan"))
    return BalanceReport(
        columns=names,
        smd_before=smd_before,
        smd_after=smd_after,
        variance_ratio_after=ratios,
        n_positives_after=len(matched_pos),
        n_negatives_after=len(matched_neg),
        denominator=denominator,
    )
