"""Run a confound battery: for each confound, match on it and re-score.

Extracted from an internal matched-negatives script, whose
main() hardcoded the study in four separate places:

    CONFOUNDS = os.path.join(REPO, "results/aim3_control/confounds.tsv")
    ANCHOR    = 0.629
    KMER_COLS = [f"kmer3_{i}" for i in range(64)]
    CONFOUNDS_SPEC = {"gc": ["gc"], "expression": ["log_basemean"], ...}

-- input paths derived from __file__, the study's own baseline AUROC, and the
study's column schema. None of it was reachable from the command line, so the
module ran against exactly one dataset in exactly one repo layout. The logic in
between was general the whole time.

Here the caller passes the frame, the probabilities, the spec, and the anchor.
Nothing is read from disk and nothing is written to it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import InitVar, dataclass, field

import numpy as np
import pandas as pd

from ._checks import as_resamples, require_threshold
from .balance import BalanceReport, _shown_above, balance_report
from .matching import match_negatives
from .metrics import AurocCI, bootstrap_auroc, recovery, verdict


@dataclass(frozen=True)
class ConfoundResult:
    name: str
    ci: AurocCI
    recovery: float
    verdict: str
    n_positives: int
    n_matched_negatives: int
    match_complete: bool
    match_selective: bool
    unmatched_positions: list = field(default_factory=list)
    # None only on results built by hand; `evaluate_confound` always fills it.
    balance: BalanceReport | None = None
    # The |SMD| bar `balance` is judged at when the result is reported: the
    # `max_smd` the match was accepted at, or the conventional 0.1 when it was
    # only reported (`max_smd=None`). format_battery judged every result at a
    # fixed 0.1, so a match the caller accepted at 0.2 printed as IMBALANCED.
    # A setting, not a measurement, so an InitVar kept as a plain attribute
    # rather than a field: the same match accepted at another bar compares
    # equal, and the result's fields (and so its asdict record) are unchanged.
    smd_threshold: InitVar[float] = 0.1

    def __post_init__(self, smd_threshold: float) -> None:
        object.__setattr__(self, "smd_threshold", smd_threshold)


def _missing_or_infinite(score) -> bool:
    """None, NaN, pd.NA, NaT, or a float infinity: a score that ranks as nothing.

    Only scalars are judged. Every value this is True for already failed (or,
    for np.datetime64('NaT'), was silently ranked); anything else is left to
    the AUROC exactly as before, so a Decimal, a bool or a one-element list
    scores as it always did.
    """
    if np.ndim(score) != 0:
        return False
    if pd.isna(score):
        return True
    return isinstance(score, (float, np.floating)) and bool(np.isinf(score))


def evaluate_confound(
    df: pd.DataFrame,
    prob_map: Mapping,
    columns: Sequence[str] | str,
    anchor: float,
    *,
    name: str = "confound",
    id_column: str = "id",
    label_column: str = "label",
    recovery_threshold: float = 0.70,
    method: str = "nearest",
    caliper: float | None = None,
    max_smd: float | None = 0.1,
    smd_denominator: str = "pooled",
    require_complete_match: bool | None = None,
    require_selective_match: bool = True,
    bootstrap_n: int = 2000,
    seed: int = 42,
    max_ci_width: float | None = None,
) -> ConfoundResult:
    """Match negatives to positives on `columns`, then re-score on the matched pairs.

    `columns` is an ordered sequence of column names, or one name as a str. A
    set is refused: its order, and with it the order of the reported balance,
    changes from one process to the next.

    `max_smd` is the balance the match must reach before its AUROC means
    anything: above it the matched set is still confounded, and a classifier
    that separates it has survived nothing. None reports the imbalance in
    `.balance` instead of raising. A `caliper` is how balance is bought -- by
    dropping the positives that have no close negative -- so with one set an
    incomplete match is the design, not a failure: `require_complete_match`
    defaults to True without a caliper and False with one.

    Only matched positives are scored. 0.3.2 scored every positive against the
    fewer matched negatives, which put the unmatched positives -- the ones in the
    region the pool could not cover -- back into a comparison that claimed to be
    1:1 matched.

    `max_ci_width` is passed to `verdict`: an interval wider than it is reported
    as inconclusive. The default, None, never reports that.
    """
    if require_complete_match is None:
        require_complete_match = caliper is None
    if isinstance(columns, (set, frozenset)):
        raise TypeError(
            f"{name}: columns is a set, whose order changes from one process to the next; "
            f"pass the names as a list"
        )
    # Read once: a generator passed here was exhausted by the first list() of
    # it (the missing-column check), so the match then ran on zero columns. A
    # str is one name, not a sequence of them: list("gc") matched on columns
    # "g" and "c" where the frame had them.
    columns = [columns] if isinstance(columns, str) else list(columns)
    if not columns:
        raise ValueError(f"{name}: no columns to match on; there is nothing to control for")
    missing = [c for c in columns + [id_column, label_column] if c not in df.columns]
    if missing:
        raise ValueError(
            f"{name}: columns not in frame: {missing}. Present: {list(df.columns)[:12]}"
        )
    # A label held by two columns (pd.concat(axis=1) of two frames that both
    # carry an "id") makes df[label] a DataFrame: pandas then raised its own
    # AttributeError or reindex error, and a doubled confound was matched on
    # twice. Only the columns read here count; a doubled column that is not
    # read does not affect this evaluation.
    labels = list(df.columns)
    doubled = [c for c in dict.fromkeys(columns + [id_column, label_column]) if labels.count(c) > 1]
    if doubled:
        raise ValueError(
            f"{name}: column(s) {doubled} appear more than once in the frame. "
            f"Each confound, id and label column must be one column: which of the "
            f"copies is the real one cannot be guessed."
        )

    # Positives are the rows labelled 1 and negatives the rows labelled 0, so a
    # row labelled anything else -- NaN, 2, "1" -- was in neither group: left
    # out of the match and the evaluation alike, and nothing said so.
    stray = df[label_column][~df[label_column].isin([0, 1])]
    if len(stray):
        raise ValueError(
            f"{name}: {len(stray)} row(s) of '{label_column}' are neither 0 nor 1 "
            f"(e.g. {stray.unique()[:3].tolist()}). Such a row is neither a positive "
            f"nor a negative and would be left out of the match and the evaluation; "
            f"drop or relabel it first."
        )
    # A NaN max_smd reached balanced() as its `threshold`; refuse it by the name
    # the caller used, before the match is made.
    if max_smd is not None:
        require_threshold(max_smd, "max_smd")
    bootstrap_n = as_resamples(bootstrap_n, "bootstrap_n")

    pos = df[df[label_column] == 1]
    neg = df[df[label_column] == 0]
    if pos.empty or neg.empty:
        raise ValueError(
            f"{name}: need both classes; got {len(pos)} positive and {len(neg)} negative rows"
        )

    dupes = df[id_column][df[id_column].duplicated()].drop_duplicates()
    if len(dupes):
        raise ValueError(
            f"{name}: {len(dupes)} duplicate id(s) in column '{id_column}' "
            f"(e.g. {dupes.head(3).tolist()}). An id must name exactly one row: "
            f"probabilities are looked up by id and the evaluated set is rebuilt "
            f"by id, so a duplicate silently drags its twin into the evaluation "
            f"and the reported 1:1 design is not 1:1."
        )

    match = match_negatives(
        pos[columns].to_numpy(),
        neg[id_column].tolist(),
        neg[columns].to_numpy(),
        method=method,
        caliper=caliper,
    )
    if require_complete_match:
        match.require_complete()
    if require_selective_match:
        match.require_selective()
    if not match.matched_ids:
        raise ValueError(
            f"{name}: no positive found a negative"
            + (f" within caliper {caliper}" if caliper is not None else "")
            + "; there is nothing to evaluate"
        )

    matched_pos = pos.iloc[match.matched_positions]
    matched_neg = neg.set_index(id_column, drop=False).loc[match.matched_ids]
    balance = balance_report(
        pos[columns].to_numpy(),
        neg[columns].to_numpy(),
        matched_pos[columns].to_numpy(),
        matched_neg[columns].to_numpy(),
        columns=columns,
        denominator=smd_denominator,
    )
    if max_smd is not None:
        balance.require_balanced(max_smd, name=name)

    eval_ids = set(matched_pos[id_column].tolist()) | set(match.matched_ids)
    sub = df[df[id_column].isin(eval_ids)]

    unknown = [g for g in sub[id_column] if g not in prob_map]
    if unknown:
        raise ValueError(
            f"{name}: {len(unknown)} evaluated ids have no probability "
            f"(e.g. {unknown[:3]}). Scoring them as anything would invent data."
        )

    scores = [(g, prob_map[g]) for g in sub[id_column]]
    # A score that is not there went to scikit-learn, which said "Input
    # contains NaN." without naming the id; pd.NA and pd.NaT leaked float()'s
    # TypeError; and np.datetime64('NaT') among float scores was ranked. The
    # message spells out NaN, as every other entry point's refusal does: the
    # repr shows a float NaN as `nan`, and a caller (or a test) looking for
    # the NaN refusal searches for "NaN".
    absent = [(g, s) for g, s in scores if _missing_or_infinite(s)]
    if absent:
        raise ValueError(
            f"{name}: {len(absent)} evaluated ids have a missing or infinite probability "
            f"(NaN, None, NA, NaT or inf; e.g. {dict(absent[:3])!r}). "
            f"An AUROC cannot rank a value that is not there."
        )

    y = sub[label_column].to_numpy()
    p = np.array([s for _, s in scores])
    ci = bootstrap_auroc(y, p, n=bootstrap_n, seed=seed)

    return ConfoundResult(
        name=name,
        ci=ci,
        recovery=recovery(ci.point, anchor),
        verdict=verdict(ci, anchor, recovery_threshold, max_ci_width),
        n_positives=int((y == 1).sum()),
        n_matched_negatives=int((y == 0).sum()),
        match_complete=match.complete,
        match_selective=match.selective,
        unmatched_positions=list(match.unmatched_positions),
        balance=balance,
        **({} if max_smd is None else {"smd_threshold": max_smd}),
    )


def run_battery(
    df: pd.DataFrame,
    prob_map: Mapping,
    spec: Mapping[str, Sequence[str] | str],
    anchor: float,
    **kwargs,
) -> dict[str, ConfoundResult]:
    """Evaluate every confound in `spec`. Keys name the confound, values its columns.

    The first confound refused ends the battery, and the refusal opens with
    that confound's name.
    """
    if not spec:
        raise ValueError("spec is empty; there is nothing to control for")
    results = {}
    for name, cols in spec.items():
        try:
            results[name] = evaluate_confound(df, prob_map, cols, anchor, name=name, **kwargs)
        except (TypeError, ValueError) as e:
            # The matcher and the metrics are handed arrays, not a confound, so
            # their refusals ("neg_vecs has NaN...") cannot say which spec entry
            # they are about; only this loop knows. evaluate_confound's own
            # refusals already open with the name. A subclass is not one of this
            # package's refusals (prob_map is the caller's object, and may raise
            # its own), so it passes through as it is.
            if type(e) not in (TypeError, ValueError) or str(e).startswith(f"{name}: "):
                raise
            raise type(e)(f"{name}: {e}") from e
    return results


def battery_passes(results: Mapping[str, ConfoundResult]) -> bool:
    """True only if every confound came back robust.

    The source computed this over a hardcoded subset of its own confound names
    (`univariate + ["joint"]`), so a confound added to the spec was scored,
    printed, and then left out of the pass/fail decision. Here every result in
    the battery counts -- a confound you bothered to declare cannot be quietly
    excluded from the verdict it exists to inform.
    """
    if not results:
        raise ValueError("no results; an empty battery cannot pass")
    from .metrics import ROBUST

    return all(r.verdict == ROBUST for r in results.values())


def format_battery(results: Mapping[str, ConfoundResult], anchor: float) -> str:
    """The battery as text, one line per confound, then the overall pass or fail.

    `anchor` is the one the results were scored against. Another one is refused:
    it would head the table with a baseline the recoveries below it, and the
    verdicts, were not measured from.
    """
    for name, r in results.items():
        expected = recovery(r.ci.point, anchor)
        # Close, not equal: a recovery read back from a rounded table still is
        # this anchor's, to the 2 places printed below.
        if not abs(r.recovery - expected) <= 0.005:
            raise ValueError(
                f"{name}: recovery is {r.recovery:.4g}, but AUROC {r.ci.point:.4f} against "
                f"anchor {anchor:.4f} is a recovery of {expected:.4g}; pass the anchor the "
                f"results were scored against"
            )
    lines = [f"confound battery (anchor AUROC={anchor:.4f})", ""]
    for name, r in results.items():
        flag = (
            ""
            if r.match_complete
            else f"  [INCOMPLETE MATCH: {len(r.unmatched_positions)} positives left out]"
        )
        if not r.match_selective:
            flag += "  [VACUOUS CONTROL: whole pool used]"
        if r.balance is not None and not r.balance.balanced(r.smd_threshold):
            smd = _shown_above(r.balance.max_abs_smd_after, r.smd_threshold)
            flag += f"  [IMBALANCED: max |SMD| = {smd}]"
        lines.append(
            # !s: a battery may be keyed by any hashable (run_battery takes an
            # int or a tuple), and `{7:18s}` raised, losing every row.
            f"  {name!s:18s} AUROC={r.ci.point:.4f} "
            f"CI[{r.ci.lo:.4f},{r.ci.hi:.4f}] "
            f"recovery={r.recovery:.2f} npos={r.n_positives} "
            f"-> {r.verdict}{flag}"
        )
    lines += ["", f"BATTERY PASS: {battery_passes(results)}"]
    return "\n".join(lines)
