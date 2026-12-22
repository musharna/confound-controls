# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions: SemVer.

## [Unreleased]

### Changed

- **`dinucleotide_shuffle` (and so `knockout_span`) gives a different shuffle
  for a seed whose first attempt failed.** A retry reseeded from
  `seed + 7919 * k`, which is where the call for that seed starts, so seeds s
  and s + 7919 returned the same shuffle 78% of the time on the benchmark's
  14-mer (1.4% is chance), and consecutive seeds did not draw uniformly
  (p = 0.002). A null built from `range(n)` seeds with n > 7919 repeated most of
  its later draws. A failed attempt now goes on drawing from the call's own
  stream: 1.6%, and p = 0.80. A shuffle that succeeded on its first attempt is
  unchanged; the others are new draws, on random sequences 55% of shuffles at
  12 bases and 74% at 200 or more. Pin 0.4.0 to reproduce an ablation made with
  it.
- `format_battery` refuses an `anchor` its results were not scored against,
  naming the confound. It printed any anchor above recoveries and verdicts
  measured from another one: a result scored at 0.629 printed under 0.70 read
  "recovery=0.93", which against 0.70 is 0.60. A result built by hand needs a
  recovery that follows from its AUROC and the anchor, to within 0.005.

### Fixed

- `BalanceReport.require_balanced` says when a column has missing or infinite
  values. It said "matching did not balance 'gc': |SMD| = nan", which blames the
  match for a gap in the data. The report still shows nan for that column, and
  now also where an infinite value showed as inf (a one-row group, or the
  negatives with `denominator="positives"`).
- `propensity_logit`, and so `match_negatives(method="propensity")`, refused
  classes that overlap as separated once any one sample's fitted logit passed
  30, which a single extreme sample does. It now refuses when the samples short
  of 30 leave a coefficient undetermined, which is what separation does to
  them, ties on the boundary included. Against an exact linear-program test on
  36,000 generated data sets it refused every separated one and fitted every
  overlapping one. Fits that were accepted before are unchanged. An extreme
  sample still widens a caliper for every sample, as `caliper` is in standard
  deviations of the logit.
- Three outputs said less than they knew. `BalanceReport.format` printed the
  variance ratio 2 characters left of its label. `format_battery` rounded an
  |SMD| of 0.1004 to `[IMBALANCED: max |SMD| = 0.100]`, which reads as within
  the 0.1 bar; it now prints as many digits as it takes to read as over it.
  `match_negatives` and `propensity_logit` refuse differing confound counts
  naming `pos_vecs` and `neg_vecs`, not "positives" and "negatives".
- `run_battery` and `evaluate_confound` had no `max_ci_width`, so the
  `inconclusive` verdict the README offers "opt in via `max_ci_width`" could
  not be had from a battery. Both now take it and pass it to `verdict`. The
  default, `None`, reports exactly what was reported before.
- `run_battery` passed on the matcher's refusals (`matched only 1 of 5
  positives; ...`, `matching consumed the entire negative pool ...`,
  `neg_vecs has NaN or infinite values; ...`) without saying which confound of
  the spec they were about. A `TypeError` or `ValueError` refusal of a confound by
  `run_battery` now opens with the confound's name, e.g. `at: neg_vecs has NaN
  ...`. `evaluate_confound` called directly raises the text it always did.
- `evaluate_confound` and `run_battery` split a confound's columns given as a
  str into characters: `"gc"` was matched on columns `g` and `c` where the
  frame had them, silently, and otherwise refused as `columns not in frame:
  ['g', 'c']`. A str is now one column name.
- `evaluate_confound` and `run_battery` took a set of columns in hash order,
  so the order of the reported balance changed from one process to the next. A
  set is now refused with a `TypeError`, as `match_negatives` and
  `balance_report` refuse one; pass a list.
- `evaluate_confound(bootstrap_n=0)` was refused as `n must be at least 1
  resample`, naming an argument the caller had not passed. It is now refused
  as `bootstrap_n must be ...`, and before the match is made.
- `evaluate_confound`'s duplicate-id refusal printed integer ids as
  `[np.int64(3)]`; it now prints them as the caller wrote them, `[3]`.
- `AurocCI` accepted an interval outside [0, 1], such as one copied from a
  report in percent: `AurocCI(50, 45, 55)` constructed, and its own
  `excludes_chance` called that chance-level interval a result. Any field
  outside [0, 1] now raises `ValueError: AurocCI holds AUROCs, so point, lo
  and hi must lie in [0, 1]; ...` at construction. `verdict` of such an
  interval raised before and still raises, but now at construction with
  this message, not recovery's `auroc must be an AUROC ...`.
- `AurocCI` and `GroupedDelta` checked their invariant (finite values,
  `lo <= hi`) only in `__init__`, which `pickle.loads` does not call: a
  pickle written before the invariant existed loaded a swapped interval,
  which `verdict` called `inverted` and `confirm_knockout` confirmed. The
  invariant now also runs on load.
- `AurocCI` and `GroupedDelta` given `None` for a field (what SQLite hands
  back for a stored NaN) leaked numpy's `ufunc 'isfinite' not supported`
  `TypeError`; they now raise their own `needs finite values` `ValueError`.
- `recovery` (and so `ConfoundResult.recovery`) returned the anchor's numpy
  scalar type: a `float32` anchor read from an `.npz` gave a `float32`
  recovery, computed in float32 and refused by `json.dumps`; a `float64`
  one gave an `np.float64`. It now returns a Python `float`, computed in
  double precision.
- `bootstrap_auroc`, `paired_delta_auroc` and `ablation_control` (and so
  `incremental_validity`, `evaluate_confound` and `run_battery`) left their
  labels, scores and seed to scikit-learn and numpy, whose errors named the
  wrong argument or none. A scalar or a one-shot iterator leaked
  `TypeError: len() of unsized object`; a whole `predict_proba` matrix leaked
  `y should be a 1d array`, blaming the labels; a third label value leaked
  `multi_class must be in ('ovo', 'ovr')`; a NaN or infinite score or label
  leaked `Input contains NaN.`, and under
  `sklearn.set_config(assume_finite=True)` was ranked as a number and gave a
  confident result; a float seed leaked numpy's `Cannot cast scalar from
  dtype('float64')`. All three now share one check that refuses each by the
  argument's name, e.g. `p_base must be a sequence with one entry per
  sample, got a scalar 0.5`, `p must hold one entry per sample (a 1-D array
  or a single column); got shape (12, 2)`, `AUROC needs a binary y; got 3
  classes: [0, 1, 2]`, `p_augmented has NaN or infinite values` and `seed
  must be an integer, got float64 3.0`. A single `(n, 1)` column is still
  taken as one entry per sample, and `seed=None` is still passed to numpy.
  `grouped_delta_ci` and `incremental_validity` refuse a float seed by name
  too (`incremental_validity`'s was refused by scikit-learn as
  `random_state`), and `incremental_validity` refuses a NaN or infinite
  confound or feature by name whatever the scikit-learn config.
- `ablation_control`'s "only k of n resamples contained both classes"
  refusal now ends with `(n_pos=..., n_neg=...)`, as its two siblings' do.
- `assert_ablation_changed_input` refused a real ablation of a float input
  whose values were all below about `1e-8` (concentrations in molar, say) as
  "the ablated input is identical to the real input": `np.allclose`'s default
  absolute tolerance of `1e-8` is in the caller's units, so a full permutation
  or a change of sign at that scale read as no change, while the same values
  in larger units passed. The float comparison is now relative only
  (`rtol=1e-5`, `atol=0`); float noise relative to the values is still no
  change.
- `assert_ablation_changed_input` refused an object array of time-zone-aware
  `datetime`s that each moved one real hour across the autumn DST fold
  (01:30 EDT to 01:30 EST) as identical, because Python compares datetimes
  that share a `tzinfo` on the wall clock and ignores `fold`. Aware datetimes
  are now compared as instants, as pandas already did for its own
  tz-aware columns; a change of zone alone is still no change.

- `MatchResult.require_complete()` (and so `evaluate_confound(...,
  require_complete_match=True)`) said "the negative pool ran out" for every
  incomplete match, also when a caliper left positives unmatched with
  negatives still unused, which sent the caller to supply more negatives
  instead of widening the caliper. When negatives are unused the message now
  says how many, and that none is within the caliper; a pool that really ran
  out is reported exactly as before.
- `propensity_logit` did not check its arrays' shape: 1-D confounds were
  stacked as rows and leaked numpy's "operands could not be broadcast", and
  3-D confounds were refused as separation. Both are now refused as
  `pos_vecs and neg_vecs must both be 2-D`, the message `match_negatives`
  already gave.
- `sample_control_span` did not check `spans`. A real span written
  `(end, start)`, as BLAST reports a reverse-strand hit, was clear of nearly
  every start, so a control inside it came back `disjoint=True`; an empty
  span `(s, s)` blocked a control straddling it; and a bare `(start, end)`
  pair, `None` or BED strings leaked Python's own error, naming nothing, one
  draw into the caller's PRNG, so a corrected retry was not the clean run.
  `spans` is now read into `(start, end)` integer pairs with `start < end`
  before anything is drawn, and anything else is refused by name
  (`spans[0] is [20, 10), which is reversed; ...`). A negative `attempts` is
  refused as `dinucleotide_shuffle` refuses one (`attempts must be 0 or more,
  got -1`) instead of making one unreported fallback draw. Valid calls draw
  exactly as before.
- `match_negatives`, `propensity_logit`, `standardized_mean_differences`
  and `balance_report` (so `evaluate_confound` and `run_battery`), and
  `incremental_validity`'s confounds read a date or duration confound as
  the raw count of its numpy unit. A missing date or duration (NaT) became
  -9.2e18, a finite number, so it was matched, standardised and modelled
  instead of being refused as a missing confound; the same dates at two
  resolutions (days and seconds, or `incremental_validity`'s training
  seconds and test milliseconds) were compared as numbers 86400x or 1000x
  apart; and a time-zone-aware column, a frame that mixes a date column
  with a numeric one, or Python `datetime`/`timedelta` cells leaked
  `float()`'s `TypeError`. Times are now read as seconds since 1970-01-01
  UTC (an aware time as its instant), durations as seconds, and NaT as NaN,
  so a missing date is refused like a missing number. A duration in months
  or years, which has no length in seconds, now raises `TypeError: <name>
  holds durations in months ...`. Dates and durations given in one unit
  match exactly as before.
- `BalanceReport.format` sized the name column to the names alone, so when
  every name was shorter than the `confound` heading (the README's own `gc`)
  every value sat up to 6 columns left of its label. The name column is now
  at least as wide as its heading; a table with a name of 8 characters or
  more prints exactly as before.
- `BalanceReport.require_balanced` (and so `evaluate_confound`'s `max_smd`
  gate) quoted the largest SMD before matching of ANY column as the named
  column's own, and rounded the |SMD| after matching to 3 places, so 0.1004
  was refused as "|SMD| = 0.100 ... exceeds 0.1". Both numbers are now the
  named column's own, and the after-matching |SMD| gets as many places past 3
  as it needs to read as above the threshold.
- A `BalanceReport` (and so a `ConfoundResult`) with a 0/1 confound was
  unequal to its own pickle round trip and its own deterministic rerun: its
  variance ratio is NaN by design, and NaN != NaN. Two reports are now equal
  when every field is, NaN equal to NaN in the same place. The stored values
  are unchanged.
- `balance_report(columns=<set>)` put the names, in the set's per-process
  hash order, on columns read by position, so which confound was reported
  with which SMD changed between interpreter runs. A `set` or `frozenset` is
  now refused with a `TypeError`; pass a list.
- `standardized_mean_differences(reference=<array>)` unpacked the array by
  rows: two rows were compared as if they were the two groups (a silent SMD
  of -inf), any other count leaked `_as_groups()`'s `TypeError`. A
  `reference` that is not a 2-element tuple or list is now refused with a
  `TypeError` naming `reference`.
- The 2-D refusal of a balance input now names the group: `matched: neg:
  expected a 2-D (n_samples, n_confounds) array, got 3-D`, where it said only
  `expected a 2-D ...`.
- The benchmark's speed task (`bench/run.py`, `with_timeout`) aborted the
  whole run with `EOFError` when a competitor died without answering (OOM
  kill, segfault, `sys.exit`); it now records `died before reporting: killed
  by SIGKILL` (or the exit code) for that tool and goes on. Its 60 s kill
  stopped only the forked child, leaving the `Rscript` that MatchIt ran
  running and its temporary directory (with the input CSV) on disk; Ctrl-C
  left the child running and blocked exit until it ended; and a competitor
  that answered but kept a thread alive held the run past its budget. Each
  job now runs in its own process group with its own scratch directory; a
  stop sends SIGTERM (so the job's own cleanup runs), then SIGKILL to the
  group after 2 s, and the directory is removed in every case.
- `format_battery` flagged `[IMBALANCED]` at a fixed |SMD| of 0.1, whatever
  `max_smd` the match was accepted at, so a result `evaluate_confound` (or
  `run_battery`) accepted at `max_smd=0.2` printed as imbalanced beside its
  own passing gate. A result now carries the bar it was accepted at
  (`result.smd_threshold`, an init-only argument, not a dataclass field), and
  `format_battery` flags against that. With `max_smd=None`, and on a result
  built by hand, the bar is 0.1 as before. The result's fields, equality and
  `asdict` record are unchanged.
- `match_negatives` asked for O(n_pos**2) neighbours when negatives were tied
  on the confounds (a 0/1 flag, a batch label, any repeated row): every equal
  negative was its own KD-tree point, so positive i stepped past the i copies
  already taken, and 10,000 positives on a binary confound took ~15 s. The
  tree now holds each distinct negative once, with a count of free copies, and
  a positive takes the free copy listed first: one neighbour per positive on a
  tied confound. Which of several equal negatives is taken can therefore
  differ from 0.4.0, which followed scipy's internal tie order; the distances,
  and every match on negatives that are all distinct, are unchanged.
- `match_negatives` gave a different result for the same confound values in
  column-major memory order (a DataFrame's `.to_numpy()`,
  `np.asfortranarray`): numpy sums a contiguous column pairwise and a strided
  one row by row, so the standardised confounds, the propensity logits and
  then tie-breaks differed in the last bit. The standardisation now always
  reduces a row-major copy.
- `match_negatives` leaked Python's `TypeError: '>' not supported between
  instances of 'str' and 'int'` for a caliper given as a `str` (as read from a
  config file or command line), and took a one-element list or array as a
  caliper. A caliper that is not a real number now raises `TypeError: caliper
  must be a real number or None, got ...`; every real type it took before (a
  Fraction, a numpy scalar, a 0-d array) is still a caliper.
- `match_negatives` accepted the same id for two negatives and reported it
  matched twice, so a lookup by id could not tell them apart; it now raises
  `ValueError: neg_ids has duplicate ids [...]`. It also paired a `set` of ids
  with `neg_vecs` rows in hash order, so a matched id named a different
  negative in each process; a `set` or `frozenset` is now refused with a
  `TypeError`, and so is an id that cannot be hashed.
- `format_battery` raised Python's own `ValueError: Unknown format code 's'`
  (or a `TypeError`) for a battery keyed by anything but a `str`, so one
  `int`, `tuple` or `None` key lost the printout of every confound in the
  battery. `run_battery` and `evaluate_confound` already took such names.
  The name is now printed as `str(name)`; a `str` name prints exactly as
  before.
- `evaluate_confound` (and so `run_battery`) leaked pandas' errors when the
  frame held two columns with the same label, as `pd.concat(axis=1)` of two
  frames that both carry an `id` gives: `AttributeError: 'DataFrame' object
  has no attribute 'unique'` for a doubled id column, `cannot reindex on an
  axis with duplicate labels` for a doubled label column, and, for a doubled
  confound, a match on both copies refused only afterwards as `1 column
  names for 2 confounds`. It now raises `ValueError: <name>: column(s)
  ['id'] appear more than once in the frame ...`. Only the columns the
  evaluation reads are checked; a doubled column it does not read changes
  nothing.
- `evaluate_confound` handed a missing probability for an evaluated id to
  scikit-learn, which said `Input contains NaN.` without naming the id (a
  `None` score read as NaN too); `pd.NA` and `pd.NaT` leaked `float()`'s
  `TypeError`; and `np.datetime64('NaT')` among float scores was ranked, so
  the AUROC was computed on a value that is not there. A `None`, NaN,
  `pd.NA`, NaT or infinite probability on an evaluated id now raises
  `ValueError: <name>: k evaluated ids have a missing or infinite
  probability (NaN, None, NA, NaT or inf; e.g. {...})`, naming up to three. Only evaluated ids are
  checked: a missing score on a negative the match did not take changes
  nothing, as before. Every score that ranked before (a `Decimal`, a `bool`,
  a one-element list) ranks the same.
- `dinucleotide_shuffle` (and so `knockout_span`) accepted a NaN seed and
  gave a different shuffle from call to call: `random.Random` seeds a number
  from its hash, and since Python 3.10 a NaN hashes by object identity, so
  the result followed where the NaN sat in memory. Every NaN a number type
  can hold (float, numpy floats, complex, `Decimal` NaN and sNaN) is now
  refused with a `ValueError` naming `seed`, before any draw. Every other
  seed shuffles exactly as before; an infinity is hashed by value and stays
  reproducible.
- `dinucleotide_shuffle` (and so `knockout_span`) stopped on the first walk
  that kept the counts even when that walk was the input itself, so a span
  another draw reshuffles came back `changed=False` with attempts unspent and
  `require_changed()` blamed the sequence (seeds 2 and 3 of the README's
  `[8:20]` knockout, which the README counted as inert). A walk that rebuilds
  the input now ends the loop only when it is the one walk the counts allow
  (`"ACA"`, a homopolymer, `"ACG"*40 + "T"`); otherwise the next attempt is
  drawn. The
  README's inert-knockout figure is re-measured on `[10:20]`, and
  BENCHMARK.md notes the re-measured shuffle rows: draws are uniform over the
  valid sequences other than the input, which `bench/run.py` now scores.
- `dinucleotide_shuffle` reseeded each retry from `seed + 7919 * k` in float
  arithmetic for a float seed, which rounds back to the seed from about
  2**66 (and an infinity absorbs it), so every retry replayed the first
  attempt and a reshufflable sequence came back unchanged after 50 attempts.
  Nothing is added to a seed any more (see Changed), so a retry works for every
  seed `random.Random` takes.
- On Python 3.10 `dinucleotide_shuffle` handed any hashable seed to
  `random.Random`, which seeds it by `hash()` with a `DeprecationWarning`: a
  tuple seed followed `PYTHONHASHSEED` from one process to the next, and
  `np.int64(-1)` (hash -2) shuffled unlike -1. A numpy integer now shuffles
  exactly as the int it equals, and any other seed outside None, int, float,
  str, bytes and bytearray is refused with the `TypeError` Python 3.11+
  raises. Nothing changes on 3.11+.
- `dinucleotide_shuffle` walked each successor list with `pop(0)`, moving
  every remaining element on each step: O(n**2 / alphabet) for n bases. It
  now takes them from the end of the reversed list in the same order, so
  every shuffle is unchanged; 200 kb went from 0.83 s to 0.09 s on one host,
  and 1 Mb takes 0.45 s.
- `grouped_delta_ci` indexed families with one pass over every row per family
  (`flatnonzero(codes == k)`), O(rows x families): 4,000 unclustered rows
  scanned 16 million elements, 10**6 rows would scan 10**12. One stable
  argsort of `np.unique`'s codes now lists every family's rows in
  O(n log n). Each family's rows keep their row order, so every interval is
  unchanged to the bit (checked against the previous code on NaN, object,
  datetime and 2-D labels).

- `assert_ablation_changed_input` crashed on object input whose cells do not
  compare to a bool, whether or not the ablation had changed anything: a
  pandas string or nullable column with a missing value (`pd.NA`) leaked
  `TypeError: boolean value of NA is ambiguous`, and an object column of
  per-sample arrays (embeddings in a DataFrame) leaked numpy's `ValueError:
  The truth value of an array with more than one element is ambiguous`. A
  ragged list (token lists of different lengths) leaked numpy's
  "inhomogeneous shape" `ValueError`. Where numpy cannot compare object input
  in one call, it is now compared cell by cell: `pd.NA` is a missing value,
  missing on both sides counting as unchanged as NaN already did, and a cell
  holding two or more values is compared as an array by the same rules as a
  whole input (float error inside `np.allclose`'s tolerance is no change, NaN
  matches NaN). A ragged list becomes an object array of its rows. Input numpy
  could already compare gets the same answer as before, by the same single
  comparison.
- `grouped_delta_ci` resampled families by a different rule from the one it
  counted them by. `n_groups` and the mean come from `np.unique` over every
  element, but each family's rows were collected with `groups == label` and
  `np.where(...)[0]`. So a NaN family label (one family to `np.unique`, equal
  to nothing under `==`) crashed the first resample that drew it with a bare
  `KeyError: nan`; a 2-D input was resampled by row index, so a row holding
  two families was drawn for each and the interval was wrong (the mean and
  `n_groups` were right); and a 0-d input leaked numpy's `Calling nonzero on
  0d arrays is not allowed`. Families now come from `np.unique`'s own inverse
  over the flattened labels: all NaN labels are one family, every element is
  one observation whatever the shape, and a 0-d input is one observation.
  Every interval on 1-D labels, and on an `(n, 1)` column, is unchanged to
  the bit.
- `dinucleotide_shuffle` accepted a negative `attempts`, tried nothing, and
  returned `ShuffleResult(seq, changed=False, attempts=-1)`, whose
  `require_changed()` then said the shuffle failed "after -1 attempts". A
  negative budget now raises `ValueError: attempts must be 0 or more, got
  -1`. `attempts=0` still returns the input, reported as 0 attempts.
- `standardized_mean_differences` and `balance_report` (and so
  `evaluate_confound`'s balance check) gave wrong numbers for a confound in
  very large or very small units, because a variance squares the raw values.
  Above about 1e154 the squares overflowed: every SMD read 0.0, so a match
  that balanced nothing passed `max_smd`; the README's own case, a classifier
  that is nothing but the GC confound, came back `confound-robust` with GC in
  units of 2**540. Below about 1e-162 they underflowed and every SMD read
  +-inf; two groups of one huge equal value read nan; variance ratios read nan
  in place of a number. Each mean difference and each SD is now taken after
  dividing its groups' column by a power of two that fits them, which is
  exact, so every result on ordinary data is unchanged bit for bit.
- `standardized_mean_differences`, called directly on a group holding NaN
  beside a reference with no spread, returned +-inf (`copysign(inf, nan)`),
  and `balance_report` read a NaN variance in the matched negatives as a
  variance ratio of inf. Both are now nan: a group with NaN in it has no mean
  or variance to compare. (`evaluate_confound` was not affected:
  `match_negatives` refuses NaN first.)
- `verdict` (and so `evaluate_confound`, `run_battery` and
  `battery_passes`) called an interval lying wholly BELOW chance
  `confound-robust` whenever its point estimate recovered enough of the
  anchor's signal. The robust branch asked whether the interval excluded
  chance, which is true on either side of 0.5, and a percentile bootstrap can
  leave the point outside its own interval: `bootstrap_auroc([0, 0, 1, 0, 0,
  0], [4, 0, 3, 5, 2, 1], n=2, seed=2)` is `AurocCI(0.6, 0.2075, 0.4925)`, and
  against an anchor of 0.6 it read as robust and passed the battery. A robust
  result now needs `lo > 0.5`; this interval is `inverted`, as the README's
  verdict table says. **Behaviour change** only for intervals with `hi < 0.5`
  (previously robust when the point's recovery met the threshold); every
  other verdict is unchanged.
- `verdict` checked its `anchor` only after the `max_ci_width` cap, so an
  anchor that `recovery` refuses (NaN, infinite, outside [0, 1], or at or
  below 0.5) came back `inconclusive` for an interval wider than the cap and
  raised for a narrower one. It is now checked first, and raises whatever
  the interval.
  **Behaviour change** only for such anchors with a cap set, which
  `evaluate_confound` already refused (it computes `recovery` first).
- `bootstrap_auroc` given a scalar `y` or `p` leaked a bare `IndexError:
  tuple index out of range`. It now raises `TypeError: y must be a sequence
  with one entry per sample, got a scalar 1` (or `p ...`).
- `bootstrap_auroc`'s "only k of n bootstrap resamples contained both
  classes" refusal counted `y == 1` as positives and `y == 0` as negatives.
  scikit-learn scores the larger of the two labels as positive, so on
  `{-1, 1}` labels the message said `n_neg=0`, and on `{1, 2}` it reported
  the negatives as positives. It now counts the two labels scikit-learn
  scored. The message text is otherwise unchanged.
- `incremental_validity` refused a feature with more than one column as
  `train rows differ: confounds=50, feature=100`, a row count the caller's
  array does not have: it was flattened before the row check. It is now
  refused by its shape (`feature_train must hold one value per row (a 1-D
  array, a single column or a single row); got shape (50, 2)`). A 1-D
  feature, a single column and a single row are accepted as before.
- `paired_delta_auroc` (and so `incremental_validity`) counted `y == 1` and
  `y == 0` in its "too few replicates" refusal, so labels spelled `-1/1`,
  `1/2` or as strings were reported with a class count of 0 -- a refusal
  that blamed an absent class on data holding both. It now counts the two
  classes `roc_auc_score` scores (the larger label is the positive one);
  `0/1` and boolean labels read as before. A `y` with three or more classes
  is refused as `AUROC needs a binary y; got 3 classes: [0, 1, 2]` instead of
  with scikit-learn's `multi_class must be in ('ovo', 'ovr')`, which names an
  argument this function does not take; it was a `ValueError` before too.
- `dinucleotide_shuffle` (and `knockout_span`, which passes its seed on)
  crashed with Python's own `TypeError` (`can only concatenate str (not
  "int") to str`) when given a `str`, `bytes`, `bytearray` or `None` seed and
  the first attempt failed. `random.Random` takes these (a `bytearray` from
  Python 3.11), so the first attempt ran; the retry then added an integer to
  the seed. Such a seed is now
  turned into an integer by `random.Random` once, up front, and the retries
  work. A number seed retries exactly as before, so every existing int or
  float result is unchanged; a `str` seed that never needed a retry is
  unchanged too. On Python 3.10, whose `random.Random` also takes a numpy
  integer, one shuffles exactly as the same Python int, as before, and a
  narrow one such as `np.uint8(3)` no longer crashes the retry with
  `OverflowError: Python integer 7919 out of bounds for uint8`.
- Confound arrays with no columns, shape `(n, 0)`, are refused by
  `match_negatives`, `propensity_logit`, `standardized_mean_differences` and
  `balance_report` with a `ValueError` (`pos_vecs and neg_vecs have no
  confound columns; there is nothing to match on`). `evaluate_confound`
  already refused an empty column list, but the functions it calls did not:
  `match_negatives(method="nearest")` leaked scipy's `IndexError: Out of
  bounds on buffer access`, `method="propensity"` matched every positive at
  distance 0 on an intercept-only model (a complete, selective match on
  nothing), and `balance_report` returned a `BalanceReport` whose
  `.balanced()`, `.format()` and `.worst_column` raised numpy's own errors.
  **Behaviour change** for the propensity method and `balance_report`, which
  used to return a result here.
- `assert_ablation_changed_input` crashed when one input was float or complex
  and the other was not numeric: beside an object array (the same floats from
  a mixed-type DataFrame's `.to_numpy()`) it leaked numpy's `TypeError:
  ufunc 'isfinite' not supported for the input types`, and beside a `str` or
  datetime array a `DTypePromotionError`. The tolerant comparison now runs
  only when both inputs are numeric; any other pair is compared exactly, with
  a NaN on both sides counted as equal. So the same floats in an object array
  are refused as identical, and a `str` or datetime partner is a change.
- `recovery`, and so `verdict` and `evaluate_confound`, accepted a NaN or
  infinite anchor: the chance guard `anchor <= 0.5` is False for NaN. A NaN
  anchor, which is what recent scikit-learn's `roc_auc_score` returns when
  the labels hold a single class, gave `recovery` = nan and a confident
  verdict (`verdict(AurocCI(0.9, 0.85, 0.95), anchor=nan)` said `partial`),
  and an infinite anchor made every recovery 0, so no result could be
  robust. Found by #44's fuzz pass and fixed by the same check as the
  anchor entry below (#45): a NaN or infinite `auroc` or `anchor` raises
  `ValueError: anchor must be an AUROC, a finite number in [0, 1]; got
  nan. ...`. An anchor of `-inf` was already refused; it now gets this
  message instead of the above-chance one.
- `propensity_logit`, and so `match_negatives(method="propensity")`,
  standardised each confound by an SD computed from squared raw deviations:
  the defect #33 fixed in `method="nearest"` only. A confound that varied
  only below ~1e-162 squared to 0 and was dropped as constant, so every
  sample got the same logit and every positive matched at distance 0; one
  that varied above ~1e154 squared to inf, standardised to 0, and the fit was
  refused as "the confounds separate positives from negatives (almost)
  perfectly" when they overlapped. Both methods now share one
  standardisation in power-of-two units, and the logit is the same bits
  whatever power-of-two units the confounds are in. Inside the old working
  range the standardised values, and so the logits, are unchanged.
- A NaN, infinite or out-of-range anchor no longer produces a verdict.
  `recovery` checked only `anchor <= 0.5`, which is False for NaN, so a NaN
  anchor gave recovery NaN and `verdict` (and so `evaluate_confound`)
  returned `partial` for an interval that is `confound-robust` against the
  real anchor; an anchor given as a percentage (`62.9` for `0.629`) shrank
  recovery a hundredfold to the same `partial`. `recovery` now raises
  `ValueError: anchor must be an AUROC, a finite number in [0, 1]; got
  62.9. ...`, and the same for its `auroc` argument. **Behaviour change**:
  an anchor or AUROC that is NaN, infinite, below 0 or above 1 now raises
  (one below 0 already raised, with the "at or below chance" message).
- A NaN threshold is refused by name instead of deciding every result the
  same way: `recovery_threshold` and `max_ci_width` of `verdict`,
  `max_ci_width` of `ablation_control`, `paired_delta_auroc` and
  `incremental_validity`, `max_smd` of `evaluate_confound`, and `threshold`
  of `BalanceReport.balanced` / `require_balanced`. Every comparison with
  NaN is False, so a NaN `recovery_threshold` made nothing robust, a NaN
  `max_ci_width` silently turned the width cap off, and a NaN `max_smd`
  raised "the matched set is still confounded" over a balanced match.
  **Behaviour change**: these calls now raise `ValueError: max_ci_width is
  NaN; ...`.
- `match_negatives`, `incremental_validity` and `grouped_delta_ci` asked only
  an argument's dtype whether it was complex, so an object array holding
  numpy complex scalars (what `DataFrame.to_numpy()` gives for a complex
  column beside a bool one) was cast to its real part with only a
  `ComplexWarning`, and one holding Python `complex` leaked the cast's bare
  `TypeError`. They now look at each cell, as `propensity_logit` and
  `balance_report` already did, and raise `ValueError: pos_vecs is complex;
  casting it to float would drop the imaginary part`.
- `evaluate_confound` (and so `run_battery`) silently left out every row
  whose label was neither 0 nor 1 -- NaN, 2, -1 -- from both the match and
  the evaluation. It now raises `ValueError: gc: 3 row(s) of 'label' are
  neither 0 nor 1 (e.g. [nan]). ...`. **Behaviour change**: a frame with
  unlabelled or extra-class rows must have them dropped first. 0/1 labels
  stored as bool, float, any integer type or pandas' nullable `Int64` are
  accepted as before.
- `match_negatives(method="propensity")` and `propensity_logit` silently
  ignored any confound holding a NaN or an infinity (#39). The column's
  standard deviation came out NaN, the model dropped it as if it were
  constant, and every positive was matched at distance 0 on an
  intercept-only model: a complete, selective match on nothing. Both now
  raise a `ValueError` naming the argument (`neg_vecs has NaN or infinite
  values; a missing or infinite confound cannot be matched on`).
  `method="nearest"` already failed on such input, with scipy's KD-tree
  error; it now raises the same named `ValueError`. **Behaviour change**
  for non-finite confounds with `method="propensity"`: a call that used to
  return a match now raises. Through `evaluate_confound`, the same applies
  to a confound column with a missing value.
- Position and count arguments are now checked to be integers at the entry
  point, by name (#39): `start` and `end` of `knockout_span`; `length`,
  `total` and `attempts` of `sample_control_span`; `attempts` of
  `dinucleotide_shuffle`; `n` of `bootstrap_auroc`, `ablation_control`,
  `paired_delta_auroc` and `grouped_delta_ci` (so `bootstrap_n` of
  `evaluate_confound` and `n` of `incremental_validity` too); and
  `min_groups` of `grouped_delta_ci`. A float such as `2.0` used to reach a
  slice or `range()` and leak Python's own `TypeError` (`slice indices must
  be integers ...`), which names neither the argument nor the function; it
  now raises `TypeError: start must be an integer, got float 2.0; positions
  and counts are not rounded or truncated`. Python ints, numpy integer
  scalars and 0-d integer arrays are accepted as before. **Behaviour
  change** where a float used to be accepted silently: `sample_control_span`
  with a numpy rng returned `ControlSpan(length=2.5)` for `total=2.5` and
  drew from a truncated range for a float `length`, and `grouped_delta_ci`
  took a float `min_groups`; these now raise. Seeds are not checked here:
  each PRNG already decides what it accepts as a seed.
- `grouped_delta_ci` did not refuse `n < 1`, unlike its three sibling
  bootstraps, and leaked an `IndexError` from `np.percentile([])` (#39). It
  now raises `ValueError: n must be at least 1 resample, got 0`.
- `sample_control_span` with an `rng` that is none of
  `numpy.random.Generator`, `numpy.random.RandomState` or `random.Random`
  leaked a bare `AttributeError: ... has no attribute 'randint'` (#39). It
  now raises a `TypeError` naming the three supported kinds.

- `AurocCI` and `GroupedDelta` accepted any three numbers as an interval
  (#16), and the verdicts built on them classified whatever they were given.
  A real 0.45-0.60 AUROC interval passed with its bounds swapped read as
  `inverted` instead of `confound-driven` (and slipped under any
  `max_ci_width`, its width being negative); an all-NaN interval, which is no
  measurement at all, read as `confound-driven`, and one with an infinite
  point (`AurocCI(inf, 0.6, 0.9)`) as `confound-robust`; a knockout interval
  of -0.10 to 0.40 passed swapped, or one with an infinite mean, was
  `confirmed` by `confirm_knockout`. Both now raise a `ValueError` at
  construction when `lo > hi` or any of the three values is NaN or infinite
  (`AurocCI needs finite values with lo <= hi; got ...`). `grouped_delta_ci`
  reached the same hole from its input: one `inf` score came back as
  `GroupedDelta(inf, 4.84375, nan)`, which `confirm_knockout` confirmed, and
  one NaN came back all-NaN; it now refuses NaN or infinite `real` or `ko` by
  name (`real has NaN or infinite values; ...`) before resampling.
  **Behaviour change** only for hand-built intervals with `lo > hi` or a
  non-finite value, and for non-finite scores passed to `grouped_delta_ci`:
  `bootstrap_auroc` already refused non-finite scores (scikit-learn does), a
  zero-width interval (`lo == hi`) is still accepted, and so is a point
  estimate outside its interval, which a percentile bootstrap can produce.
- `standardized_mean_differences` and `balance_report` accepted complex
  confounds and compared only their real part (#16). Their
  `np.asarray(..., dtype=float)` cast drops the imaginary part with nothing
  but a numpy `ComplexWarning`, so positives that differed from the negatives
  only in the imaginary part were reported as balanced (SMD 0.0); Python
  `complex` values in an object array leaked the cast's bare `TypeError`.
  They now raise a `ValueError` naming the group (`pos is complex; ...`,
  prefixed `reference: `, `unmatched: ` or `matched: ` where the group is one
  of a pair), before the cast, for a complex array and for complex values in
  an object array, as `propensity_logit` does. **Behaviour change** for
  complex input only: a call that used to return a report (with a
  `ComplexWarning`) now raises. Real-valued input of any dtype is unaffected.
  Through `evaluate_confound`: a complex column was already refused by
  `match_negatives`; an object column holding complex values, which
  `match_negatives` casts to its real part, used to return a result and now
  raises at the balance check (`unmatched: pos is complex; ...`).
- README: the opt-out from the vacuous-control refusal said
  `require_selective_match=False` was enough, but since 0.4.0 the balance
  check refuses the README's own GC example as well; it now names
  `max_smd=None` too. The `caliper=0.1` example quoted a bootstrap interval
  (`CI[0.4350,0.5652]`) that no released version produces on that data; it now
  shows the line `format_battery` prints (`CI[0.4343,0.5681]`). Documentation
  only; the code is unchanged.
- `balance_report` read every group by column position but took its column
  names from `pos` alone (#16). A `neg`, `matched_pos` or `matched_neg`
  DataFrame with the same columns in another order was compared against the
  wrong confound under the positives' label, silently: on one test set the
  first confound's SMD read 5.04 instead of 0.17. It now raises a
  `ValueError` naming both groups and their labels when the DataFrames passed
  disagree on their column labels or order. **Behaviour change** for such
  input only: a call that used to return a misaligned report now raises.
  Frames that agree, plain arrays, and a frame mixed with arrays (which carry
  no labels to check) are unaffected; `evaluate_confound` passes arrays.
- `balance_report` raised a bare `IndexError` when `pos`, `neg`,
  `matched_pos` and `matched_neg` did not all have the same number of confound
  columns, or when a group was empty (#18). It now raises a `ValueError` that
  names the pair at fault (`unmatched:` / `matched:`) before indexing any
  column. `standardized_mean_differences(..., reference=...)` now checks the
  reference too: a reference wider than the compared groups was silently cut
  to its first columns, a narrower one raised `IndexError`, and an empty one
  returned `inf`.
- `ablation_control` leaked a bare `IndexError` when `n <= 0`, or when `n=1`
  and that one resample missed a class (#16): the "too few replicates" bar was
  `n // 2`, which is 0 at `n=1`. It now raises `ValueError` for `n < 1`, and
  refuses any run where fewer than half of the `n` resamples held both classes.
  **Behaviour change** for odd `n` only: exactly `n // 2` usable resamples
  (e.g. 2 of 5) used to pass and now raises. The default `n=2000` is unaffected.
- `paired_delta_auroc` (and so `incremental_validity`) had the same defect as
  `ablation_control` (#16): with `n <= 0`, or `n=1` and a lone resample that
  missed a class, it leaked a bare `IndexError` from `np.percentile` of an
  empty list. It now raises `ValueError` for `n < 1`, and refuses any run where
  fewer than half of the `n` resamples held both classes. **Behaviour change**
  for odd `n` only: exactly `n // 2` usable resamples (e.g. 4 of 9) used to
  pass and now raises. The default `n=2000` is unaffected.
- `incremental_validity` accepted complex confounds or features and analysed
  only their real part (#16). Its `np.asarray(..., dtype=float)` cast drops
  the imaginary part with nothing but a numpy `ComplexWarning`, so both models
  were fitted and scored on numbers the caller never passed: a feature whose
  signal sat in its imaginary part was reported as `no-added-signal`.
  scikit-learn, and so `paired_delta_auroc`, refuses complex data. It now
  raises a `ValueError` naming the argument, before the cast. **Behaviour
  change** for complex input only: a call that used to return a result (with
  a `ComplexWarning`) now raises. Real-valued input of any dtype is unaffected.
- `dinucleotide_shuffle` accepted any sequence type, though it only works on a
  `str` (#16). It joins its walk into a `str` and compares dinucleotide counts
  with the input's, so a tuple of bases never matched its own counts: every
  attempt was discarded and it came back unchanged (`changed=False`,
  `attempts=50`) on every seed, which `require_changed()` blamed on the
  sequence, and `knockout_span` on a tuple was always inert. A list, numpy
  array or bytes raised an unrelated `TypeError` mid-shuffle, or came back
  unchanged when every draw was rejected. It now raises `TypeError` naming the
  type before anything else. **Behaviour change** for non-`str` input only:
  every call now raises this `TypeError`, including those that used to return
  an unchanged result (always for a tuple or any non-`str` shorter than 3, and
  for a list, array or bytes whenever every draw was rejected). `str` input,
  subclasses such as `numpy.str_` included, is unaffected: every seeded
  shuffle is identical.
- `assert_ablation_changed_input` let two identical inputs through when they
  held a missing value outside a float or complex array (#16): NaT in a
  datetime or timedelta array, or a NaN in an object array, which is how
  pandas stores a missing value in an object column. The float path already
  matched NaN to NaN; the path for every other dtype compared with `==`, and
  a missing value is unequal to itself, so the inert ablation the guard
  exists to refuse read as a change. A position missing on both sides now
  counts as equal there too. **Behaviour change** for such input
  only: a call that used to return now raises `ValueError`. Input with no
  missing value, and float or complex input, are unaffected. Structured
  dtypes and numpy's `StringDType` keep the old comparison.
- `propensity_logit` accepted complex confounds and fitted only their real
  part (#16). Its `np.asarray(..., dtype=float)` cast drops the imaginary
  part with nothing but a numpy `ComplexWarning`, whether the array is complex
  or an object array (a DataFrame with a bool column and an object column,
  say) holds numpy complex scalars. Confounds whose imaginary part alone
  separated the classes got the moderate fit of their real part, while the
  same numbers as two real columns are refused as separated. It now raises a
  `ValueError` naming the argument, before the cast, for a complex array and
  for complex values in an object array. **Behaviour change** for complex
  input to `propensity_logit` only: a call that used to return logits (with a
  `ComplexWarning`) now raises, and Python `complex` values in an object
  array, which leaked the cast's bare `TypeError`, now raise this
  `ValueError`. Real-valued input of any dtype, object arrays included, gives
  the same logits, bit for bit. `match_negatives(..., method="propensity")` is
  unchanged: it still casts complex input to its real part itself, before it
  calls `propensity_logit`.
- `grouped_delta_ci` had the same defect (#16): complex `real` or `ko` scores
  went through `np.asarray(..., dtype=float)`, which keeps only the real part
  with nothing but a numpy `ComplexWarning`, so the interval described numbers
  the caller never passed. A knockout effect of `0.5j` on every row came back
  as `mean = lo = hi = 0.0`, i.e. no effect. It now raises a `ValueError`
  naming the argument, before the cast. **Behaviour change** for complex input
  only, even when every imaginary part is zero: a call that used to return a
  result (with a `ComplexWarning`) now raises. Real-valued input of any dtype
  is unaffected.
- `match_negatives` (and so `evaluate_confound` and `run_battery`) accepted
  complex confounds and matched on their real part only (#16). Its
  `np.asarray(..., dtype=float)` casts drop the imaginary part with nothing
  but a numpy `ComplexWarning`, so the pairs and distances, and any verdict
  built on them, came from numbers the caller never passed, by either method.
  It now raises a `ValueError` naming the argument (`pos_vecs` or
  `neg_vecs`), before the cast, as `incremental_validity` does. **Behaviour
  change** for complex input only: a call that used to return a match (with a
  `ComplexWarning`) now raises. So does a complex array whose imaginary parts
  are all 0, and a nested list of Python complex numbers, which used to raise
  numpy's `TypeError`. Real-valued input of any dtype is unaffected.
- `match_negatives` (`method="nearest"`, the default) treated a confound as
  constant when its deviations from the mean were all below ~1e-162, and
  dropped it when they reached ~1e154 (#16). Its standard deviation squares
  each deviation, and the squares underflowed to 0 (`sd == 0`: the column
  stayed in raw units, where its distances vanish) or overflowed
  (`sd == inf`: every standardised value became 0). So a confound's units
  decided whether it was matched on at all. Each column is now standardised
  in units of the largest power of two at or below its largest deviation, a
  scale in which the standard deviation stays in range and is 0 only when
  every deviation is. **Behaviour change** only where the squared
  deviations, or their sum, left the normal float range (deviations below
  ~1e-154, or from roughly 1e152 up to the float maximum): such a column is
  now standardised like any other. Every other input gives the same match as
  before (bit-identical on 4,000 seeded random inputs at scales from 1e-150
  to 1e150).
- `bootstrap_auroc` (and so `evaluate_confound` and `run_battery`, through
  `bootstrap_n`) had the same defect as `ablation_control` and
  `paired_delta_auroc` (#16): with `n <= 0`, or `n=1` and a lone resample that
  missed a class, it leaked a bare `IndexError` from `np.percentile` of an
  empty list. It now raises `ValueError` for `n < 1`, and refuses any run where
  fewer than half of the `n` resamples held both classes. **Behaviour change**
  for odd `n` only: exactly `n // 2` usable resamples (e.g. 4 of 9) used to
  pass and now raises. The default `n=2000` is unaffected.
- `evaluate_confound` (and so `run_battery`) leaked a bare `IndexError` from
  the KD-tree when `columns` was empty, and when it was a generator: the
  missing-column check exhausted the generator with its own `list(columns)`,
  so the match ran on zero columns. `columns` is now read once, and an empty
  one raises `ValueError` ("`<name>`: no columns to match on; there is nothing
  to control for"). **Behaviour change**: a generator of column names now
  evaluates exactly like the same names in a list, where it used to raise.
  A non-empty list or tuple gives the same result as before.
- `propensity_logit`, and so `match_negatives(method="propensity")`,
  `evaluate_confound` and `run_battery`, refused data holding a constant
  confound column whose value does not average to itself in floating point
  (twelve copies of `0.1`, say), with "the propensity model did not converge:
  ... or are collinear". The column was judged constant by its computed SD,
  which the mean's rounding made nonzero, so it was kept beside the
  intercept. A column is now constant when its values are equal, and is
  dropped as a constant of any other value already was. `method="nearest"`
  gave the right match before and gives the same one now.
- `match_negatives` and `propensity_logit` mishandled a confound whose values
  are finite but whose column sum, or a deviation from its mean, is past the
  largest float (values from about 1e307, e.g. 256 values near 2**1020):
  `method="nearest"` leaked scipy's `ValueError: data must be finite`, and
  `method="propensity"` dropped the column as if constant and matched every
  positive at distance 0 on an intercept-only model, silently. Each column is
  now standardised in units of a power of two near its largest value, where
  neither overflows. Every other input gives the same match and the same
  logits, bit for bit (4,000 seeded random inputs at scales from 1e-150 to
  1e150).
- Through `evaluate_confound` and `run_battery`, an object column holding
  complex values (see the `match_negatives` entry on complex cells above) is
  now refused at the match, with `pos_vecs is complex; casting it to float
  would drop the imaginary part`, where it used to be refused later, at the
  balance check (`unmatched: pos is complex; ...`). The exception type is
  unchanged.
- `match_negatives(method="propensity", caliper=float("inf"))` matched no
  positive at all, and reported `caliper=nan`, when every propensity logit
  was equal (every confound constant): the caliper is `caliper * SD(logit)`,
  and `inf * 0` is `nan`, which no distance is within. Through
  `evaluate_confound` this read as "no positive found a negative within
  caliper inf". An infinite caliper now excludes nothing, as it already did
  for `method="nearest"` and for logits with any spread.
- `propensity_logit` given 2-D groups with different numbers of confound
  columns leaked numpy's `np.vstack` error ("all the input array dimensions
  except for the concatenation axis must match exactly"). It now raises the
  `ValueError` `match_negatives` already raised for this input (`confound
  count differs: positives have 2, negatives have 1`).
- `incremental_validity` reported a predictive feature (or confound) as
  `no-added-signal` when its values were below ~1e-162 or above ~1e154 in
  magnitude: `StandardScaler` squares raw deviations, so the variance
  underflowed to 0 (column left unscaled) or overflowed to inf (column
  zeroed). Each column is now first divided by a power of two, which is
  exact, so results for ordinary data are unchanged bit for bit and a
  feature in 2**-560 or 2**520 units gives the same result as in its own.
- `incremental_validity` leaked scikit-learn's `Found input variables with
  inconsistent numbers of samples` for a `y_train` whose length differs from
  the training rows, and its `Found array with 0 feature(s)` for confound
  arrays with no columns. It now raises `ValueError: train rows differ:
  confounds=20, y_train=19` and `ValueError: X_train_confounds has no columns
  (shape (60, 0)); ...` respectively.
- The benchmark (`bench/run.py`, `bench/matchit.R`): `matchit.R` built its
  formula with `reformulate()`, which parses the names it is given, so a
  treatment or covariate column name ran as R code in `Rscript`, and the
  covariates travelled as one comma-joined argument, so a column named
  `a,b` was matched as the two columns `a` and `b`. Each name now goes to
  R as its own argument and becomes a symbol, never code; the lalonde match
  is unchanged (same 184 pairs, balance and distances). `--seeds 0` (or
  less) ran every task and then died in the report before writing
  `results.json`; it is now refused by argparse (exit 2). A competitor that
  raised anything but `ImportError` on import (a numpy ABI `ValueError`)
  aborted the whole run, and a `bench/.venv-mlconfound` whose install had
  failed was scored as available and killed the run after task 1; both are
  now reported as not run, with the error. `read_fasta` kept a UTF-8 byte
  order mark, so a BOM-saved FASTA's header was read as sequence.
- `grouped_delta_ci` leaked numpy's `TypeError: '<' not supported between
  instances of 'NoneType' and 'str'` (or `'float' and 'str'`, `'NoneType'
  and 'int'`) for a missing group label among str or int labels: a `None`,
  or the NaN pandas reads from an empty text cell. `np.unique` sorts the
  labels, and a missing one cannot be ordered against the rest. Every
  missing label is now one family, sorted last, as a NaN in a float label
  array already was; labels with nothing missing give the same interval to
  the bit.
- `grouped_delta_ci` refused finite scores near the float maximum (ten
  deltas of `1e308`, say) as `GroupedDelta needs finite values ...; got
  mean=inf, lo=nan, hi=nan`: numpy takes a mean as a sum divided by the
  count, and the sum overflowed. A mean whose sum could overflow is now
  taken on the deltas scaled by a power of two, which is exact; every other
  mean is unchanged to the bit.
- `dinucleotide_counts` leaked Python's `TypeError: unhashable type:
  'list'` for a list or array sequence, and counted a tuple or `bytes` by
  tuple or bytes keys. It now refuses a non-`str` `seq` with the
  `TypeError` `dinucleotide_shuffle` already raised (`seq must be a str,
  got list; ...`).

## [0.4.0] - 2026-09-18

### Fixed

- **A complete, selective match that balanced nothing was scored as a valid
  control.** With a pool larger than the positive set, greedy 1:1 matching runs
  out of nearby negatives and pairs the remaining positives with distant ones.
  On 300 positives and 900 negatives with a score that was only GC, matched on
  GC, 0.3.2 returned `confound-robust` (AUROC 0.807, battery PASS).
  `evaluate_confound` now computes the standardized mean difference of every
  matched column and raises above `max_smd` (default 0.1). **Behaviour
  change:** a battery that ran before can now raise; pass a `caliper`, or
  `max_smd=None` to get the old scoring with the imbalance reported.
- An incomplete match was scored with ALL positives against the fewer matched
  negatives, putting the unmatched positives back into a comparison reported as
  1:1. Only matched positives are scored now; `n_positives` is that count.

### Added

- `caliper=` on `match_negatives`, `evaluate_confound` and `run_battery`:
  positives with no unused negative within that many standard deviations are
  left unmatched and reported. With a caliper set, `require_complete_match`
  defaults to False.
- `method="propensity"`: match on the logit of an unpenalised logistic
  propensity score, highest first. Checked against R's MatchIt 4.5.5 on the
  `lalonde` data (`tests/data/`): logits agree to 1e-7, the 184 pairs are
  MatchIt's up to exact ties, post-match SMDs agree to six decimals. The fit is
  a Newton iteration in numpy, and raises when the confounds separate the
  classes instead of returning a diverged score.
- `standardized_mean_differences`, `balance_report` / `BalanceReport` (SMD before
  and after against one yardstick, variance ratios, `require_balanced`),
  `propensity_logit`. `ConfoundResult.balance`; `MatchResult.matched_positions`,
  `.distances`, `.caliper`. `format_battery` prints `[IMBALANCED: max |SMD| = …]`
  and how many positives an incomplete match left out.

## [0.3.2] - 2026-09-16

First PyPI release.

### Added

- Packaging for PyPI: project URLs, classifiers, keywords; `CITATION.cff`.
- CI (`ci.yml`): tests on Python 3.10–3.13, ruff lint + format check, build +
  `twine check`. The repo had no `.github/workflows` at all despite 60 tests
  (independent review panel, 2026-09-15).
- Tag-driven release workflow (`release.yml`) using PyPI Trusted Publishing.

## [0.3.1] - 2026-09-02

Licence (GPL-3.0-or-later) and provenance wording. See git history for the
extract-and-leave-source-alone origin of this package.
