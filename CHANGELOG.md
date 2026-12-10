# Changelog

Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions: SemVer.

## [Unreleased]

### Fixed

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
