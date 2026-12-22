# Benchmark against other tools

confound-controls claims to answer "did this classifier learn the signal, or a
confound?" by matching negatives to positives on the confound and re-scoring,
and to refuse when the match cannot answer: a negative pool no bigger than the
positive set (a vacuous control) or a match that left the confound imbalanced.
It also claims to reproduce R's MatchIt on lalonde, and ships a dinucleotide
shuffle that reports when it could not change a sequence. Before this file,
the only outside comparison was MatchIt's stored output in `tests/data`.

This benchmark runs the closest current alternatives on the same inputs and
scores every tool against an answer fixed before any tool runs.

## Reproduce

```bash
bash bench/run.sh                 # about 25 minutes on one core
bash bench/run.sh --quick         # 2 seeds, smallest sizes; a smoke run
bench/.venv/bin/python bench/run.py --render-only   # tables from bench/results.json
```

`bench/setup.sh` builds two environments with uv (`bench/.venv`,
`bench/.venv-mlconfound`) from `bench/requirements*.txt`; nothing in
`pyproject.toml` or `uv.lock` changes. R 4.3.3 and MatchIt 4.5.5 came from
Ubuntu's apt (`r-base-core r-cran-matchit`); without them the MatchIt rows are
reported as not run. The run writes `bench/results.{json,csv,md}` and the block
between the markers below. Timings are from one run on one container and will
differ elsewhere; the correctness columns are seeded and should not.

## Tools

| job | tool | version | installed from |
|---|---|---|---|
| this repo | confound-controls | 0.4.0 | this checkout |
| matching + balance (reference) | MatchIt (R) | 4.5.5 | Ubuntu apt |
| matching + balance | causalml `NearestNeighborMatch` | 0.18.0 | PyPI |
| matching + balance | psmpy | 0.3.16 | PyPI |
| does the model depend on a confound | mlconfound `partial_confound_test` | 0.21.3 | PyPI, own environment |
| dinucleotide shuffle | ushuffle | 1.1.3 | GitHub source at a pinned commit |

Install problems, each worked around and recorded in the requirements files:

- causalml 0.18.0's default propensity model raises `TypeError` on
  scikit-learn 1.10 (it passes `penalty=` to `LogisticRegressionCV`), so the
  main environment pins scikit-learn 1.9.1.
- mlconfound pins pygam 0.8.0, which fails on scipy 1.14 or newer; causalml
  requires scipy 1.16 or newer. mlconfound therefore runs in its own
  environment (scipy 1.13.1) through `bench/mlconfound_worker.py`. It also
  imports `pkg_resources`, so that environment pins setuptools below 81.
- ushuffle's PyPI sdist (1.1.2) does not compile on Python 3.10 or 3.12 here
  (generated C from an old Cython). The same project built from its
  repository compiles and is what ran.

Not benchmarked, with the reason (no result is claimed for any of them):

- pysmatch 2.3.0 and dinuc-shuf 0.1.0b1 install here. They were left out to
  keep to the closest two or three tools per job: pysmatch covers the same
  ground as psmpy and causalml, and dinuc-shuf works on one-hot arrays, not
  strings.
- MatchIt's other methods (optimal, full, genetic, exact) and the R packages
  cobalt and optmatch were not run. Only nearest-neighbour matching is
  compared.

## How each task is scored

1. **Classifier level.** Four synthetic scenarios built with the repo's own
   fixtures (`tests/test_battery._frame`, `tests/test_balance.confounded_frame`),
   10 seeds each. The score is built from the confound only, the label only,
   or both, so two answers are known in advance: does the signal survive a
   control for the confound, and do the predictions depend on the confound
   beyond the label. The matching tools answer the first question. Each tool
   picks its pairs, then this repo's `verdict()` is applied to a bootstrap
   AUROC on those pairs, so that only the matching differs between rows. The
   other tools do not produce a verdict themselves. mlconfound answers the
   second question and is scored on that. The "no control" row is the
   scorer's negative control: it must come out wrong whenever the signal is
   the confound.
2. **lalonde.** Public data. The known answer is MatchIt's output stored in
   `tests/data`, and the run first checks that MatchIt run live still
   reproduces it. Each tool is run once with its own propensity model and
   once fed MatchIt's logit, which separates the model from the matcher.
3. **Shuffle.** Inputs are the repo's fixtures plus a public 9,609 bp plasmid
   (`bench/data`). Correct means exact dinucleotide counts and the same first
   and last base. For a 14-mer, every valid output is enumerated, and the
   draws are tested for a uniform spread over that set.
4. **Speed.** Time to match one confound at three sizes. Each run is killed
   after 60 s.

## Summary

**Where confound-controls is right and others are not.** On the two
scenarios where the classifier is nothing but the confound, MatchIt's
default (no caliper) leaves the confound imbalanced (median |SMD| 0.96 to 1.40
after matching) and calls the classifier robust or partial in 20 of 20 runs.
psmpy's default does the same in 10 of 10 imbalance runs and crashes in all
10 vacuous ones. MatchIt with a 0.2 SD caliper is still wrong in 5 of 10
imbalance runs (|SMD| 0.13 left, and nothing checks it). confound-controls
returned no wrong verdict in 80 runs. Its default refuses both confound-only
scenarios, with a message naming the reason. With `caliper=0.2`, the setting
its refusal suggests, it is right in 20 of 20 confound-only runs and 40 of 40
overall.
On lalonde it reproduces MatchIt: the same 184 pairs (174 identical, the
other 10 exact ties between rows with identical covariates), the same logits,
and the same post-match SMDs.

**Where a competitor wins.**

- causalml's default (a 0.2 SD caliper on its propensity score) gave the
  right answer in 40 of 40 runs with no options. confound-controls' default
  gave no answer in 20 of those 40 and needed `caliper=0.2` to match it.
- mlconfound answered its question correctly in 40 of 40, including the
  vacuous case (150 positives, 150 negatives) where confound-controls'
  default refuses. It needs no spare negatives and also accepts a continuous
  target, which confound-controls does not. It answers a different question:
  on the mixed scenario it reports "depends on the confound", and matching
  reports "signal survives". Both are true by construction.
- ushuffle is 20 to 60 times faster (0.25 ms against 5.1 ms on the 9.6 kb
  plasmid) and handles any k, where confound-controls handles only
  dinucleotides.
- ushuffle's draws are independent across consecutive seeds;
  confound-controls' were not in this run (next section; since fixed).

**A defect this benchmark found in confound-controls.** With far-apart
seeds, `dinucleotide_shuffle` draws uniformly (chi-square p = 0.98). With
seeds 0, 1, 2, ..., the usual way to loop over replicates, it does not
(p = 0.002 at 20,000 draws; a separate 60,000-draw check outside `run.sh`
gave p = 7e-18). The cause: when an attempt is rejected, it reseeds with
`seed + 7919 * k`, which is exactly the starting seed of another call. Seeds
s and s+7919 return the same sequence 78% of the time, against 1.4% for
independent draws. ushuffle shows 1.4% at both offsets. It was reported
in the pull request and has since been fixed (below).

**Both shufflers** keep exact counts and end bases in all 1,600 runs. On
inputs that cannot always be reshuffled, confound-controls says so and
ushuffle returns the input without comment. "ACG"*40+"T" has one valid
sequence, so both returned it unchanged 200 times. On the 12-mer span,
confound-controls flagged 22 unchanged results in 200 seeds; ushuffle
returned 15 unchanged ones with no flag.

**Since this run** (CHANGELOG, Unreleased), `dinucleotide_shuffle` redraws a
walk that rebuilds the input while another walk exists (those 22 were such
walks), and a retry goes on with its own stream instead of reseeding.
Re-measured with `bench/run.py`'s shuffle task on this checkout: the 12-mer
span changes for 200 of 200 seeds, every other row's counts are unchanged, and
on ACGTTGCAACGTTA it never returns the input, so it is now scored over the 71
other valid sequences: far-apart seeds p = 0.51, consecutive seeds p = 0.80,
and seeds s and s+7919 agree 1.6% of the time. The tables below are from the
earlier run.

**Propensity models differ by design.** causalml fits a cross-validated
elastic net with calibration and clipping; psmpy fits L2 liblinear models on
class-balanced folds. On lalonde their logits differ from MatchIt's glm by up
to 3.0 and 4.0, and their matched sets end with max |SMD| 0.63 and 0.37,
against 0.12 for MatchIt and confound-controls. Fed MatchIt's logit, both
matchers reach 0.12, with 154 of 184 pairs identical or tied. The remaining
differences come from caliper units and matching order.

**Speed.** confound-controls' matcher was the fastest at every size (0.30 s
for 3,000 positives against 9,000 negatives; MatchIt 0.65 s inside
`matchit()`, causalml 1.9 s, psmpy 11.4 s). At the classifier level every
matcher takes 2.4 to 3.1 s end to end, almost all of it the 2,000-resample
bootstrap; mlconfound takes 2.5 to 5.5 s with 1,000 permutations.

## Coverage

"run" = exercised by `bench/run.py` or by a one-off check during this work;
"source" = read in the tool's code or documentation, not run.

| capability | confound-controls | MatchIt | causalml | psmpy | mlconfound | ushuffle |
|---|---|---|---|---|---|---|
| refuses a vacuous match (pool = positives) | yes (run) | no: returned a match, no warning (run) | no refusal (run) | crashes: `ValueError` from `pd.concat` (run) | n/a: needs no pool | n/a |
| enforces balance after matching | yes, `max_smd` (run) | reports only (`summary`) | reports only (`create_table_one`) | plot only (source) | n/a | n/a |
| caliper | yes (run) | yes (run) | yes, on by default (run) | yes, absolute units (run) | n/a | n/a |
| unpenalised glm propensity, matches MatchIt | yes (run) | reference | no, elastic net (run) | no, L2 on folds (run) | n/a | n/a |
| several confounds, without replacement | yes | yes | no: `AssertionError` (run) | through one propensity score | n/a | n/a |
| with replacement, k:1, optimal or full matching | no | yes (source) | replacement and ratio (source) | 1:n (source) | n/a | n/a |
| verdict on a classifier's AUROC with interval | yes (run) | no | no | no | no | n/a |
| test of dependence on a confound without matching | no | no | no | no | yes (run) | n/a |
| continuous target | no | n/a | n/a | n/a | yes (run) | n/a |
| paired incremental-validity interval, ablation input check, grouped bootstrap | yes (tests in this repo) | no | no | no | no | no |
| k-let shuffle | k = 2 only | n/a | n/a | n/a | n/a | any k (k = 3 run) |
| reports an unchanged shuffle | yes (run) | n/a | n/a | n/a | n/a | no (run) |

## Limits of this benchmark

- One confound per synthetic scenario, 10 seeds each. A 0/10 or 10/10 is a
  count, not a rate with an interval.
- The verdict column for MatchIt, causalml and psmpy is this repo's
  `verdict()` applied to their matched sets. Those tools give no verdict of
  their own, so the rows show what each tool's matching would lead a user to,
  not a claim made by the tool.
- Only default settings and one caliper (0.2) were tried for each matcher.
- The uniformity test uses one 14-mer with 72 valid outputs.

## Results (generated by `bench/run.py`; do not edit by hand)

<!-- bench:begin -->
### Environment

python 3.12.3, confound-controls 0.4.0, causalml 0.18.0, psmpy 0.3.16, ushuffle 1.1.3, numpy 2.5.5, scipy 1.18.1, pandas 3.1.2, scikit-learn 1.9.1, R 4.3.3 (MatchIt 4.5.5), mlconfound 0.21.3

### 1. Classifier level: does the signal survive a control for gc?

Seeds 0-9 (10 runs per row). Matchers other than confound-controls are scored by applying this repo's `verdict()` to a 2000-resample bootstrap AUROC on the pairs each tool chose; `median max SMD` is |SMD| of gc after matching, against the unmatched spread. mlconfound answers a different question (dependence on gc given the label, 1000 permutations, p < 0.05) and is scored against that truth. `median s` is end to end: match plus the same bootstrap for every matcher (MatchIt's share is time inside `matchit()`, without R start-up); one core.

**vacuous** - 150 pos / 150 neg; score = gc only; gc separates classes. Truth: signal survives control = no; predictions depend on gc = yes.

| tool | question | correct | wrong | no answer | answers | median AUROC | median max SMD | median s |
|---|---|---|---|---|---|---|---|---|
| no control (unmatched AUROC) | survives | 0/10 | 10/10 | 0/10 | confound-robust x10 | 0.818 | - | 2.558 |
| confound-controls default | survives | 0/10 | 0/10 | 10/10 | refused (vacuous match) x10 | - | - | - |
| confound-controls caliper=0.2 | survives | 10/10 | 0/10 | 0/10 | confound-driven x10 | 0.507 | 0.007 | 2.441 |
| MatchIt default | survives | 0/10 | 10/10 | 0/10 | confound-robust x10 | 0.818 | 1.401 | 2.788 |
| MatchIt caliper=0.2 | survives | 10/10 | 0/10 | 0/10 | confound-driven x10 | 0.575 | 0.188 | 2.694 |
| causalml default | survives | 10/10 | 0/10 | 0/10 | confound-driven x10 | 0.467 | 0.090 | 2.699 |
| psmpy default | survives | 0/10 | 0/10 | 10/10 | error x10 | - | - | 0.006 |
| mlconfound partial_confound_test | depends | 10/10 | 0/10 | 0/10 | True x10 | - | - | 2.478 |


**imbalance** - 300 pos / 900 neg, gc shifted 2 SD; score = logistic(gc). Truth: signal survives control = no; predictions depend on gc = yes.

| tool | question | correct | wrong | no answer | answers | median AUROC | median max SMD | median s |
|---|---|---|---|---|---|---|---|---|
| no control (unmatched AUROC) | survives | 0/10 | 10/10 | 0/10 | confound-robust x10 | 0.922 | - | 3.148 |
| confound-controls default | survives | 0/10 | 0/10 | 10/10 | refused (imbalanced) x10 | - | - | - |
| confound-controls caliper=0.2 | survives | 10/10 | 0/10 | 0/10 | confound-driven x10 | 0.510 | 0.023 | 2.513 |
| MatchIt default | survives | 0/10 | 10/10 | 0/10 | confound-robust x5, partial x5 | 0.796 | 0.959 | 2.867 |
| MatchIt caliper=0.2 | survives | 5/10 | 5/10 | 0/10 | partial x5, confound-driven x5 | 0.561 | 0.134 | 2.642 |
| causalml default | survives | 10/10 | 0/10 | 0/10 | confound-driven x10 | 0.485 | 0.039 | 2.809 |
| psmpy default | survives | 0/10 | 10/10 | 0/10 | confound-robust x5, partial x5 | 0.796 | 0.959 | 3.061 |
| mlconfound partial_confound_test | depends | 10/10 | 0/10 | 0/10 | True x10 | - | - | 5.479 |


**signal** - 150 pos / 600 neg; score = label + noise, independent of gc. Truth: signal survives control = yes; predictions depend on gc = no.

| tool | question | correct | wrong | no answer | answers | median AUROC | median max SMD | median s |
|---|---|---|---|---|---|---|---|---|
| no control (unmatched AUROC) | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.981 | - | 2.846 |
| confound-controls default | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.982 | 0.003 | 2.474 |
| confound-controls caliper=0.2 | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.982 | 0.002 | 2.509 |
| MatchIt default | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.983 | 0.013 | 2.597 |
| MatchIt caliper=0.2 | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.983 | 0.013 | 2.707 |
| causalml default | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.981 | 0.092 | 2.793 |
| psmpy default | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.981 | 0.326 | 2.534 |
| mlconfound partial_confound_test | depends | 10/10 | 0/10 | 0/10 | False x10 | - | - | 3.849 |


**mixed** - 150 pos / 600 neg; score = label + noise + gc term. Truth: signal survives control = yes; predictions depend on gc = yes.

| tool | question | correct | wrong | no answer | answers | median AUROC | median max SMD | median s |
|---|---|---|---|---|---|---|---|---|
| no control (unmatched AUROC) | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.952 | - | 2.757 |
| confound-controls default | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.862 | 0.003 | 2.480 |
| confound-controls caliper=0.2 | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.861 | 0.002 | 2.521 |
| MatchIt default | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.867 | 0.013 | 2.576 |
| MatchIt caliper=0.2 | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.867 | 0.013 | 2.584 |
| causalml default | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.850 | 0.092 | 2.740 |
| psmpy default | survives | 10/10 | 0/10 | 0/10 | confound-robust x10 | 0.916 | 0.326 | 2.686 |
| mlconfound partial_confound_test | depends | 10/10 | 0/10 | 0/10 | True x10 | - | - | 4.012 |

### 2. lalonde (public data) against MatchIt

Reference: MatchIt 4.5.5 output in tests/data (184 pairs; propensity glm, caliper 0.2 SD of the logit, largest first). `SMD` uses the treated-group SD of the unmatched sample, as MatchIt's `summary()` does; MatchIt's own after-matching max abs(SMD) is 0.116. A pair counts as tied when the tool's control and MatchIt's have identical covariate rows (lalonde has duplicate rows), so either is the nearest.

| tool | pairs | pairs identical to MatchIt | identical or tied | max abs(logit diff) vs MatchIt | max abs(SMD) after | max abs(SMD diff) vs MatchIt summary() | tool's own max SMD | s | note |
|---|---|---|---|---|---|---|---|---|---|
| MatchIt (live) | 184 | 184 | 184 | 0.000 | 0.116 | 0.000 | - | 0.105 |  |
| confound-controls propensity, caliper=0.2 | 184 | 174 | 184 | 0.000 | 0.116 | 0.000 | - | 0.008 |  |
| causalml default (own propensity model) | 143 | 0 | 0 | 3.018 | 0.625 | - | 0.546 | 0.321 |  |
| causalml matcher on MatchIt's logit | 184 | 147 | 154 | - | 0.116 | - | - | 0.150 | caliper is 0.2 x SD (ddof=0) of the logit |
| psmpy default (own model, no caliper) | 185 | 1 | 1 | 3.993 | 0.367 | - | - | 0.133 |  |
| psmpy matcher on MatchIt's logit, caliper=0.2 SD | 184 | 146 | 154 | - | 0.116 | - | - | 0.141 | caliper passed in absolute units |

### 3. Dinucleotide shuffle

| input | length | tool | runs | counts preserved | first+last base kept | changed | unchanged and reported | median ms |
|---|---|---|---|---|---|---|---|---|
| 29-mer (repo fixture) | 29 | confound-controls | 200 | 200 | 200 | 200 | 0 | 0.047 |
| 29-mer (repo fixture) | 29 | ushuffle (k=2) | 200 | 200 | 200 | 200 | 0 | 0.002 |
| 12-mer span [8:20] of it | 12 | confound-controls | 200 | 200 | 200 | 178 | 22 | 0.039 |
| 12-mer span [8:20] of it | 12 | ushuffle (k=2) | 200 | 200 | 200 | 185 | 0 | 0.001 |
| "ACG"*40+"T" (repo fixture) | 121 | confound-controls | 200 | 200 | 200 | 0 | 200 | 0.233 |
| "ACG"*40+"T" (repo fixture) | 121 | ushuffle (k=2) | 200 | 200 | 200 | 0 | 0 | 0.004 |
| pPCP1 plasmid NC_005816.1 (public) | 9609 | confound-controls | 200 | 200 | 200 | 200 | 0 | 5.072 |
| pPCP1 plasmid NC_005816.1 (public) | 9609 | ushuffle (k=2) | 200 | 200 | 200 | 200 | 0 | 0.250 |

Uniformity: every sequence with the input's first base and dinucleotide counts is enumerated, then each tool's draws (one per seed) are tested against a uniform distribution over that set: once with consecutive seeds, as a caller looping over replicates would pass them, once with seeds far apart.

| tool | sequence | seeds | valid sequences | draws | draws outside the valid set | valid sequences seen | chi-square p (uniform) |
|---|---|---|---|---|---|---|---|
| confound-controls | ACGTTGCAACGTTA | 0, 1, 2, ... | 72 | 20000 | 0 | 72 | 0.002 |
| confound-controls | ACGTTGCAACGTTA | 0, 100003, 200006, ... | 72 | 20000 | 0 | 72 | 0.983 |
| ushuffle (k=2) | ACGTTGCAACGTTA | 0, 1, 2, ... | 72 | 20000 | 0 | 72 | 0.507 |
| ushuffle (k=2) | ACGTTGCAACGTTA | 0, 100003, 200006, ... | 72 | 20000 | 0 | 72 | 0.620 |

Independence across seeds: share of seeds s for which seed s and seed s + offset return the same sequence. Independent uniform draws give about 0.014 at every offset.

| tool | offset | seed pairs | same output |
|---|---|---|---|
| confound-controls | 1 | 5000 | 0.014 |
| confound-controls | 7919 | 5000 | 0.781 |
| ushuffle (k=2) | 1 | 5000 | 0.015 |
| ushuffle (k=2) | 7919 | 5000 | 0.014 |

### 4. Matching time by size (one confound, caliper 0.2)

| tool | 300 pos / 900 neg (s) | 1000 pos / 3000 neg (s) | 3000 pos / 9000 neg (s) |
|---|---|---|---|
| confound-controls nearest | 0.018 | 0.075 | 0.303 |
| confound-controls propensity | 0.024 | 0.130 | 0.531 |
| MatchIt (inside matchit()) | 0.086 | 0.184 | 0.653 |
| causalml | 0.256 | 0.590 | 1.947 |
| psmpy | 0.238 | 1.015 | 11.444 |

Each run is killed after 60 s; `-` = not run because the tool failed or was killed at a smaller size. causalml and psmpy times include fitting their own propensity model; confound-controls nearest matches on gc directly.

<!-- bench:end -->
