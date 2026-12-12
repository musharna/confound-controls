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
