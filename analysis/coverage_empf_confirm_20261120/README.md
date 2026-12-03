# Native EMPF across nine folds and two seeds: confirmation result

Pre-declared in [PROTOCOL.md](PROTOCOL.md) (commit `d578e83`, before any fit
existed), with the read-out choices locked in [DECLARATIONS.md](DECLARATIONS.md)
before the first official score. 17 new native EMPF fits (folds 0-8, seeds 0-1,
excluding the fold 0 / seed 0 pilot) trained 20,000 updates each through the
committed CLI, with no failures. Every fit was scored with the pilot's own
read-out, scorer and SD calibration; `score.py` reproduces the pilot exactly
(788 values, maximum difference 0) and an independent reviewer recomputed one
new fit to 1e-17. Full output: [completion/analysis.txt](completion/analysis.txt)
and [completion/analysis.json](completion/analysis.json).

The [gate record](gate_freeze.json) in commit `69e7aa6` of [PR #32](https://github.com/difflabai/alz-perturb-gan/pull/32) pins the scorer, analysis, tests and six guard thresholds. The revised pilot raw score was written at 06:41 UTC on November 20, the reviewed sources and manifest were committed at 06:43, and the gate record was committed at 06:50. The first official raw score for a new confirmation fit was written at 07:21 (fold 4, seed 0). The earlier pilot and the reviewer's preliminary fold-4 calculation are disclosed in the gate record and [declarations](DECLARATIONS.md). All 17 retained confirmation receipts identify the same scorer digest. The [regression check](../../tests/test_confirm_gate_freeze.py) verifies the frozen files using the published hashes.

Held-out development donors; means over the 17 fits; "better" counts fits.
Coverage targets 80%; interval scores are proper scores, lower is better.

## Question 1: quarter-contraction readout (B) against the default (A) - PASS

All ten pilot gates pass on the mean, and both interval scores improve in each
of the three repeats (folds 0-2 without the pilot, 3-5, 6-8).

| | A `cellshape@0.5` | B `cellshape@0.25` | better |
| --- | ---: | ---: | ---: |
| SD coverage | 60.2% | 63.5% | 15/17 |
| combined coverage | 70.5% | 72.5% | 15/17 |
| SD interval score | .720 | .640 | 15/17 |
| combined interval score | .937 | .898 | 16/17 |
| profile RMSE | .4895 | .4895 | 5/17 |
| per-gene mean error | .0802 | .0811 | 1/17 |
| cell energy | .721 | .730 | 1/17 |
| PC energy | 1.874 | 1.862 | 12/17 |
| PC spread ratio (1 = real) | 1.08 | 1.14 | 2/17 |

The costs are inside the pre-declared limits but consistent across fits: B
slightly over-disperses in PC space (spread ratio further above 1), and its SD
misses move from mostly above the interval (28.5% to 15.7%) to more often
below it (11.3% to 20.7%).

## Question 2: SD-only interval calibration - CONFIRMED for A and B

| | A raw | A calibrated | B raw | B calibrated |
| --- | ---: | ---: | ---: | ---: |
| SD coverage | 60.2% | 87.5% | 63.5% | 87.7% |
| combined coverage | 70.5% | 84.1% | 72.5% | 84.6% |
| SD interval score | .720 | .605 (17/17) | .640 | .625 (12/17) |
| combined interval score | .937 | .879 (17/17) | .898 | .891 (12/17) |

Calibration overshoots 80%: with six or seven calibration donors the conformal
rank is the largest score, so the nominal level is about 86-88%, not 80%.
It widens ranges around the network's output and does not change generated
cells. On top of B the gain is small; calibrated A has the best proper scores.

## Secondary, descriptive: EMPF against the previous default

The owner-selected EMPF default (readout A) does **not** reproduce its pilot
advantage across folds. Against the previous BISPF count-shape default on the
same 17 fold/seed pairs and held-out donors:

| | previous default | EMPF A | EMPF better |
| --- | ---: | ---: | ---: |
| profile RMSE | .4853 | .4895 | 6/17 |
| SD interval score | .710 | .720 | 6/17 |
| combined interval score | .923 | .937 | 7/17 |
| per-gene log-variance error | .1895 | .1925 | 4/17 |

The profile RMSE and both interval-score differences are within the previous
default's own stream-to-stream spread (re-scoring the same fits with a
different random stream), so the two are best described as indistinguishable,
with EMPF slightly behind. On the pilot fold/seed EMPF was ahead on all three
(profile RMSE -.0074, SD score -.0195, combined -.0064); across the 17 other
fold/seed pairs it is not.

Against stage-blind empirical resampling (which reuses observed cells): raw
A and B still lose the combined interval score (.937 and .898 against .876).
Calibrated A beats it on the SD score (.605 against .665, 15/17) and ties it
on the combined score (.879 against .876, 8/17), at 84% combined coverage
against resampling's 75%.

## Limits

All 37 donors were used in earlier development; this is development evidence,
not an independent test (that needs the sealed donors). Seeds of a fold share
generation streams and folds 3-8 share one empirical stream per fold, so paired
SEs are descriptive. No default was changed by this pass.

## Matched empirical calibration follow-up

The original empirical comparison used raw resampling intervals. This post-hoc
comparison applies the same symmetric SD correction to empirical resampling,
EMPF at 0.5 contraction (A), and EMPF at 0.25 contraction (B). Each method
uses the same disjoint calibration and evaluation halves within each fold.
The correction widens SD intervals while preserving the existing mean bounds
and all generated cells. [Paired results and donor sensitivity](completion/matched_empirical.json)

| After SD calibration | Stage-blind resampling | EMPF A | EMPF B |
| --- | ---: | ---: | ---: |
| SD interval score ↓ | 0.669 | 0.605 | 0.625 |
| SD coverage | 87.2% | 87.5% | 87.7% |
| SD width | 0.598 | 0.501 | 0.528 |
| Combined interval score ↓ | 0.877 | 0.879 | 0.891 |
| Combined coverage | 86.5% | 84.1% | 84.6% |

Each row weights the 17 non-pilot fold/seed pairs equally. They span nine
folds and 37 reused development donors. Folds 3–8 share each fold's empirical
stream between both training seeds, giving 11 distinct empirical streams.
All 15 original raw empirical interval metrics reproduced exactly on every
stream before calibration.

For variability alone, calibrated A had lower interval scores than calibrated
resampling in **17/17 fits** with similar coverage and narrower intervals.
After averaging repeated evaluations within each donor, A scored lower in
**29/37 donors**. Removing any one donor from the summary gave a mean SD score
advantage between 0.057 and 0.070. For the combined score, A scored lower in
10/17 fits and 19/37 donors, and the mean difference changed sign across
single-donor deletions. These deletions keep the fitted models and calibration
rules fixed. Sealed and external donors remain available for an independent
test.

The quarter-contraction benefit in Question 1 applies to raw intervals. After
both readouts receive SD correction, the 0.5 readout gives lower SD and
combined scores in 28/37 and 30/37 donor averages, respectively.

## Reproducing the confirmation

The training and scoring records bind to the CLI, configuration and runtime
manifest at commit `274c88b`. Use that revision with its retained development
caches, scores and calibration receipts to replay the original analysis.
The shell queues recorded the original 17-fit run. Their finish messages
indicate that the launchers exited. The analysis reports `COMPLETE` after
checking the 17 score files, source pins and referenced scoring artifacts.
With those inputs under `runs/`, the following commands verify the committed
summary from the retained score files.

```bash
python -B analysis/coverage_empf_confirm_20261120/analyze.py --quiet --out /tmp/empf-confirmation.json
cmp /tmp/empf-confirmation.json analysis/coverage_empf_confirm_20261120/completion/analysis.json
```

The [matched comparison script](matched_empirical.py) regenerates the historical
stage-blind streams from the development caches. Run it from a revision that
contains this follow-up. It requires a completed analysis and a `scored` record
for each declared fold and seed under the original scoring pins.

```bash
python -B analysis/coverage_empf_confirm_20261120/matched_empirical.py --runs /ml2/alz/runs --out /tmp/matched-empirical.json
cmp /tmp/matched-empirical.json analysis/coverage_empf_confirm_20261120/completion/matched_empirical.json
```
