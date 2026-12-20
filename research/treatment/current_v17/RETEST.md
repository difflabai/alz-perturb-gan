# Which Alzheimer’s gene signals repeat?

**The first reading found 5 hits in 20. ParticleGAN found 3.** Of 22 compounds tested within our blood exposure limits, none cleared both the first and second gene checks.

![Alzheimer’s repeat RNA hits in 20 choices. First reading 5, ParticleGAN 3 and fresh mixtures 2.](../../../docs/retest-picks.svg)

## What does this change for treatment?

**The two new signals inside our exposure limit disagreed with their first reading.** At 0.04 µM, vandetanib went from −0.054 to +0.052. At 1.11 µM, pazopanib went from −0.016 to +0.061. A positive result on just the later plates is too little to carry either forward. The three signals consistent across every plate were all above our limit or missing exposure information.

A blood estimate cannot establish delivery to the brain. A useful result would need repeat effects at a concentration achievable in the brain and preserved function in neurons from additional donors. These measurements say nothing directly about memory or independence.

[Every compound, including missing results](retest/observed.csv.gz) · [The separate two-concentration decision](PLATES.md)

## Where do the candidates drop out?

We gave each compound one chance at a repeat measurement. We used the highest repeated concentration at or below the estimated free blood peak when available, otherwise the highest repeated concentration up to 10 µM. 164 were above the limit and 1,086 lacked a usable estimate. This larger set includes research compounds. Extra plates do not add patients or establish that a compound is available as a medicine.

| What we required | All concentrations chosen | Within the blood limit |
| --- | ---: | ---: |
| One compound, at least two plates | 1,272 | 22 |
| Follow-up RNA signal | 121 | 2 |
| First plate passed too | 22 | 0 |
| Every individual plate passed as well | 3 | 0 |
| Plus the blood limit and a clear growth check | 0 | 0 |

**An extra way to check low growth.** We found [cell counts from images](retest/count_check.csv.gz) for 167 compounds at a concentration within a factor of two. For 106 the older growth reading was missing. Of those, 23 raised a warning. Restricting those gaps to concentrations within 1% left **100 comparisons with 23 warnings**. We required at least two plates, a median count below 80% of the solvent control and a majority below 80%. The images are of A549 cells at 48 hours. Low numbers can mean slower growth or loss of cells. An unremarkable count cannot establish safety. We kept this [additional check](RETEST_COUNTS.md) separate and left all predictions fixed.

## How well did we choose twenty retests?

We asked which first measurements in neural progenitor cell lines against the [brain difference in people aged 80 or older](CONTEXT.md) would predict a signal on other plates at 24 hours. We looked for a change in gene activity opposite the reference pattern. A hit requires the score of the average follow-up profile to exceed [0.05](repeated/cutoffs.csv). The first reading need not pass for us to request a repeat. This is a retrospective test on previously studied data.

| How we chose | Later hits in 20 |
| --- | ---: |
| Random choices, expected | 1.90 |
| First reading alone | 5 |
| Generated profile alone | 4 |
| First reading with solvent removed | 5 |
| Best starting mixture | 3 |
| Fresh random mixtures | 2 |
| Local changes to starting mixtures | 3 |
| ParticleGAN, count hits first | 3 |
| ParticleGAN, optimize overall ordering | 3 |
| ParticleGAN, optimize precision across the list | 5 |
| ParticleGAN without the ten full RNA inputs | 4 |
| ParticleGAN without the generated score | 4 |
| Always use the ParticleGAN proposal | 3 |

With five picks per group, ParticleGAN found 1, 1, 1 and 0 hits. Two passed twice and none held on every plate. All three later hits lacked a nearby growth test and none of the 20 choices had confirmed blood exposure within our limit. The two training seeds found 3 and 4 hits separately. A proposal displaced the starting choice in 5 of eight full-data fits. All 56 runs across training sizes and variants reached 1,200 steps.

**Data check.** Using a quarter, half and all training families gave 3, 4 and 3 hits. Given a hit and a miss in different families in the same group, the model put the hit first 54.2%, 55.2% and 53.4% of the time. More training did not help consistently. Changing the objective to reward precision throughout the list reached five hits. That remains a tie with reading the first plate directly.

**How much could the answer move?** The full model ordered 53.4% of such pairs correctly. The 95% ranges were 47.1–60.1% by family and 47.9–56.9% by series. Its margin over the first reading ranged from −4.5 to +1.6 percentage points by family and −4.8 to +0.3 by series. The gain in hits ranged from −5 to +3 by family. Mean within-group rank correlation with the numerical result was 0.09. We resampled 2,000 times for each type of group and chose five again with predictions fixed. This leaves out variability in training. The [predefined test for a win](RETEST_PLAN.md) required two extra hits, gains for both seeds and a positive lower bound for ordering by both resamplings against each benchmark. [It did not pass](retest/decision.json).

[All methods and ranges](retest/summary.csv) · [Each group](retest/held_groups.csv) · [Every pick](retest/selected.csv.gz) · [Weights](retest/weights.csv) · [Model runs](retest/training.csv)

## How we separated data from implementation

1. **Hold out new experiments and drug families.** We kept 4,443 compound and plate measurements across 16 experimental series and 694 chemical families. We excluded [106 compounds](retest/excluded.csv) lacking a verified structure. For each of four test groups we excluded all its series and all its chemical families from training. We repeated those exclusions during training. A plate in the same series can share conditions with the first, so this tests repeatability within the study. Plate order follows a fixed hash. Follow-up here refers to a separate plate, regardless of time.
2. **Use all 978 measured genes.** Ten predictors use the full first profile. The remaining six use the direct, compressed, generated and solvent-adjusted readings, chemistry, and a fit using concentration and first score. The shared donor profiles are fixed. Each method ranks a known list. We use the other queries' scores to calculate percentiles without revealing their outcomes. No method sees a held family's later measurements in fitting.
3. **Make the search compete.** We ran ParticleGAN 0.19.0 Unified v21. We ranked 64 mixtures of the 16 inputs in training, learned from the best 24 and tried 24 new proposals per seed. Each must beat the starting winner on training data to replace it. We averaged the retained weights for seeds 22 and 251. Fresh and local mixtures got the same budget.
4. **Check the code with a known answer.** In a [shared artificial test](retest/synthetic.csv), an exact rule found 20 hits, the learned choice found 13 and averaging the 24 examples found 15. Shuffling training labels alone left four hits and the input scores still carry the planted pattern in the test set. With the test labels independently [shuffled 1,024 times](retest/synthetic_null.csv), the learned choice averaged 1.99 hits and 50.1% correct ordering. This checks the scoring code. All three projects reuse this one artificial example.

[Study locked](https://github.com/difflabai/alz-perturb-gan/commit/ff7365830ad6298b8a8590092300d80b7871d9c0) · [Input record](https://github.com/difflabai/alz-perturb-gan/commit/04061e20fd2da6753df99a6fcc1e3991ba4e5ba6) · [Picks before evaluation](https://github.com/difflabai/alz-perturb-gan/commit/913fda1dc23ef5abbf18e50a98465f2c99a84e71) · [Results](https://github.com/difflabai/alz-perturb-gan/commit/2b597b9cf88934af3e47a23a9aaac094abe41144) · [Additional count plan](https://github.com/difflabai/alz-perturb-gan/commit/8ce8749418edcc6863e40589b9e30613e3c3d68c)

## Reproduce the comparison

Use the [project environment](../README.md). Set LUNG, BONE and NEURON to the three checkouts. Run from this directory. For the full replay set LINCS to the [LINCS dictionary folder](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/lincs/REPLAY.md), IM to the [image archive](../image_counts/REPLAY.md), LISTED and WIDE to the [original](../individual_wells/REPLAY.md) and [additional](../wider_plates/REPLAY.md) well caches and XR to a private working directory. The first block runs from tracked inputs.

```bash
export PYTHONPATH="..:../trial_effects:$LUNG/research/treatment:$LUNG/research/treatment/trial_effects"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B retest_control.py --check
python -B retest_null.py --check
python -B retest_chart.py --check
python -B -m unittest test_retest

python -B retest_roster.py "$LINCS/compoundinfo_beta.txt" --check
python -B retest_reads.py "$LISTED" "$WIDE" "$XR"
python -B retest_reads.py "$LISTED" "$WIDE" "$XR" --check
python -B retest_fit.py "$XR" --check
python -B retest_eval.py "$XR" --check
python -B retest_counts.py --check
```

For a fresh model comparison, add `--refit` to both the fit and artificial control checks. Each verifies its saved proposals.
