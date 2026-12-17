# Can a model tell us which Alzheimer’s results will repeat?

**Keep checking the first positives.** The full pattern raised average prediction error by 10.6%. The best simple list still missed nearly one in five repeat signals when we changed which plate came first. Neither ParticleGAN run beat ranking by the first reading when we varied the order of the lab plates.

![Ten picks kept 81.1% of repeated signals by first reading, 41.4% by full pattern and 24.9% and 24.9% by ParticleGAN.](../../../docs/repeat-pattern.svg)

[Look up a drug](https://difflabai.github.io/alz-perturb-gan/#repeat-pattern) · [First and second readings](held.csv.gz) · [Every retest budget](orders.csv) · [Reproduce](REPLAY.md)

## What do the lab measurements tell us?

We hid the second reading for 153 drugs in neural precursor cells at 10 µM, a common lab concentration. A positive means the gene changes went far enough against the disease pattern. A repeat requires two positives on separate plates at the same level. We chose which plates came first using their IDs, before comparing predictions.

* Of 9 first positives, **2 repeated**. Belinostat and scopolamine repeated at 10 µM. Neither level fit the earlier blood estimate. Belinostat had a growth warning and scopolamine lacked a growth check.
* In the ten strongest first readings we caught 2 of 2. The full pattern caught 1 of 2 and each ParticleGAN run caught 1 of 2. At the highest tested level with a repeat inside the blood estimate, no first reading was positive in this fixed order among the 14 eligible drugs.
* The archive groups nine cell labels together. For modafinil the two levels used different labels. Across ten medicines with both levels, nine had matching labels. None repeated at both under one label. A gene signal cannot show whether people keep their memory or independence.

The blood check uses the [earlier lower estimate](../equal_repeats/README.md) of the peak amount of unbound drug. It cannot establish exposure in the relevant tissue. For the cell label check we used all eligible plates, including drugs outside the prediction comparison. Of 17 medicines with data in range, ten had two selected levels. Modafinil’s 10 µM plates say NPC. The 3.1 µM plates have five more specific labels, none NPC. Among all 17 drugs, five had two positive plates at some level. Just three did within the same specific label. Olaparib and decitabine lost that match. Belinostat had four positives on nine plates at each selected level. At 1.11 µM only NPC had two positives. At 3.33 µM only NPC.TAK did, and the growth test raised a warning. The labels are archived names, not donor counts. [Compare each level](within_by_label.csv).

## What if a different plate comes first?

5 of 153 drugs had at least one qualifying pair somewhere at 10 µM. The pair we actually see matters. In 5,000 replays, we saw **1.31 repeat signals per round on average**. We varied the order of the same plates for all methods and counted how many of these repeat signals each list of ten kept, across all rounds. This is the percentage in the chart. The denominator is the number of repeats across rounds. It is usually much smaller than the number of selections. Restricting retests to the stronger half of all first positives kept only 65.4% by first reading. [See rules added after the first comparison](FOLLOWUP.md).

## Predicting a number and choosing ten drugs are different jobs

The full pattern raised average squared error by 10.58% at 10 µM. The 95% interval for the reduction in error units × 1,000 ran from −0.217 to −0.068 (family sign test p = 0.00024, in the wrong direction). Error rose 6.86% at levels within the blood estimate. Matching cell labels alone did not rescue the forecast. Error still rose for the 151 drugs with a same-label pair at 10 µM. For 63 we could compare both types of pairs on the same drug, level and plate half. Both estimates favored the reference, with considerable uncertainty.

The first two columns show mean squared error multiplied by 1,000 for readability. Lower is better. The two right columns show repeats found by a list of ten at 10 µM. Higher is better.

| How we chose | Error at 10 µM | Error in range | Of 2 repeats | Share kept across orders |
|---|---:|---:|---:|---:|
| First score | 2.329 | 2.148 | 2 | 81.1% |
| First score and level | 1.344 | 1.191 | 2 | 60.5% |
| Reference with measured inputs | 1.347 | 1.194 | 2 | 44.4% |
| Reference | 1.346 | 1.195 | 2 | 43.8% |
| Full pattern | 1.489 | 1.277 | 1 | 41.4% |
| Full pattern with measured inputs | 1.364 | 1.186 | 1 | 25.8% |
| Swap the pattern | 1.635 | 1.297 | 0 | 9.1% |
| Regression on 16 forecasts | 1.334 | 1.184 | 1 | 24.9% |
| ParticleGAN · run 1 | 1.420 | 1.179 | 1 | 24.9% |
| ParticleGAN · run 2 | 1.458 | 1.189 | 1 | 24.9% |

* [Plan](PLAN.md) and [frozen forecasts](lock.json). We used 137 drug families, 4,024 ordered pairs at 10 µM and, separately, 40 drug levels within the blood estimate. We held out the drug families **and** the lab plates for each new forecast. That leaves fewer drugs than in our [earlier study](../repeat_value/README.md). Drug family intervals cannot capture all shared plate or archive effects. These are existing data, with no new donors or independent clinical tests.
* The reference uses concentration, first measured score, that score adjusted for solvent where possible, and a score based on the ParticleGAN disease pattern. The full model adds information from the pattern across 978 genes. The measured variants omit the generated disease score. Swapping patterns between drugs keeps the original summary scores. It was possible for over 99% by weight at 10 µM.
* ParticleGAN 0.18.1 used the same ALZ formulation to propose combinations of 16 predictions. Neither run improved on the reference in the main error test. With 25%, 50%, 75% and 100% of development families, full-pattern errors at 10 µM were 1.330, 1.384, 1.323, 1.489. [Training choices](settings.csv) · [Error comparisons](contrasts.csv) · [Leave out a plate](omit.csv) · [Check specific cell labels](specific.csv).

No missing result has been replaced with a forecast. Our original treatment decisions stand.
