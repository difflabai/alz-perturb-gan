# Did the extra lab help the model?

**No shortcut for the missing nerve cell tests.** Nine choices overlapped. Average precision moved from 0.231 to 0.242 and rank correlation from 0.023 to 0.060. Both versions of the model missed the two repeat signals in the study.

[All comparisons](methods.csv) · [Paired differences](differences.csv) · [Other families](history_methods.csv) · [Which drugs?](outcomes.csv) · [Design](PLAN.md)

## Same ten places per method

We used a simple regression to combine predictions from chemical structure, assay models, CellGemma and responses in two other cell lines. We added three inputs from a different lab. Two measure how a drug changed gene activity relative to our measured and ParticleGAN patterns. The third uses similarity to the responses of other drugs. We also asked ParticleGAN to choose how much weight to give each input.

Every number below is a count in ten. **First** is the original 10 µM gene test (172 drugs). **Repeat** requires the first plate and the rest combined to clear a stricter check (169). **Lower** tests the same requirement near 1 µM and **Both** requires it at both levels (27). **Other** uses the original cutoff on 67 different drugs. We selected ten separately for each column. [Follow the original picks without changing them](follow.csv).

| Model | First | Repeat | Lower | Both | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| Regression without new data | 2 | 0 | 0 | 0 | 0 |
| Regression with new data | 2 | 0 | 0 | 0 | 0 |
| Only add a flag for data coverage | 2 | 0 | 0 | 0 | 0 |
| Scramble the added data | 2 | 0 | 0 | 0 | 0 |
| Chemical neighbors | 1 | 0 | 0 | 0 | 0 |
| Two other cell lines | 6 | 1 | 0 | 0 | 1 |
| CellGemma with measurements | 3 | 0 | 0 | 0 | 0 |
| CellGemma with generated data | 2 | 0 | 0 | 0 | 0 |
| ParticleGAN with new data, 22 | 3 | 0 | 0 | 0 | 0 |
| ParticleGAN with new data, 251 | 1 | 0 | 0 | 0 | 0 |
| ParticleGAN without new data, 22 | 3 | 0 | 0 | 0 | 0 |
| ParticleGAN without new data, 251 | 2 | 0 | 0 | 0 | 0 |
| Measured swap, 22 | 3 | 0 | 0 | 0 | 0 |
| Measured swap, 251 | 1 | 0 | 0 | 0 | 0 |
| Example mean, 22 | 3 | 0 | 0 | 0 | 0 |
| Example mean, 251 | 2 | 0 | 0 | 0 | 0 |
| Gaussian search, 22 | 3 | 1 | 0 | 0 | 0 |
| Gaussian search, 251 | 5 | 1 | 0 | 0 | 2 |
| Random search, 22 | 1 | 0 | 0 | 0 | 0 |
| Random search, 251 | 2 | 0 | 0 | 0 | 0 |
| Centered, 22 | 2 | 0 | 0 | 0 | 0 |
| Centered, 251 | 1 | 0 | 0 | 0 | 0 |
| Unchanged, 22 | 3 | 0 | 0 | 0 | 0 |
| Unchanged, 251 | 1 | 0 | 0 | 0 | 0 |

There were only eight medicines with repeat measurements at two levels inside the earlier blood estimate. That was too few to compare ten picks. No medicine repeated at both.

## Could missing data be driving the result?

Of 172 drugs, 156 matched the extra lab by full chemical structure and 117 met the gene coverage requirement. On just those 117, regression moved from 1 to 2 matches. Ordering the raw measured scores directly gave 3. This smaller group excludes 3 of the 18 original signals. Missing values could change what happens on a fresh screen. [Counts](coverage.csv)

Shuffling the additional test profiles did as well or better in all 1,000 draws in each group. No evidence of a useful gain here. The table’s single scramble retrains the combining rule. The [1,000 shuffles](scramble.csv) instead keep its weights fixed and exchange the extra inputs among test drugs with data. Reordering related predictors tests reliance on those inputs. It does not establish efficacy.

With 25%, 50%, 75% and 100% of development families, the original matches in ten went **1, 2, 3, 2** without the extra inputs and **2, 2, 3, 2** with them. These are overlapping samples. The three primary two-sided family tests gave p = 1, 0.375 and 1 in COPD, bone and Alzheimer’s disease, respectively. Each adjusted p was 1 after Holm correction. A zero interval on tied lists means there are no observed net family differences to resample. It does not establish equivalence on new drugs.

## Did ParticleGAN add anything?

No consistent gain. We compared the same weights after replacing each generated input with its measured counterpart. All ten first-run picks and nine second-run picks stayed on the list. Both hit counts stayed the same. We saw two distinct top tens in one seed and one in the other, out of 24 raw proposals in the fourth development fold. Centering the proposals around the starting examples gave 24 and 22 lists but found only two and one hits.

With the extra inputs, seed 22 failed at step 116. Without them, seed 22 failed at step 430 and seed 251 at step 7. All three completed after reversing the same examples. The other run completed in the original order. These were runs of [ParticleGAN 0.18.1](https://pypi.org/project/particlegan/0.18.1/) with the Alzheimer’s Unified v17 settings. We kept both seeds, 22 and 251. The saved representations may have seen these compounds in pretraining. The split keeps families out of the new supervised fit. [Reproduce the weights and the failure logs](REPLAY.md).

## Second set of drugs

We kept the same models and checked 67 compounds in 65 other chemical families. 46 had a usable extra profile. Of the ten chosen with the new inputs, nine lacked a lower reading and five lacked a growth result at the higher level.

As a further descriptive check, we found repeat data at the high level for 67 of 67. **0 passed.** None of the extra signals repeated at 10 µM. Only eight of 67 had an original reading near 1 µM.

[All additional drugs](history_drugs.csv) · [Plate results](history_repeats.csv) · [Missing slots](history_follow.csv) · [What this changes](README.md)
