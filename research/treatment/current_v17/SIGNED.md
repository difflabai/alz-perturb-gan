# Did a wider search find a treatment for Alzheimer’s?

**Nine of 20 passed the tau checks, down from 11.** Eleven remained unclear. ParticleGAN proposed 16 extra compounds, including five that passed. A vote changed two picks and left the total at nine. A random forest got 12 passes and seven unclear results.

![The earlier tau rule had 11 passes. The wider search and the vote had nine each, with 11 unclear. The forest had 12 with seven unclear.](../../../docs/signed.svg)

## Which medicines came up?

**No medicine on our lists** was among the extra 16 compounds or the final 20. All 20 changed the [tau reading](https://pubchem.ncbi.nlm.nih.gov/bioassay/1460). For 11 of them the [control](https://pubchem.ncbi.nlm.nih.gov/bioassay/1463) could not rule out interference. Nine passed and had also passed the first measurement. These readings come from the same experiment. This evidence cannot establish that a drug preserves daily skills.

Of 15 previously catalogued compounds, nifedipine and daunorubicin had passed the later tests. Neither made this list. In [our review of nifedipine](RECHECK.md), the amount used in human neurons exceeded a reported peak blood level and the energy tests disagreed. A change in the search does not resolve that exposure or safety problem.

Resolving interference and testing cell function at plausible brain exposure would change this decision. Another ordering of the same uncertain measurements cannot establish a memory benefit. [Our comparison in people](SECOND_GENE.md)

## How the model chose

We gave [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0) **16 predictions per compound**. In [the first version](ITERATION.md), every prediction could only add to the score. A misleading signal could only be ignored. This time the model could also count it against a compound. We kept the same chemical families together and set aside one group of families at a time. Each method got five choices in each of the four groups.

**972 compounds in 482 families. There were 115 documented passes and 327 unclear outcomes.** An inconclusive control uses up a slot. We gave no credit for missing tests. Success requires all later checks for a compound. Previously catalogued means a prior list or a link to a phase 4 record. It does not prove availability, suitability or safety. [All catalogued matches](signed/registered.csv)

| How we picked 20 | Passed | Unclear | Passing families |
| --- | ---: | ---: | ---: |
| Nonnegative weights | 11 | 9 | 9 |
| Allow negative weights | 9 | 11 | 9 |
| Fixed examples | 11 | 9 | 9 |
| Random weights | 10 | 10 | 10 |
| Small changes | 9 | 11 | 9 |
| Match training spread | 10 | 10 | 10 |
| Random forest | 12 | 7 | 10 |
| Shuffled training | 4 | 8 | 4 |

The forest here is the random forest predicting the whole test. We used the same budget for every comparison. The difference between the new ParticleGAN rule and that forest ranged from **−6 to 3** passes in 10,000 paired resamples of chemical families (central 95%). Compared with the earlier rule, it ranged from **−5 to 2**. No comparison cleared the rule. We needed a clear advantage over all [22 comparisons](signed/tests.csv). We did not promote this rule.

## Where did the extra proposals go?

We scored 64 starting sets of weights on the training groups. We used the best 24 as examples. Each round, two independently seeded fits each proposed 24 new sets of weights per held group after 1,200 training steps. We kept the best training choices for the next round, then averaged the two winning sets of weights. The table counts a compound once if any proposal up to that round placed it among its group’s first five and no starting list did. We never credit the entire pool as a shortlist.

| Round | Extra compounds so far | Passed | Unclear | Extras kept | Passes in final 20 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7 | 3 | 2 | 0 | 11 |
| 2 | 14 | 3 | 4 | 0 | 11 |
| 3 | 15 | 4 | 4 | 0 | 11 |
| 4 | 16 | 5 | 4 | 0 | 9 |

Over four rounds the model reached **16 extra compounds** in 768 proposals, including 6 that [positive weights could not reach](CHOICE.md). None of these previously unreachable ones passed. The final lists took all 20 choices from the original pool of 103 compounds. The final sets of weights put an average of 4.3% of their total absolute weight on negative terms. A negative weight discounts a prediction. It cannot tell us whether a drug is harmful.

With a quarter, half and all the training families, the numbers of passes were **7 (7 unclear), 7 (11 unclear), 9 (11 unclear)** respectively. At full size the two individual seeds found 9 and 11 passes. We completed 96 new ParticleGAN fits and reused the first rounds and fixed examples from the previous comparison. All 224 fit records here had proposals. [Training histories](signed/progress.csv) · [Choices in each group](signed/diversity.csv) · [All comparisons](signed/orders.csv.gz)

## What if we reserve one slot?

After seeing the results above, we [fixed a second rule](AGREEMENT_PLAN.md). We kept the first four in each group. We then took an extra compound if we had one, choosing the one that appeared most often. Our [choices](https://github.com/difflabai/alz-perturb-gan/commit/2feac67fdee095befcb2f5b108127f3094366f51) preceded the new grade. We already knew the assay results. These votes reuse predictions and do not count as independent measurements.

One pass and one unclear result replaced a pass and an unclear result. There was no extra choice in the other two groups. With extra resources we would have spent two slots to find one pass and one unclear result.

| Group | Extras | Votes out of 192 | Extra substance | Its test | Previous fifth |
| ---: | ---: | ---: | --- | --- | --- |
| 1 | 0 | — | Kept fifth | — | unknown |
| 2 | 2 | 4 | [24785583](https://pubchem.ncbi.nlm.nih.gov/substance/24785583) | unknown | unknown |
| 3 | 14 | 5 | [3713821](https://pubchem.ncbi.nlm.nih.gov/substance/3713821) | pass | pass |
| 4 | 0 | — | Kept fifth | — | unknown |

Groups 1–4 correspond to folds 0–3 in the data. Voting on the entire list found 11 passes. Giving more points to earlier positions found 10. For the one-slot rule the paired 95% range versus the learned rule was −2 to 2 passes. The rule cleared 0 of 39 comparisons. We will not use it to advance a medicine.

[Extra tests](agreement/spending.csv) · [Every substitution](agreement/slots.csv) · [All proposal votes and outcomes](agreement/evidence.csv.gz) · [Paired checks](agreement/tests.csv)

## How to check

Both comparisons use the same previously studied compounds. The [search plan](https://github.com/difflabai/alz-perturb-gan/commit/bfea28057b046add1901e78019f52504ce913021) came before training and the [ordered lists](https://github.com/difflabai/alz-perturb-gan/commit/2533b5fce06b030528a701ddc05b8fa17b040ed6) before grading. We [registered the voting idea](https://github.com/difflabai/alz-perturb-gan/commit/ac81c6708e595aced980544ccbdbab15a205922a) separately. This is retrospective development. The [original assays and limitations](RECHECK.md) still apply.

From this directory with the [project environment](README.md), replay the stored proposals, selections, paired comparisons and chart.

```sh
python signed_fit.py --check
python signed_eval.py --check
python agreement_fit.py --check
python agreement_eval.py --check
python signed_chart.py --check
python -m unittest test_signed test_agreement test_signed_grades
```

Add `--refit` to the first check to repeat the new training with the released package. See the [original training settings](ITERATION_PLAN.md). No fit in this comparison used a private patch.
