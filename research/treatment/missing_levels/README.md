# Which missing tests could change the answer for Alzheimer’s disease?

**25 medicines have growth data we could reuse.** We still need two gene readings for each, 50 in all before repeats. We moved 7 of the proposed pairs to lower levels. **No new medicine passed.**

[The 25 comparisons](comparisons.csv) · [What’s missing for all 183](gaps.csv) · [Find a medicine](https://difflabai.github.io/alz-perturb-gan/#needed) · [Reproduce](REPLAY.md)

**Imatinib, temozolomide and thalidomide have the best coverage for growth.** Two tests measured growth at the same levels. They used cancer cells. We have no evidence from this comparison that the drugs preserve memory or daily function.

Cabozantinib and tivozanib looked interesting only when we ignored the blood limits and skipped failed readings. The underlying samples did not reproduce those findings. [Individual samples](../individual_wells/README.md)

## Would one more reading help?

We asked what could change if every new reading turned out well. We kept the old measurements and used the same rule to select two levels. The higher level is the highest available within the estimated blood limit. The lower one is the highest at or below half the first.

| What the published gene data let us do | Medicines |
|---|---:|
| Need to verify the drug form first | 2 |
| Need a positive lower estimate for free drug in blood | 28 |
| Need two new readings even to form a pair | 146 |
| One would complete the pair but the existing reading missed | 7 |
| One could give a favorable gene result if the new reading passed | 0 |
| **Still open** | **183** |

For one of the seven misses, changing both levels is possible in principle. For the other six, the higher reading is already at the top of the lab range. A missing measurement stays missing. These calculations do not tell us that a drug failed in people.

## Could we have missed a better pair?

We tried every pair at least twofold apart, even ones that skip failed readings. We also went back to the underlying lab samples. Both summaries use the same experiment. They are not independent replications.

| Open cases with verified identities | Published profiles | Individual samples |
|---|---:|---:|
| Pairs we checked, including levels above the blood limit | 377 | 386 |
| Both levels met the gene target with the original reference and ParticleGAN | 12 | 0 |
| Also met the original growth check | 2 | 0 |
| Met the gene target twice within a recorded limit, even using the more favorable estimate | 0 | 0 |

160 of the 181 medicines in this check had a blood estimate or an upper bound. The rest have no verified estimate here. With the individual samples we could not find a single pair where the two versions of the disease pattern agreed on a favorable gene change, even ignoring blood levels. [Every medicine](windows.csv) · [Pairs that looked promising in at least one check](sensitivity.csv)

## How we chose the 25 comparisons

The same pair still works for all 39 earlier plans without a growth warning nearby. Amoxapine looks possible with one blood estimate but the other estimate is too low. We also left out three alternatives for drugs that already had growth warnings at other levels.

We looked for two growth measurements from the same screen at levels that would be selected with either version of the gene data. Both must fit the other blood estimates we have and still fit if we halve the lowest active estimate. We checked nearby growth warnings and set aside pairs that skip a failed gene reading. The resulting list is for planning measurements. It ranks neither clinical benefit nor safety.

Across the three projects, the [64 comparisons](cross_project.csv) cover 51 medicines. Eleven could use the same pair of levels in more than one project. **9 of those eleven** are in this study. Each cell type still needs its own measurements.

### Can we tell which model was better?

**No.** 11 of these 25 were in at least one of the 33 top tens. Nilotinib was in the second ParticleGAN top ten. Domperidone and nilutamide were in both CellGemma lists based on gene profiles. A place in a list is a prediction. There are no measured outcomes for the new pairs. [What each model is missing](methods.csv)

[Earlier plans](planned.csv) · [All alternatives](options.csv) · [Reasons by medicine](same_pair.csv) · [Exact minimum counts](minimum.csv) · [Methods and limits](REPLAY.md)
