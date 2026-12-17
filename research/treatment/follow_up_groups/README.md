# Did trazodone users report fewer memory problems?

**We found no clear advantage for trazodone.** We compared 962 older adults. New cognitive problems were about as common with trazodone as with the other medicines.

![New cognitive problems. 49 of 406 on trazodone and 73 of 556 on other medicines.](../../../docs/follow-up-groups.svg)

## How did people fare on trazodone?

We compared 421 adults taking trazodone with 572 taking mirtazapine, zolpidem or eszopiclone. They were at least 60 and had no reported cognitive limitation at the first interview. Most had a later assessment. We did not know whether people were taking the medicines for sleep, mood or another reason.

| New problem | Trazodone | Other medicines | Adjusted difference per 100 (95% interval) |
|---|---:|---:|---:|
| Confusion, memory, decisions or supervision | 49 / 406 | 73 / 556 | +1.5 (−3.0 to +6.0) |
| Need for help with everyday activities | 16 / 366 | 26 / 502 | +0.1 (−2.8 to +2.9) |
| Serious trouble concentrating, remembering or deciding | 25 / 296 | 25 / 336 | +1.7 (−3.6 to +7.0) |

The first two questions used interviews one and three, excluding the respective problem at entry. The third used interviews two and four, starting in 2013. The groups overlap. None required an Alzheimer’s diagnosis.

The raw difference on the first question was −1.1 people per 100. With survey weights alone it was +2.7, and after balancing the groups it was +1.5. The direction changed across time periods. Neither zolpidem nor mirtazapine alone gave a clear answer. A comparison against sertraline gave +0.6 (−4.9 to +6.0). Both ParticleGAN runs picked trazodone. The [short trial](../missing_reports/README.md) found better sleep. We have no new support for using it to preserve daily independence.

## What about celecoxib?

We checked 276 people taking celecoxib and 1,032 taking one of three alternatives for arthritis. The groups reported 28 and 77 new cognitive limitations. After adjustment, the difference was +2.5 per 100 (−0.8 to +5.9). The choice of comparison medicine mattered.

| Alternative | People with a new limitation on that drug | Adjusted difference per 100, celecoxib minus alternative |
|---|---:|---:|
| Ibuprofen | 15 / 250 | +5.6 (+1.7 to +9.4) |
| Naproxen | 25 / 271 | −0.4 (−4.8 to +4.0) |
| Meloxicam | 37 / 511 | +1.8 (−2.0 to +5.6) |

**Keep the ibuprofen comparison visible as a concern.** The difference remained after adjusting for nine main comparisons (adjusted p = 0.046). It stayed positive when dropping one starting year at a time. One person contributed 29% of the weighted events in the ibuprofen group. There was no clear difference in the later era alone or in needing help with tasks. There were too few events for a reliable sustained-use comparison. Nonprescription use, reasons for treatment and baseline pain could all differ. We cannot infer that celecoxib harms memory or that ibuprofen protects it. The naproxen comparison reuses the earlier survey participants. The additional adjustment for use of the other study medicines slightly changed the estimate.

## How to read the differences

A positive number means more people on the first medicine had the problem. The charts show the people counted in the survey. Adjusted percentages give more weight to people whose histories look similar across treatment groups. The intervals account for the survey design. The intervals are for individual comparisons. We also checked how often a difference this large might appear across all 9 main comparisons. Only 8 had enough people, events and overlap to estimate a difference. None of the combined groups met all our criteria. A missing result tells us we do not have enough information.

We used public [MEPS survey records](https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h257/h257doc.shtml) from 16 panels starting in 2008 through 2023. People were already taking medicines when the study started. [Prescription purchases](https://meps.ahrq.gov/mepsweb/data_stats/download_data/pufs/h248a/h248adoc.shtml) can miss nonprescription use or have masked names. We cannot tell exactly how much medicine anyone took, why they took it, how long they continued or which side effects they had. Differences in prior health, care, timing and loss to follow-up can change the estimate. These comparisons do not justify changing treatment, replace a missing lab result or test whether ParticleGAN predicts benefit.

## Audit the comparison

* [Selection and decision rules](https://github.com/difflabai/alz-perturb-gan/blob/84dafb11fe6269c4c20b73d070e637e9e4101c13/research/treatment/follow_up_groups/PLAN.md) · [Group counts committed before outcomes](https://github.com/difflabai/alz-perturb-gan/blob/8e60ed699d687f3dd4565dd954c902956f077b8b/research/treatment/follow_up_groups/groups.csv) · [All main comparisons](results.csv) · [Planned checks](checks.csv)
* [Weight sensitivity](weighting.csv) · [Leave-one-out ranges](sensitivity.csv). We added these checks after seeing the results. They include balancing after equal starting weights and limiting weights to the 95th percentile within each group. We refit after removing whole survey panels or sampling clusters. We report only ranges and skip removals with fewer than ten events or nonevents on either side or poor overlap. These checks are descriptive.
* [Replay and source checks](REPLAY.md) · [Adjusted comparison code](effects.py) · [Study population](baseline.py) · [Outcome fields](followup.py)
