# Did counting cells uncover a treatment lead for Alzheimer’s?

**No.** Images gave us two counts within the blood estimates for 23 medicines with incomplete results and no earlier growth readings nearby. None had matching gene tests at both levels. The missing measurements are still in nerve cells.

**Mitoxantrone.** It left 15% and 28% as many cells as the controls at the two lowest levels. Both warnings held up to stricter checks. We would set it aside in this search.

![Mitoxantrone in lung cancer cells. 15% and 28% of control at 0.123 and 0.041 µM.](../../../docs/image-counts.svg)

[Results by medicine](drugs.csv) · [See the model comparison](MODELS.md) · [Back to the drug search](https://difflabai.github.io/alz-perturb-gan/#image-counts)

## What did the images add?

We compared the cell counts reported in [a separate image study](https://github.com/broadinstitute/lincs-cell-painting/tree/061870127481dcd73c29df85ebcfddeac2ed0828/profiles/cell_count) after 48 hours. If there are fewer cells, a change in gene activity could reflect cell loss or slower growth. These counts cannot show whether a drug reaches the brain or protects a mature neuron.

| How far we got | Medicines |
| --- | ---: |
| Same drug in both sources | 108 |
| Two image levels within the earlier blood estimate | 42 |
| Also had gene readings near two levels | 5 |
| Also had repeat gene tests at both levels | 5 |
| Passed both repeats at both levels | 0 |

Of the 42 with images at two levels, **25** lacked growth results from our earlier PRISM screen near those levels. Of those 25, **23** were among the medicines with too little data. Four incomplete cases gained a cell count near one gene reading that lacked a growth check.

We cannot substitute lung cell counts for gene changes in nerve cells. No incomplete case had gene readings near both image levels.

We used concentrations within a factor of 1.25 of each other and required different levels for both tests. Matching reported concentrations gave 5 pairs of levels across drugs, one per medicine. Widening to a factor of two gave 7 medicines. Neither check found a drug with two repeated gene changes.

## What should we set aside?

Three of four high-level gene matches had image data. Clomipramine, which lacked the earlier growth check, showed no drop at the two high levels. Even the lowest image level exceeded its blood estimate. Belinostat and mycophenolate mofetil showed low counts at both high levels.

Belinostat and mitoxantrone alone kept warnings at two levels within the earlier estimate after stricter checks. Only mitoxantrone was in the incomplete group.

Within the [earlier blood estimates](../parent_levels/current.csv), 8 drugs had low counts at two or more levels and 2 did under the stricter rule. The estimate is a screen for plausible exposure. It cannot establish what reached the brain. No plan matched both levels within a factor of 1.25. Widening to twofold gave four pairs. Imatinib, lidocaine and quinidine had no warning. Metoprolol showed one low count in the outer row where false alarms were common.

**Why the stricter rule matters.** Seven of 112 comparisons with solvent alone raised a warning. All seven came from row A. We checked different batches, plate positions and cutoffs. A stricter warning also had to hold across repeats away from outer rows. None of the seven solvent comparisons passed that check. Counts can also change when the imaging software misses cells. A clear count cannot establish safety.

[Every level](linked_levels.csv) · [RNA links](linked_rna.csv) · [Earlier high-level matches](../specificity/README.md) · [Proposed tests](plans.csv) · [Position effects](POSITIONS.md) · [Reproduce the comparison](REPLAY.md)
