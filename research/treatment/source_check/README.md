# Would a different blood study change the Alzheimer’s disease results?

**For 139 medicines, we found just one level in the main gene data.** A better blood estimate alone can’t give us a second reading. For 38 others, we would need more than twice the earlier lower blood estimate to compare the readings we have.

Azacitidine was the only completed comparison we flagged. We checked eight study summaries. Two readings fit in all eight and the gene changes fell short every time. **No new medicine passed.** The [original count](../parent_levels/current.csv) describes one set of assumptions. A failed test at those levels does not rule out effects at other levels.

[Check a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Study results](summary.csv) · [All blood measurements we checked](checked.csv) · [Where two readings become possible](coverage.csv) · [Reproduce](REPLAY.md)

## Why a different study matters

A [study of tablets](https://pmc.ncbi.nlm.nih.gov/articles/PMC4546409/#pone.0135520.t002) put our free estimates for azacitidine between 0.21 and 0.48 µM. Four [injection summaries](../bounds/clinical.csv) put them between 2.70 and 16.05 µM. A pair was available from 0.12 µM. We kept each study separate. Neither the direct check nor the ParticleGAN check found a pair that passed. The individual samples agreed.

The [catalogue](../parent_levels/README.md) had eligible records for 9 of the 10 medicines we could originally assess. We read the sources where even the highest listed total was too low for two readings or where our lower free estimate was at least four times that total. A source can describe a different study, route or formulation. A discrepancy alone does not establish an error. We found no verified transcription error in the original decisions.

A separate [two-source comparison](../plasma_review/agreement.csv) covered 1 of the 10. Both estimates still permitted a pair.

## Would we still have two readings at a lower peak?

We kept the lab tests fixed. We lowered the estimated peak of unbound drug in blood for each medicine. These are hypothetical changes, not measurements or proposed doses.

| Blood estimate | Medicines with a pair | With at least two plates at each level |
|---|---:|---:|
| Earlier lower estimate | 10 | 10 |
| Half as high | 10 | 10 |
| One tenth as high | 5 | 5 |

The last column asks whether such a pair **exists**. The original rule picks the highest reading within the limit, then the highest at or below half that level. We checked every point where that choice could change, using the direct and ParticleGAN scores separately. Plates repeat the lab work. They do not add donors.

No lower pair cleared both checks. For lamotrigine the gene change met our threshold twice at lower levels but we lacked the matching growth data. The individual samples missed the gene target.

## What would close the 183 gaps?

| Where to start | Medicines |
|---|---:|
| Just one level in the main gene data. Find a second measurement. | 139 |
| Two levels exist. We lack a positive lower estimate of free drug in blood. | 4 |
| The lowest pair is above the current lower estimate. Look for lower tests or verify the blood estimate. | 38 |
| Resolve the identity of the tested material first. | 2 |

For all 38 with a positive lower estimate and a possible pair, even doubling the estimate would be too little. Only cabozantinib and tivozanib could appear to pass using any hypothetical peak, even one above the blood estimates. Neither held up in the individual samples.

The [individual samples](../individual_wells/README.md) do not add another in-range pair.

[Which missing tests could change the answer?](../missing_levels/README.md) · [Where the models helped](../plate_order/README.md)
