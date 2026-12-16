# Could we compare the models fairly for Alzheimer’s?

**Neither ParticleGAN run found a repeat gene change in ten picks.** Models using other cells found one, belinostat. Cell growth was low and the change didn’t hold up at a lower level.

We could compare 169 medicines at one high lab level. Only eight had repeat measurements at two levels within the blood estimates. None passed. Eight is too few to compare lists of ten.

![Both ParticleGAN runs found zero repeat signals in ten picks. Models using one or two other cell types each found one. Both found belinostat, which had a growth warning.](../../../docs/methods.svg)

## What could we check with existing data?

We gave every method the same medicines and ten places. A repeat means the gene change cleared the target on the first lab plate **and** on the rest of the plates taken together. Each plate is a technical repeat of the cell test.

| Question | Medicines we could check | Met the gene target |
|---|---:|---:|
| One high level, 10 µM | 169 | 2 |
| Also near 1 µM, with repeats at both | 27 | 0 |
| Two levels within the blood estimate, with repeats | 8 | 0 |
| Within the estimate, using averages even with only one plate | 8 | 0 |

Each row uses its own eligible medicines. We used the lower estimate of the free drug peak in blood for the last two rows. Azacitidine had a different pair at the higher estimate. We show all eight medicines and do not rank them. At 10 µM, 12 medicines cleared the first plate alone. Two cleared the repeat test and 0 cleared the target on every plate and on average.

**Belinostat and mycophenolate mofetil** met the gene target on the first plate and the remaining plates together. Neither met it on every plate. Both raised growth warnings in the cancer cell panel. Neither had a blood estimate covering 10 µM.

Belinostat also missed near 1 µM. For mycophenolate mofetil we lack a comparable lower measurement with repeats. Only belinostat appeared in any of the new top tens. Two different models finding the same medicine adds no replication.

The original disease pattern compares postmortem cortical neurons from 294 people with Alzheimer’s and 246 controls. Our drug tests used immature neural cells. Even without a drug, 73 of 1,286 [solvent measurements](../individual_wells/cutoffs.csv) cleared the gene threshold, another reason to check the repeats.

Blood measurements cannot establish how much drug reaches the brain. We would need a repeat in relevant human brain cells with preserved survival and function. Clinical benefit means slowing loss of memory and independence with acceptable harms.

## Which gaps should we close first?

**Cimetidine, nilotinib, nilutamide, sirolimus and thalidomide** are the [smallest set](subset.csv) that could tell us something about the same disagreements as all 25 [growth-covered pairs](../missing_levels/comparisons.csv). This is a way to compare lists. It gives no reason to take these drugs.

Imagine two lists each pick the same medicine. Whichever way it turns out, the difference between the lists stays the same. We counted only medicines chosen by one side.

| What two new gene levels per medicine could cover | Count |
|---|---:|
| Possible pairs with growth data | 25 |
| On a list where they could affect the difference | 11 |
| Smallest set reaching the same sides of those disagreements | 5 |
| Comparisons reached, out of 64 | 51 |
| Comparisons reached on **both** sides | 15 |
| Additional comparisons we could settle completely | 0 |

Nilotinib was on the second ParticleGAN list and absent from the fingerprint list. The five tests could touch both sides of 15 comparisons. None covers both sides against either chemical baseline. Blood levels also leave brain exposure unresolved.

Two ParticleGAN runs against 32 other methods give 64 comparisons, many with overlapping picks. We tried every subset of relevant medicines. We counted each side once when at least one missing result on that side could be checked. The smaller set does not cover every missing drug. Even if every planned pair gave a clear answer, the remaining gaps could still prevent a decision. [Every difference](bounds.csv) · [Missing drugs](information.csv) · [Alternatives](strategies.csv)

## Why the model counts changed

The earlier test counted a single gene result. The model using two other cell types found five in ten. ParticleGAN found one, then two. We went back to individual samples and required repeat plates in neural precursor cells. That left 169 of the 172 original medicines. 3 needed an identity check. The [original lists](original.csv) keep those results unknown. The chart uses fresh top tens from the [unchanged rankings](../repurpose/rankings.csv) among the medicines we could check. Neither analysis alters the [full lab decisions](../plasma_review/current.csv).

ParticleGAN 0.18.1 combined chemical features, our trained assay networks, Google’s CellGemma and measurements in other cells. Replacing generated cell profiles with measured ones left the number of repeats in each final ten unchanged. We report all 33 methods. These are retrospective results. The same drug and lab samples can appear across methods.

[Plan and selections before scoring](https://github.com/difflabai/alz-perturb-gan/commit/798acba8f372a11a280af3bb880139313dda51a3) · [All model scores](methods.csv) · [Every repeat signal](signals.csv) · [Earlier chart](original.svg) · [How to verify](REPLAY.md)
