# Did going beyond the product lists help with Alzheimer’s disease?

**Laduviglusib looked promising on average. Most plates missed.** Six of 13 met the gene target at the higher level and five of 15 at the lower level. [Check the separate plates](../wider_plates/README.md)

## What the original combined readings showed

The earlier report used combined measurements. We separated the plates to see how much they agreed.

We screened 1,390 additional compounds outside the two product lists. **2** could pass both checks at some assumed blood level. None had consistent repeats at both levels. Some may be sold elsewhere or under another name. Our screen cannot establish availability.

| Compound | What limits the result? |
|---|---|
| Saracatinib | Two of three gene profiles passed at the lower level and one of two at the higher level. Our ParticleGAN profile also missed the higher level. The [Alzheimer’s trial](https://jamanetwork.com/journals/jamaneurology/fullarticle/2737805) found no clear advantage on the primary brain scan measure, cognition or daily function. |
| Laduviglusib | Four of five gene profiles passed at each level, and the average agreed with ParticleGAN. Both levels relied on a single growth result. [CHIR99021](https://pubchem.ncbi.nlm.nih.gov/compound/chir-99021) was given locally in a [hearing study](https://pmc.ncbi.nlm.nih.gov/articles/PMC8279894/). That cannot tell us how much reaches the brain. |

For saracatinib, the higher lab level was 3,330 nM. The trial reported **36 nM** free drug in blood on average over weeks 13 to 52. These describe different measurements. The average cannot set a peak. The [separate experiment on electrical activity](../current_v17/README.md) used much lower levels. A result in one cell line cannot establish a memory benefit.

[All 2 possible ranges](review.csv) · [Human studies and chemical identity](sources.csv) · [Main report](../../../README.md)

## How we checked

We revisited all structures marked `other` or `history` in the [expanded search](../extended/REPLAY.md). We knew the measured results before this review. At every possible free blood peak, select the highest measured concentration at or below it and the next highest at most half as large. The next measured concentration ends the range. A higher peak can change the selected pair. We retained every range in which both gene averages exceeded the original cutoff and both growth checks cleared 80% of untreated growth. No drugs were added to the main list.

We replayed the [earlier checks](../extended/FOLLOWUP.md) on each selected pair. We counted individual profiles above the cutoff, distinct growth measurements and agreement with the ParticleGAN 0.18.1 pattern. There was no second disease pattern in this dataset. Those fields are blank. Repeats are separate archived profiles, not additional people.

The exposure calculation is illustrative. We divided each necessary level by the study’s total peak to find the fraction that would have to be free. We converted ng/mL to µM using parent masses calculated from the matching [Open Targets](https://platform.opentargets.org/) structures with RDKit 2025.09.6. Values above 1 are impossible fractions. An upper bound on a fraction can rule out a pair in that scenario but cannot establish it. A group summary cannot rule out other exposures or show a concentration in tissue. We did not equate peaks in blood with 24 hours in cells. Blank entries are unknown or inapplicable.

Run in this directory with Python 3.11 or newer. The source rows are transcribed from the linked reports. The program verifies the inputs, matches complete chemical identifiers, rebuilds all qualifying ranges and compares them to the [saved ranges](../extended/windows.csv).

```sh
python3 -B windows.py --check
python3 -B -m unittest test_windows
```
