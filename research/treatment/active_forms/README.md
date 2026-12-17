# Did we test the form that reaches people?

**We found three medicines with a second form in our lab data. Each had only one level tested.** Sulindac and sulindac sulfide shared a name in the archive. We matched them by structure. The sulfide changed gene activity on one of two plates. The test level was about 45 times the larger estimate of free drug in blood.

![The tested level was about 45 times the larger estimated free blood peak.](../../../docs/drug-forms.svg)

[Check each medicine](https://difflabai.github.io/alz-perturb-gan/#formmatch) · [See the lab readings](levels.csv) · [Trace the blood studies](sources.csv)

## Why the apparent hit doesn’t make a good lead

The archive calls two different chemicals “sulindac.” We checked their full structures. The product in question is **sulindac sulfide**. One plate cleared the gene target and one did not. The published profile also missed. All three observations concern the same lab level of 10 micromolar.

Two studies reported average peaks of [1.59](https://pmc.ncbi.nlm.nih.gov/articles/PMC2435402/) and [3.58](https://pubs.rsc.org/en/content/getauthorversionpdf/C4AY00730A#page=27) micrograms per millilitre for sulindac sulfide. Using [97.9% protein binding](https://www.dailymed.nlm.nih.gov/dailymed/getFile.cfm?setid=df5f89a8-70b3-40bc-8a05-8daa8c881d06&type=pdf#page=3) gives free estimates of 0.098 and 0.221 micromolar. The calculation assumes binding stays similar across levels. We have no evidence here that the test concentration is attainable in the brain.

## Why the other matches are still open

* **Estradiol.** The [estrone measurement](https://www.medicines.org.uk/emc/product/1347/smpc) from a combination product was well below the only lab level even before accounting for protein binding. Keep endogenous hormone and estrone sulfate separate.
* **Valproic acid.** We found a [blood measurement for a related chemical](https://pmc.ncbi.nlm.nih.gov/articles/PMC5762450/). It was a trough, and we couldn’t verify the exact molecular shape. We excluded it. The matching lab chemical has one reading.
* **Mycophenolate mofetil.** We checked an additional near match. The brain-cell archive lacked a mark specifying the shape of the product, mycophenolic acid. The lung and bone results cannot resolve that uncertainty.

None of these measurements supplies a second level for an Alzheimer’s comparison, improves the model comparison or establishes preservation of memory or daily skills.

## How much did this add?

| What we can compare | All 193 medicines | 183 missing lab data |
|---|---:|---:|
| Matched a product in the right cells | 3 | 3 |
| Two levels fit both sets of measurements | 0 | 0 |
| At least two plates at each level too | 0 | 0 |
| Cleared both gene checks | 0 | 0 |

We found conversion records for 34 medicines. A record can describe a product that is inactive or appears only inside cells. We checked the exact chemical in the lab against a blood measurement for that product after people took the original medicine. We never assigned a lab result to a different molecule. We scored the readings against both the measured disease pattern and ParticleGAN’s version. Neither found a two-level signal. The two scores share data.

Across the three projects we recovered **eight comparisons** for these products. Seven used a molecule already assessed separately in the same project. Fludarabine in lung cells was new to the listed screen. No product supplied a passing result for the original drug.

[Earlier decisions](../parent_levels/current.csv) · [Exposure checks](checked.csv) · [Compare all 33 rankings](coverage.csv) · [How we counted](REPLAY.md) · [Back to the main question](../../../README.md)
