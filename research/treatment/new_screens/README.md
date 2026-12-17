# Do four more studies fill the Alzheimer’s gaps?

**We found two lab levels for 14 more medicines in other cells.** None repeated the change at both levels within our blood estimates. We still need the nerve cell tests.

![Of 183 medicines with too little data, 55 had new readings in other cells, 24 had a level inside our blood estimate, 14 had two in one screen and none repeated the change at both.](../../../docs/new-screens.svg)

[Find a medicine](lookup.csv) · [What we fixed in advance](PLAN.md) · [Reproduce the results](REPLAY.md)

## What could we compare?

We started with 183 medicines missing a result. We found gene readings for 55 of them in liver, breast cancer or bone cancer cells. Only 24 had a usable reading at a level within our estimate of free drug in the blood. For 14 we could check two levels at least twofold apart in the same study. We asked if the drug shifted gene activity away from the disease pattern each time. **None did.**

Bezafibrate, caffeine, erythromycin, fluconazole and propofol had two exact matches in both cell types. All five missed. No nerve cell result could be filled in from these tests.

**Across the full list, including drugs we had checked before**, 16 of 57 medicines had sufficient data for that two-level test in at least one study. These other cell types can tell us whether a signal appears elsewhere. They cannot fill in a missing nerve cell test or tell us if a medicine will preserve memory or everyday independence. Our [treatment decisions](../parent_levels/current.csv) stand.

## Did two different cell types agree?

We compared liver cells and bone cancer cells after 24 hours. We kept only matching substances and levels within the blood estimate. A repeat required at least two plates per level in each cell type.

| Check | Medicines |
| --- | ---: |
| Exact levels available on paper | 7 |
| Usable readings in both studies at both levels | 7 |
| Also usable on every planned plate | 6 |
| Two usable levels if labels could differ by 1% | 7 |
| Gene change at both levels in both cells, either way | 0 |

Five of the seven were missing original results. The two others had previously fallen short. For one of the seven comparisons, one level also had an original nerve cell measurement. **None had both matching levels in the original cells.** Using a higher blood estimate, the drug-free threshold, the ParticleGAN pattern or a different way to compare genes also yielded no two-cell repeat. We kept [every failed comparison](comparisons.csv.gz).

## What looked promising at first?

Topotecan met both gene cutoffs in the second liver screen at 1 and 10 µM. Our upper blood estimate was about 0.10 µM. The newer NCI growth panel gave 17% and 7% of the usual signal at those two levels. The older panel gave 40% and 28%. The [drug label](https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid=7636bc1e-77b6-46ad-9df0-c8bb1c5e503f) warns of severe bone marrow suppression. These findings do not support using topotecan for Alzheimer’s.

[Nearby growth tests](nearby.csv) · [Every gene reading](levels.csv.gz) · [Agreement with the original cells](agreement.csv)

## Did ParticleGAN pick better medicines?

**No advantage here.** Among the original ten choices from each of 33 rankings, at most 4 had usable results in both new screens at exactly 10 µM. We gave every method the same 16 previously ranked medicines with matching labels and locked its top ten again before scoring. Both screens had usable results for 16 of them. No medicine met the gene target in both. No method found a hit among the 14 ranked medicines in a separate liver screen at that level either. This high concentration tests the predictions. It often exceeds our blood estimates.

We also compared the order of the predictions with the weaker response in the two cells. A rank correlation of 1 means the order matches exactly. Zero means no consistent ordering. The two ParticleGAN runs scored 0.165 and 0.138. Substituting measured data scored 0.165 and 0.138. That is too little evidence to favor ParticleGAN. We used the archived ParticleGAN 0.18.1 runs and the [shared Alzheimer’s formulation](../formulation.source.json). We did no new fitting here.

[33 methods](methods.csv) · [Per-drug results](outcomes.csv) · [Differences and uncertainty](contrasts.csv.gz) · [Controls and checks](signals.csv)
