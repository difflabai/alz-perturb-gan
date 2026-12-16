# Which Alzheimer’s tests can reuse cell data?

**Six of nine two-lab plans fit the blood evidence.** We found lower levels for albendazole. Nilutamide still fits at the original levels. Both drugs need two gene readings and evidence that they reach the brain.

**Nilutamide would tell us the most about disagreements between the lists.** It divides 230 of 528 pairs. We have two growth checks, but still need both gene readings. The [blood study](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2016/207631Orig1s000.pdf#page=124) was in men with prostate cancer. It tells us nothing directly about memory or the amount reaching the brain.

![24 proposals. Keep 14, move 2 lower, set aside 4 and check blood data for 4.](../../../docs/blood-fit.svg)

[Look up the medicines](https://difflabai.github.io/alz-perturb-gan/#blood-fit) · [Every proposed pair](plans.csv) · [Human studies](studies.csv) · [How to reproduce](REPLAY.md)

## What changed?

**Moving lower saved two experiments.** The original albendazole pair required at least 0.165 µM including the growth check. Our [four parent estimates](https://pmc.ncbi.nlm.nih.gov/articles/PMC8082448/) were only 0.018 to 0.053 µM. Both labs already covered lower levels. For zolmitriptan one lab did. Domperidone depends on the group. The estimates for aripiprazole fall below the planned levels, and the temozolomide study alone could not establish a free level.

We checked **24 plans** where at least one lab had useful growth measurements. 16 still fit after we checked the amount of the original drug in blood, including two at lower levels. The 6 with the strongest records from two labs are **albendazole, cimetidine, lidocaine, nilutamide, quinidine, riluzole**. We kept 2 [earlier exclusions](excluded.csv) separate.

## Did a medicine pass?

**No new medicine passed.** We applied the blood evidence to 24 medicines in this search, including the proposals. We found a usable estimate for 20.

All 24 were incomplete in the original test. For 20 we could estimate a free blood level, but none had two usable gene measurements in the combined profiles under those estimates. For the other four we lack a comparable free estimate. [Check the original and alternative results](decisions.csv). The main search keeps its original estimate so the comparison can be repeated.

## What can we learn about the models?

Of the 10 proposed medicines on at least one top-ten list, **6 still fit**. A gene test for each would tell us something about 443 of the 528 comparisons, down from 450 before this check. **None would be fully covered.** The remaining gaps include medicines with no suitable growth test. We counted a difference only if the lists disagree about including that medicine. [All 33 lists](lists.csv) · [Why identical picks cannot show an advantage](../what_changes/MODELS.md)

These are plans for missing measurements. The free drug estimate usually comes from a peak in blood and an estimate of protein binding. It cannot tell us how long a level lasts or how much reaches the brain. Growth in a cell line cannot establish benefit or acceptable harms in people.
