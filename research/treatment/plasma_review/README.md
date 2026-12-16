# Can blood studies make more Alzheimer’s medicines comparable?

**We found a limit for alitretinoin. We still need two lower gene readings.** Of 193 medicines, 10 fell short and 183 still need data. None passed both checks.

| Alitretinoin | Concentration |
|---|---:|
| Only gene test in our data | 10 µM |
| Total measured peak after oral use | 0.59 µM |
| Upper estimate for the part free in blood | 0.018 µM |

The [oral product report, section 5.2](https://www.medicines.org.uk/emc/product/7543/smpc) gives a group average of 177 ng/mL. Even if the whole amount were free, the only lab test used about 17 times that much. A [separate record](https://pubmed.ncbi.nlm.nih.gov/28169169/) gave a higher number, 0.81 µM. That still wouldn’t cover the test. Neither measurement tells us the concentration in the brain.

**Which measurements could help?** We already have growth data at two usable levels for [25 medicines](../missing_levels/comparisons.csv). Those are the most direct opportunities to collect two new gene readings. No result here establishes an effect on memory or daily independence.

## How much depended on the source?

**Only one of 46 medicines gained a comparison when we switched databases.** For vandetanib, the original estimate (0.057 µM) covered just one level. Another estimate (0.17 µM) brought in a pair at 0.04 and 0.12 µM. Both the direct comparison and ParticleGAN scored the pair below the required result. Neither database produced a medicine that passed.

All 11 medicines in this project from the shared priority list still need a second suitably spaced gene test. Finding better blood data alone cannot supply a pair.

## What changed across all three searches?

We targeted 48 medicines that already had a pair somewhere but lacked a usable blood limit. Seven gained a limit. Pritelivir in the COPD screen was the only new complete comparison. The same 48 medicines appear 85 times across the projects. Blood measurements can carry across for the same drug and route. Gene responses stay with the cell type where we measured them.

We checked two other explanations for missing data.

* **A useful result filed under a different measurement.** A total blood peak can rule out levels that are too high even if protein binding is unknown. Among 7,820 records in [ChEMBL](https://www.ebi.ac.uk/chembl/) for our wider list of 108 medicines, 145 concerned peaks or binding. We excluded 81 as nonhuman and reviewed the remaining records for the substance, route, units and population.
* **The wrong blood estimate.** [Two sources](database.csv) covered 131 distinct medicines. Total peaks differed at least 20-fold for 10, free estimates for 11. Across the 236 drug–disease comparisons, changing sources gained five usable pairs and lost ten. All five additions missed. We reproduced the [earlier coverage counts](../clinical_overlap/alternatives.csv) and checked the units, new human reports and individual samples separately.

We never counted a total alone as a free level, averaged different studies or chose the source that produced a better gene result. A missing measurement stays open. These are retrospective comparisons using the existing ParticleGAN 0.18.1 scores. We did not use a predicted value as an observation.

[Current results](current.csv) · [All remaining gaps](gaps.csv) · [What each source changed](results.csv) · [Database comparison](agreement.csv) · [Local inventory](inventory.csv) · [What we left out](reviewed.csv) · [Methods and checks](REPLAY.md) · [Plan](PLAN.md)
