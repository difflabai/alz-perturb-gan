# What did the missing blood studies change for Alzheimer’s disease?

**We could check vandetanib in some studies. It fell short.** Other studies found too little drug in blood to compare two lab readings. We kept it in the incomplete count.

The main count is unchanged. **183 of 193** medicines still need data. The ten we could assess all fell short.

The question is whether two tests in cells used levels people could reach. Only some of the drug in blood is free. The rest is bound to proteins. If every lab level is above even the total in blood, a better measurement of the free share won’t rescue those tests.

## Where did we fill in a blank?

We found measured peaks for **4 of 20** medicines without a usable blood estimate. 16 still lack one. For danazol, dicyclomine and procarbazine, all gene tests were above the highest verified total blood concentration. Better binding measurements alone cannot rescue those tests. Metaxalone had one reading and no verified free fraction.

**Why did tivozanib drop out?** The [highest study mean we checked](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2021/212904Orig1s000MultidisciplineR.pdf#page=266) was 110 ng/mL. For two lab readings to fit, at least 49.6% of that would have to be free. The [reported share](https://www.ema.europa.eu/en/documents/product-information/fotivda-epar-product-information_en.pdf#page=14) is under 1%. ParticleGAN cleared both checks only in the calculation that ignored binding. The direct comparison and individual samples still fell short.

**Procarbazine was a ParticleGAN pick.** Its measured blood level tells us to look for lower lab tests. It gives us no new evidence of benefit.

[See the studies and product matches](bounds.csv) · [What changed for each medicine](updates.csv) · [All results](current.csv)

## When does a different study make a comparison possible?

We checked 45 group summaries for 3 medicines where we already had a blood estimate. Two readings fit for one medicine under some conditions. The gene change fell short in both the direct comparison and ParticleGAN whenever a pair fit. **No medicine had a pair across the full range of studies.** These stay in the incomplete count.

| Medicine | Pair fits across all binding estimates in at least one group? | Two plates at each level in at least one pair? | Gene result |
| --- | --- | --- | --- |
| Vandetanib | Yes | Yes | Fell short |

Columns can refer to different groups. Repeated plates can check a measurement error. They do not add more people. The blood studies used different forms, schedules and populations. The highest measurement is no guarantee of safe or typical exposure, or of the amount that reaches the affected tissue.

[Every study group and result](alternatives.csv) · [How we checked sources](REPLAY.md) · [What we could measure next](../missing_levels/README.md) · [Back to the project](../../../README.md)
