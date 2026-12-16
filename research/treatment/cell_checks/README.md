# Did another nerve cell study find a treatment to pursue?

**No.** Five listed medicines met a separate cell target. All five were tested at levels far above the free drug estimate in blood. The closest was alfuzosin at about 179 times that estimate.

![The lab levels for alfuzosin, trifluoperazine, simvastatin, atorvastatin and lovastatin were about 179, 878, 1,647, 3,817 and 4,000 times the estimated free peak in blood.](../../../docs/cell-tests.svg)

[Look up the medicines](https://difflabai.github.io/alz-perturb-gan/#cell-results) · [All cell readings](cells.csv) · [Blood and gene comparisons](comparison.csv)

## What did we find?

We matched **148 of 193 listed medicines** to at least one separate cell experiment. That includes **143 of the 183** with too little information for the original checks. Of the 143, 18 had at least one cell measurement within our blood estimate. None met its target at those levels. Nine had a low cell count or energy reading in that range. These warnings cannot tell us the risk to people.

| Medicine | What happened when we checked another outcome? |
|---|---|
| Atorvastatin, simvastatin and lovastatin | All three lowered a tau marker twice with enough cell energy. None also passed the amyloid and cell count test. Trials of [atorvastatin](https://pubmed.ncbi.nlm.nih.gov/20200346/) and [simvastatin](https://pubmed.ncbi.nlm.nih.gov/21795660/) did not show a benefit on cognition in Alzheimer’s disease. |
| Trifluoperazine | It lowered the amyloid marker with 97% of the control cell count. We lack a lower-level retest. The [prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=f789e8f4-7ed2-4cac-b1b1-5068690cd0ed) warns of increased mortality in older people with dementia-related psychosis taking antipsychotics. |
| Alfuzosin | Rat nerve and support cell counts met the criteria in two of three later runs. The result was [sensitive to individual plates](../repurpose/other_cells.csv). A human cell count fell below our 90% minimum in the amyloid study. |

Blood estimates cannot establish levels in the brain. These comparisons give no reason to change treatment. A more useful result would preserve nerve cell function at a tolerable exposure, with evidence for preserving memory or everyday independence in people.

## Did the different studies agree?

We kept [human tau](../../../paper_watch/drug_screen/PROTOCOL.md), [human amyloid](../../../paper_watch/drug_screen/amyloid/PROTOCOL.md) and [rat cell counts](../glia/README.md) separate. Including the wider compound search, we matched 235, 188 and 31 compounds respectively. **None of the 175 compounds measured in both human screens passed both.** The amyloid study used cells derived from one person. An additional [test of nerve cell branches](../../../paper_watch/drug_screen/neuronal_tolerance/README.md) raises a concern about atorvastatin.

Only 36 of 269 compounds had a gene reading near the cell experiment’s concentration. Neflamapimod was the only favorable cell result with a nearby gene test. That gene test missed. It met the rat cell criteria twice, but the [Alzheimer’s trial](https://pubmed.ncbi.nlm.nih.gov/34044875/) missed its primary memory goal. [Other evidence on this drug](../glia/p38/README.md)

## What did the models add?

We applied all 33 existing rankings to the same **123 medicines** in the tau experiment. **CellGemma using drug information alone found atorvastatin and simvastatin in ten picks.** Adding measured or generated profiles found atorvastatin alone. Neither ParticleGAN search found any of the three signals. No method picked the one amyloid signal among 108 medicines. Ten random choices would average 0.24 tau signals and 0.09 amyloid signals.

All three tau signals were previously studied. The rankings targeted gene activity. With so few positives and so many methods, there was no reliable winner. [All lists](methods.csv) · [Family comparisons](differences.csv)

[How we tested this](REPLAY.md) · [Decisions by medicine](lookup.csv) · [Main results](../../../README.md)
