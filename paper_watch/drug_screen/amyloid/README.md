# What a second Alzheimer’s neuron screen found

**Twelve library entries lowered an amyloid marker twice after passing our initial cell-count check.** Primaquine was the only repeated signal in the earlier set of U.S. oral drugs with model-eligible structures. It also showed toxicity in a separate neuronal assay. The result supports testing whether its two effects can be separated at realistic exposure. No compound in this analysis has demonstrated preservation of memory or everyday independence.

## What we measured

We reanalyzed every pharmaceutical entry in Kondo and colleagues’ first screen, using public measurement tables rather than the authors’ nominations. They measured the extracellular amyloid peptides Aβ40 and Aβ42 and surviving cells in human cortical neurons derived from a person with a familial Alzheimer’s mutation. They adjusted peptide values for total neuronal protein. We kept the separately reported survival readout because a peptide change can coexist with damage. The laboratory, source cells, and amyloid endpoint differ from the repo’s earlier tau/ATP screen. [Raw library data](https://ars.els-cdn.com/content/image/1-s2.0-S2211124717315899-mmc2.xlsx) · [Raw retest data](https://ars.els-cdn.com/content/image/1-s2.0-S2211124717315899-mmc3.xlsx) · [Measurement methods](https://ars.els-cdn.com/content/image/1-s2.0-S2211124717315899-mmc1.pdf) · [Rules fixed before ranking](PROTOCOL.md)

| Screen decision | Result |
| --- | ---: |
| Pharmaceutical entries measured at 2 µM | 1,258 |
| At least 20% lower Aβ42 than vehicle | 184 |
| Of those 184, surviving cells below 90% of vehicle | 153 |
| Lower Aβ42, no increase in Aβ42/Aβ40, and cell count at least 90% | 19 |
| Of those 19, exact intervention retested at 1 µM | 13 |
| At least 10% lower Aβ42 and no ratio increase in the retest | 12 |

Six of the 19 lacked a matched retest. The released retests were selected by the original experimenters. The two rounds used different clones from the same donor, and the second table omits survival. The 12 show a repeated peptide response, with survival measured only at the first exposure. The count gate also matters numerically. Changing the 90% floor to 80% yields 70 initial hits, and changing it to 95% yields eight. Fourteen of 22 embedded vehicle rows fell below the 90% count floor. A low count in this table is grounds for a cell-health check. It cannot establish drug-induced death. [Every sample and verified pair](sample_results.csv) · [Counts and sensitivity](summary.json)

The twelve repeated library entries, ordered by the second Aβ42 reading, were **tioxolone, cetrimonium bromide, meticrane, dichlorophene, tulobuterol, metitepine maleate, betamipron, bromopride, thiabendazole, primaquine diphosphate, dopamine hydrochloride, and camylofine dihydrochloride**. This list covers the library across markets and formulations. It includes compounds with poor prospects for treating the brain. [All mapped parents and outcomes](parent_results.csv)

## What transferred across experiments

Fluvastatin had passed the earlier tau and ATP rule twice and then passed its two follow-up measurements. In a separate human cell screen, its Aβ40 readings were 28% and 37% of control and the second viability reading was 96%. In the new familial-Alzheimer’s screen, its Aβ42 was 87.7% and its surviving-cell count was 95.0%, so it missed the 80% Aβ42 rule. It is a good experimental control for how the same treatment can affect two different amyloid peptides. None of these observations measures preserved synapses or memory. [Independent measurements](../amyloid_check/matched.csv) · [Amyloid data](parent_results.csv) · [Repeated tau and ATP data](../market/measured_hits.csv)

## Two examples that change a decision

**Primaquine.** Aβ42 was 78.0% of vehicle at 2 µM with 91.9% surviving cells and 87.4% at 1 µM in the retest. Another human-neuron screen flagged cytotoxicity at 5 µM. The FDA label reports a mean first-day peak parent concentration of 50.7 ng/mL in plasma, about 0.20 µM total or 0.051 µM unbound using molecular weight 259.35 and the reported 74% protein binding. Neither value measures free brain exposure, and the free fraction in these assay wells is unknown. The label also identifies red-cell breakdown in people with G6PD deficiency. Finding a protective concentration in independent donor neurons below a measured, tolerable free brain exposure would change the assessment. [Assay and morphology match](market_results.csv) · [FDA pharmacokinetics and warnings](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/008316s026lbl.pdf)

**Dopamine.** Aβ42 reached 77.9% of vehicle with 94.0% surviving cells and reached 88.5% in the retest. The screen placed dopamine directly on neurons. Intravenous dopamine crosses the human blood–brain barrier only to a limited extent. It is a useful control for the difference between direct cellular activity and a drug that can actually deliver that activity in the brain. [Source measurements](sample_results.csv) · [FDA pharmacokinetics](https://www.accessdata.fda.gov/drugsatfda_docs/label/2023/018132Orig1s071lbl.pdf)

The combined registry snapshot contained 1,566 distinct marketed single-ingredient names across routes. The 613 names outside the original oral group supplied 133 additional measured, model-eligible parents, with dopamine the only additional repeated signal. The complete compound-ID cross-check yielded five marketed initial passers across routes, of which primaquine and dopamine repeated. [Registry coverage](additional_routes.json)

The original oral-market structural filter matched 336 measured parents out of 1,168 uniquely mapped parents. Two cleared the primary rule. The second, trifluoperazine, had 65.7% Aβ42 and 96.9% surviving cells, with no matched lower-concentration result. Exact salts and drugs above the chemistry model’s 900 Da cap can still be measured directly. We therefore also checked complete PubChem compound IDs for FDA ingredients and retained a separate audit of larger molecules. This post-ranking identity check recovered tamoxifen citrate and cyclosporine as initial signals. Neither had a matched retest. [Oral structural matches](market_results.csv) · [Exact formulation matches](formulation_passes.csv) · [Larger measured drugs](large_measured_drugs.csv) · [Additional FDA routes](additional_market_results.csv)

## What this tests about the earlier network

Nineteen of the 401 drugs scored by the earlier tau network had a measured amyloid result under the frozen exact-parent mapping. **None of the 19 passed the new primary gate.** With zero eligible positives the top-five and top-ten comparisons cannot tell whether the model can recover a true hit. None of the original five highest-ranked chemically unfamiliar drugs had a matched measurement here. The correlation between the older score and lower Aβ42 was −0.395 in the 19. The absence of observations for those five leaves their predictions open. [All overlapping predictions](transfer.csv) · [Original five and coverage](original_five.csv)

## Did the new model’s picks repeat?

The new five-neighbor model recovered seven actual primary hits among 50 drugs whose chemical families were held out of fitting. On joining these frozen selections to the separate lower-concentration experiment, four also passed the amyloid retest (metitepine, betamipron, dopamine and cetrimonium bromide), one missed (nialamide), and two lacked retest data. One of those two, benzalkonium chloride, is a mixture, so its primary result applies to the tested formulation. The five-neighbor list built without the surviving-cell criterion had four primary hits, of which one repeated and three lacked a retest. Because the original lab selected drugs for retesting, these counts describe what we can verify among the picks. [Every selected primary hit and retest](held_out_followup.csv) · [All four methods and denominators](held_out_followup.json) · [Model and validation](../amyloid_model/README.md)

## Reproduce the analysis

The two spreadsheets are pinned by SHA-256 in the input script. Their numeric tables and the PubChem identity snapshot are committed. The input script resolves chemical names exactly and caches results. The screen script replays offline, using the original three morphology workbooks specified in the previous screen. The all-route script replays from the committed second registry snapshot.

```bash
python paper_watch/drug_screen/amyloid_inputs.py kondo2.xlsx kondo3.xlsx pubchem-cache
python paper_watch/drug_screen/amyloid_screen.py /path/to/neurite-workbooks
python paper_watch/drug_screen/amyloid_routes.py
python -m pytest paper_watch/drug_screen/test_amyloid_screen.py
```

The 1,258 pharmaceutical rows yielded 1,174 uniquely resolved rows and 1,168 distinct parents. Two rows in the follow-up workbook test components of dimenhydrinate separately. Our code excludes both from confirmation of the combination. Seven source identifiers have leading zeros in only one workbook. The code normalizes the numeric identifier and independently verifies the name or parent. [Identity snapshot](identities.csv) · [Screen code](../amyloid_screen.py) · [Source ingestion](../amyloid_inputs.py) · [Additional registry ingestion and matching](../amyloid_routes.py)
