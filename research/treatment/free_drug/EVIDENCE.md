# What the study reports actually support

This record covers all three searches. The [group table](groups.csv) and [results by pair](group_pairs.csv) are local to this disease. Each entry in [the source file](human.csv) has units, route, source and qualifications. The eight riociguat entries come from [the previous review](../active_parent/studies.csv). Visits, formulations, study groups and alternate calculations are separate rows. They can include the same people. The exposure studies did not assess our three treatment questions.

## Five newly possible comparisons in the averaged data

“New” here means a pair fits in some part of the new range where none fit in the old range, holding our total source fixed. A pair doesn’t prove the drug helps. The three medicines accounted for five drug and disease combinations. Both measured and ParticleGAN gene scores fell short in all five. There were also nine losses.

| Drug | Where a pair appeared | Evidence from people |
|---|---|---|
| Ambrisentan | Lung and bone | With 1.2% free, one of four group means covers the first two levels. With 2.7%, three do. All miss. |
| Suvorexant | Lung and bone | Four study estimates of free peaks fall below even the first reading. |
| Riociguat | Lung | At 5% free none of eight reported group peaks cover two levels. With 20.5% free, three do. All miss. |

**Ambrisentan.** We used [Table 11.8 and the following discussion](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2007/022081s000_ClinPharmR_P8.pdf#page=1) and the [European product information, section 5.2](https://www.ema.europa.eu/en/documents/product-information/volibris-epar-product-information_en.pdf#page=16). The first two means are from healthy participants. The next two are from pulmonary arterial hypertension groups. The highest mean was 1,223.3 ng/mL in three people, with a gap in sampling. At 1.2% free this gives 38.79 nM, above 28.49 and 9.50 nM. Coverage disappears if this estimate falls by more than 26.6%. Halving it is a stress test. The 2.7% estimate also changes which pair fits in that group. Do not select the fraction to get a preferred outcome.

**Suvorexant.** The [hepatic study](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2014/204569Orig1s000ClinPharmR.pdf#page=93) reports 6.710 and 8.161 nM. The [renal study](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2014/204569Orig1s000ClinPharmR.pdf#page=98) reports 0.009 and 0.008 µM. Each group has eight people. These estimates use study-specific in vitro binding and measured totals. The largest rounded value is 9 nM. The lowest lab reading was about 9.50 nM. Group averages cannot exclude higher values in some people. We would not rely on a generic 5% free assumption.

**Riociguat.** We reused [reported peaks across eight groups and regimens](https://pmc.ncbi.nlm.nih.gov/articles/PMC4809663/) with [approximately 95% binding](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=7b57509a-3d5d-41d4-8fed-1471e26372a3). The higher fraction in [the archive](binding.csv) makes the lung comparison possible in only three scenarios. In the bone screen the relevant first pair is different.

## Which missing results could distinguish the extra-lab searches?

We kept the ten choices in each [comparison](../borrow_cells/methods.csv). Seven of the missing results in the [three-project comparison](https://difflabai.github.io/copd-perturb-gan/searches/#differences) were waiting on exposure information. These seven are separate from the five gains above.

| Medicine | Search | What still blocks a direct comparison |
|---|---|---|
| Brexpiprazole | Bone | Eight [earlier human group totals](../media_limits/sources.csv) with 0.2% free give at most 1.685 nM. The earlier upper estimate was 12.64 nM rounded up. Even that does not reach the first reading at 41.15 nM. |
| Podofilox | Bone | The [highest reported serum value](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=d2e70c5e-d4a9-4295-9eff-517ffb974e61) was 17 ng/mL after topical use. That is about 41.02 nM **total**, just below the 41.15 nM needed for averaged tests. A 28.49 nM reading from one plate could pair with 9.50 nM if about 69.45% were free at that highest value. The pair missed and needs replication. |
| Adenosine | Bone | We did not establish a reliable parent peak. [Background, sampling and variability](https://pmc.ncbi.nlm.nih.gov/articles/PMC2014395/) matter. Even across the whole lab range, the five selectable well pairs missed. |
| Brinzolamide | Alzheimer’s | [Plasma samples below 10 ng/mL](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=0afb6589-51ba-432c-aed1-20a12d5d3455) imply less than 0.027 µM at those visits. A red blood cell concentration or analytical limit cannot stand in for a plasma peak. Only a 10 µM gene test was available. |
| Procarbazine | Alzheimer’s | [Mean parent peak](https://doi.org/10.1097/01.cad.0000181591.85476.aa) of 692 ng/mL gives 3.13 µM total, below the sole 10 µM level. Keep metabolites separate. |
| Tripelennamine | Alzheimer’s | The [abstract](https://pubmed.ncbi.nlm.nih.gov/3709032/) gives 105 and 194 ng/mL at 30 minutes after intramuscular use. These differ from the catalogue, and the product here is topical. Keep those results separate. Only one lab level. |
| Pyrilamine | Alzheimer’s | We did not verify a usable human peak for the listed parent and route. Only one lab level. |

## What else did we check?

Among 152 open exposure questions, 31 had a usable alternative binding result, covering **20 different medicines**. This targeted review retained the following evidence and exclusions. A search without a usable measurement is inconclusive. [Earlier study leads](../parent_levels/leads.csv), [binding checks](../exposure_gaps/REPLAY.md) and [human data searches](../human_observations/SOURCES.md) document prior checks. A local table can lack a drug enrolled only in another disease.

* **Brexpiprazole** is covered above. For **montelukast** and **paricalcitol**, alternate fractions applied to earlier totals still leave no pair. For **vismodegib**, 1% free matches an earlier upper endpoint. The [direct observations](../human_observations/README.md) and [reported means, Tables 5 and 6](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2012/203388Orig1s000ClinPharmR.pdf#page=31) already inform the comparison. The same group in two publications counts once.
* **Umeclidinium** has [four means after inhalation](https://pmc.ncbi.nlm.nih.gov/articles/PMC4376748/#pone.0121264.t002), two groups at two visits. Even the largest total of 759 pg/mL is below 2 nM. We kept the single-agent arms. This cannot rule out local lung exposure.
* **Tirofiban.** The [review, section 4.2](https://doi.org/10.1378/chest.08-0672) gives an approximate 40 ng/mL. The [label](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=fe0ced75-ccbf-4d2e-bd0d-b57e60ab913f) reports 35% free. If expressed as parent this gives 31.77 nM. Interpreting the same mass as the hydrochloride monohydrate gives 28.28 nM, below 28.49 nM. At 36% free from the salt match it would again be above. There is no precise, verified group mean here.
* **Dexrazoxane.** [Section 12.3](https://www.accessdata.fda.gov/drugsatfda_docs/label/2025/020212s021lbl.pdf#page=9) describes a 36.5 µg/mL average. The group age and denominator for this peak are unclear. Only one level could be used. **Thioguanine** has a [reported range](https://www.medicines.org.uk/emc/product/4654/smpc), without a comparable adult group mean. Neither endpoint resolves typical exposure. We did not substitute intracellular metabolites.
* **Argatroban** has [pharmacokinetic reports](https://pubmed.ncbi.nlm.nih.gov/10730687/) but an unresolved match to the specific material in the catalogue. **Iloprost** has a mixture issue. For **topotecan** a combined measurement of different forms does not establish the free level of one form.
* We did not replace **fingolimod** plasma with whole blood, **latanoprost** with its acid, **leflunomide** with teriflunomide or **triclosan** with an oral or combined metabolite measurement. **Estrone** needs a comparable parent peak with baseline and route separated.
* For **nabumetone** we could not verify a qualifying numeric peak from the [abstract](https://pubmed.ncbi.nlm.nih.gov/12763542/). For **methyltestosterone** we left a conference lead unverified. We did not verify usable parent peaks for the relevant routes of **eugenol** or **hexylresorcinol**.

**Other context.** The [tioconazole study](https://pubmed.ncbi.nlm.nih.gov/4026270/) provides a mean at eight hours, without a verified free peak. For [armodafinil](https://dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=cbe7c0d9-dfd2-4000-bd76-7fe3454ce64f&type=display) we did not transfer the racemate’s binding fraction to one enantiomer. For trimethobenzamide we did not substitute a model prediction for binding measurements.

**Lidocaine.** The [patch study, Table 1](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=4611f0da-a41d-4861-9dd6-f16f1b007d33) gives a total mean of 0.13 µg/mL in 15 volunteers. The [alternative fraction](https://doi.org/10.1124/dmd.117.077040) is 0.29. The resulting change concerns the supporting growth level for one proposed Alzheimer’s test. It establishes no benefit in people.
