# Which Alzheimer’s lab tests look realistic?

**Nilotinib is the clearest case for checking the levels in our plan.** A study in people with Alzheimer’s reported both proposed amounts within reach in spinal fluid. We still have no gene results at those levels. The researchers did not find an overall benefit for memory or daily function. The finding helps choose what to measure. It does not justify taking the drug.

![Both reported group peaks exceed our higher proposed lab level of 2.44 nM. The two gene readings are missing.](../../../docs/exposure.svg)

## The eight most informative records

We examined all [16 plans](brain_plans.csv). The table uses nanomoles per liter (nM). Spinal fluid is a different compartment from brain cells. A total concentration includes drug attached to proteins. Neither a high result nor an undetected result proves what reaches a particular cell.

| Medicine | Higher test level | What we found |
| --- | ---: | --- |
| [Nilotinib](https://pmc.ncbi.nlm.nih.gov/articles/PMC7383852/#ana25775-tbl-0003) | 2.44 | Two estimated group peaks of 3.46 and 4.70 in Alzheimer’s. Both cover the higher lab level. Neither covers twice that level. |
| [Bosutinib](https://pmc.ncbi.nlm.nih.gov/articles/PMC9157583/#trc212296-tbl-0002) | 2.44 | The repeat-use result of 0.94 covers only the lower level of 0.61 in dementia with Lewy bodies. Single-use results were lower. The four-hour observation window may have missed later peaks. |
| [Imatinib](../target_check/IMATINIB.md) | 156.25 | The highest result was 128.44 across 32 paired samples from ten people with leukemia. |
| [Pindolol](https://pmc.ncbi.nlm.nih.gov/articles/PMC1401910/?page=7) | 2.44 | Eight of twelve samples in a neurology study exceeded both levels. Four after single use were undetected. We left their numerical values blank. |
| [Metoprolol](https://pmc.ncbi.nlm.nih.gov/articles/PMC1402194/?page=3) | 156.25 | All six in two small groups exceeded both. In [another paper](https://doi.org/10.1159/000480091) the highest of ten samples exceeded both. The median of about 35 was below the lower level of 39.06. |
| [Riluzole](https://pubmed.ncbi.nlm.nih.gov/28917164/) | 2.44 | One spinal cord injury sample, about 16.65. We have no group estimate and did not verify the route for that individual. |
| [Cimetidine](https://pubmed.ncbi.nlm.nih.gov/7150460/) | 130 | About 476 from an average in eight of eleven people after intravenous administration. This does not verify the oral plan. |
| [Dabrafenib](https://clinicaltrials.gov/study/NCT01978236?tab=results) | 2.44 | The parent value in one person was posted as 0.00. We could not tell what limit applied. We did not use the metabolites. |

**Three medicines** had an oral result above both levels in at least one sample or group. Only nilotinib did so in an Alzheimer’s study in these records. That stronger relevance still leaves serious limits. We found no matching gene pair for these plans and did not change a lab decision.

## A registry label changes the story

[The trial record](https://clinicaltrials.gov/study/NCT02947893?tab=results) names nilotinib but says bosutinib in the description. Its mean of 1.2 ng/mL differs from a peak. The [paper’s Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7383852/#ana25775-tbl-0003) has inconsistent units for the mean. We used only the peaks stated in nM in both the table and text. The study enrolled 37 people and assigned 17 to nilotinib. Fourteen of those 17 finished treatment. Researchers sampled people at different times one to four hours after use. The two estimates come from the same trial. We don’t know how many individuals reached the proposed levels. A single exploratory maze test at six months favored the drug. The trial focused on safety and did not establish slower loss of everyday function.

For bosutinib the registry [reports two units](https://clinicaltrials.gov/study/NCT03888222?tab=results) for the same repeat-use result. We checked the conversion and counted it once. The smaller study reported an exploratory daily activity signal in Lewy body dementia. The population, duration, multiplicity and statistical power limit what we can conclude. We did not use the predicted higher exposures in the paper.

## Can this distinguish the models?

Nilotinib appears in six of 33 top tens. Six lists disagree with 27 others about that choice, giving **162 pairs of lists**. Pindolol appears in just one, giving 32 pairs. Twenty-seven pairs overlap. Metoprolol was in no top ten. Together they concern **167 of 528** list comparisons. They resolve **zero** because we still need the lab outcomes. ParticleGAN’s repeat and its measured substitute both picked nilotinib. The first runs both omitted it. Even a future positive result for this drug would not separate those two methods.

Nilutamide would concern 230 pairs, but we found no verified human spinal-fluid concentration for it. The [zolmitriptan study](https://pubmed.ncbi.nlm.nih.gov/15869317/) used imaging. [Quinidine](https://pubmed.ncbi.nlm.nih.gov/7405805/) and [lidocaine](https://pubmed.ncbi.nlm.nih.gov/9728837/) have human ratios we did not multiply by peaks from another time or study. [Albendazole metabolites](https://pmc.ncbi.nlm.nih.gov/articles/PMC1874411/) and [nonhuman thalidomide results](https://pubmed.ncbi.nlm.nih.gov/22109830/) cannot substitute for human parent measurements. For lorazepam and midodrine we have no verified matching total from this review. These are search limits.

The metoprolol and pindolol values come from [Table 2 on p. 551](https://pmc.ncbi.nlm.nih.gov/articles/PMC1402194/?page=3) and [Table 3 on p. 555](https://pmc.ncbi.nlm.nih.gov/articles/PMC1401910/?page=7). For the additional metoprolol summary see the [full-text table](https://www.academia.edu/99834889/Quantification_of_Bisoprolol_and_Metoprolol_in_Simultaneous_Human_Serum_and_Cerebrospinal_Fluid_Samples). For riluzole see [section 3.7 of the manuscript](https://www.academia.edu/90191161/UPLC_MS_MS_assay_of_riluzole_in_human_plasma_and_cerebrospinal_fluid_CSF_Application_in_samples_from_spinal_cord_injured_patients). We used each article once.

[Both proposed levels](brain_plans.csv) · [Group and individual values](fluid.csv) · [Transcription](fluid_sources.csv) · [Registry units and conflicts](spinal.csv) · [Return to the comparison](README.md)
