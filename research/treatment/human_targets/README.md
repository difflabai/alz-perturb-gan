# A genetic risk score and a fluid marker changed the Alzheimer’s interpretation

**Two drug links survived the [two-release check](VINTAGES.md).** A human MME variant points away from the available inhibitors. The [538 matched donors](cells/README.md) showed higher astrocyte EGFR RNA in cases, with little neuronal change. Neither observation warrants advancing a drug.

**Keep [the EC5026 learning study](../ephx2/share.md) at replication priority.** The strongest apparent EPHX2 match came from a comparison of genetic risk scores. It supplies no independent evidence of improved memory or everyday function.

## What changes for Alzheimer’s research?

- **EPHX2.** Google CellGemma ranked the gene fourth of 805 by the size of the predicted RNA response across the original panel. Its 0.777 genetic score came from [extremes of a polygenic risk score](https://pubmed.ncbi.nlm.nih.gov/35589863/). The other record, from an [Alzheimer’s association study](https://pubmed.ncbi.nlm.nih.gov/40676597/), scored 0.093. Both are locus-to-gene scores. Neither tests a drug, establishes inhibition as the helpful direction or demonstrates brain exposure.
- **PTK2B and MAPK10** were the two genetic hits on the primary ParticleGAN list. MAPK10 came from the same risk-score comparison. PTK2B passed the narrower text check too. Some cohorts may include proxy cases even under the plain disease name.
- **MAPK14, FYN and PTGDR2** had no direct qualifying genetic record. MAPK14 has a phase 2 record for neflamapimod, a different compound from losmapimod. The [24-week trial](https://pubmed.ncbi.nlm.nih.gov/34044875/) did not improve episodic memory despite changes in fluid markers. FYN maps here to phase 1/2 dasatinib records. That is below the frozen clinical threshold and does not settle the saracatinib question. PTGDR2 had no matching clinical record. The [AZD1981 cell findings](../glia/azd1981/share.md) remain preclinical.
- **IL6R.** The shortlist surfaced tocilizumab, sarilumab and levilimab. The 0.987 mapping came from a [574-person study of CSF protein levels](https://pubmed.ncbi.nlm.nih.gov/25340798/). The mapping cannot establish that blocking this receptor prevents dementia. A [Medicare comparison](https://jamanetwork.com/journals/jamanetworkopen/fullarticle/2790901) in rheumatoid arthritis detected no clear dementia risk difference for tocilizumab versus abatacept. [Tocilizumab](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=2e5365ff-cb2a-4b16-b2c7-e35c6bf2de13) and [sarilumab](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=827bc01c-d379-4266-a18c-c7f904b76af3) carry serious infection warnings. The [levilimab trial](https://pubmed.ncbi.nlm.nih.gov/34586459/) concerns severe COVID-19. We have no demonstrated tolerable central exposure with cognitive benefit here. Drop this repurposing lead.
- **KCND3.** The signal came from a [multitrait analysis of Alzheimer’s and cardiovascular traits](https://pubmed.ncbi.nlm.nih.gov/39537608/). It does not establish a helpful direction for a blocker. [Vernakalant](https://www.ema.europa.eu/en/medicines/human/EPAR/brinavess) is an acute intravenous antiarrhythmic with blood pressure and heart rate risks. We found no reason here to test it as a chronic cognitive therapy.

The two clinical hits from the combined ranking were APP and GRIA1. Genetic support for GRIA1 at our threshold depended on the same risk-score study. Keep the public database result separate from an independent clinical observation.

## Did the models choose better targets?

**Neither primary test passed the [decision rule](PROTOCOL.md).** Each list had 20 distinct genes among 805 eligible targets. We replayed the [full RNA contrasts](../current_v17/FULL_RNA.md) from ParticleGAN 0.18.0, using the same ALZ Unified v17 settings. The Google comparator used the magnitude of each gene’s predicted response in the original CellGemma panel after blank correction. The ranking cannot establish that a drug binds a particular protein.

| [Genetic evidence](risk_scores.csv) | Hits with score ≥ 0.5 | Hits at ≥ 0.8 | Average precision at 0.5 |
| --- | ---: | ---: | ---: |
| Separate ParticleGAN | 2 | 1 | 0.054 |
| Measured expression change | 2 | [1](risk_strict_scores.csv) | 0.053 |

The joint model retrieved 2 and Google retrieved 2 at 0.5. A uniform draw would average 0.87 given 35 qualifying targets. We [froze these lists](https://github.com/difflabai/alz-perturb-gan/commit/a2ec060) before opening the disease genetics rows. The [source audit](source_traits.csv.gz) traces every match to a study, variant and phenotype. No qualifying burden test surfaced among these eligible genes. The evidence table and source studies can have different quality flags. We retain the source flags.

**After seeing the results**, we also [kept the lists fixed](narrow_scores.csv) and required a plain disease name, a single disease mapping and positive case and control counts. This retained 9 qualifying targets overall and 1 on the primary list. This sensitivity analysis excludes useful subtypes and coded diagnoses too. Even a plain name can include indirect phenotypes.

| [Clinical development](clinical_scores.csv) | Phase 2 or later | Approvals alone |
| --- | ---: | ---: |
| Separate ParticleGAN plus genetics | 2 | 1 |
| Genetics alone | 2 | 1 |

A uniform draw would average 3.01 given 121 qualifying targets. Measured change plus genetics retrieved 1. Drug count alone retrieved 13. Average precision was 0.163 for the primary and 0.401 for drug count. Only 8 eligible targets had [approval records](clinical_strict_scores.csv). We [froze these lists](https://github.com/difflabai/alz-perturb-gan/commit/649774e) before opening the [clinical rows](clinical_evidence.csv.gz). Mechanism and clinical data can overlap. A stopped, negative or comparator program can still count. The [follow-up filter](investigate.csv) excluded targets with any matching clinical record, even phase 1 or unknown. It required a named drug ID with an approval flag somewhere.

[All primary and comparator predictions](combined.csv.gz) · [Genetic selections](risk_selected.csv) · [Clinical selections](clinical_selected.csv) · [Lead coverage](genetic_coverage.csv) · [Narrow check](narrow_coverage.csv) · [Shared code and reproduction instructions in COPD PR 120](https://github.com/difflabai/copd-perturb-gan/pull/120)
