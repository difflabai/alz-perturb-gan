# Which drug leads survive a check of the disease label?

12 December 2026. Apply the [same two-release check](https://github.com/difflabai/copd-perturb-gan/blob/db510b8/research/treatment/human_targets/VINTAGES.md) to [this target universe](PROTOCOL.md), with fixed selections and the same 0.5 and 0.8 thresholds. September outcomes are known. The two releases reuse evidence. No new ranking or efficacy claim.

## What survived in both releases?

We fixed the rules in commit `1d6f46c`. All 805 names in the [original model universe](two_releases.csv.gz) still match. Under the [narrow definition](scope.csv), 9 genes qualified in September, 8 in December and 8 in both at 0.5. At 0.8, 5 survived in both. **Every shared 0.5 hit reused at least one study.** The [December sources](december_sources.csv.gz) provide a check on the database join. They do not supply independent replication.

Among the [original 20 selections per rule](fixed_lists.csv), 1 of the first ParticleGAN selections passed the narrow 0.5 threshold twice. In the second round, ParticleGAN plus genetics retained 5, measured RNA plus genetics 6 and genetics alone 8. The second round used September scores in selection. These are descriptive counts. The [drug trace](trace.csv) checks the full eligible universe without requiring a top-20 slot. Drugs, indications and approval flags refer to September throughout.

### MME and the direction of an intervention

PTK2B, APP, EGFR, ACE, ABCA1, INPP5D, MME and CR1 qualified both times. PTK2B, EGFR, ABCA1, MME and CR1 also met 0.8 in both. Only EGFR and MME met the additional drug filter. IL6R and KCND3 from the original pool did not qualify.

The strongest narrow MME match in each release uses the [same study](https://www.ebi.ac.uk/gwas/studies/GCST90704648). Its variant at 3:155084189 is rs61762319. The G allele is associated with **higher** risk ([consensus study](https://pmc.ncbi.nlm.nih.gov/articles/PMC13263136/), [supplement, table 14](https://pmc-oa-opendata.s3.amazonaws.com/PMC13263136.1/41588_2026_2583_MOESM4_ESM.xlsx), odds ratio about 1.15). The second lead variant in this study has a different direction. Genes do not have a single genetic effect. A [functional study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12139590/) linked the M8V change to **less** extracellular amyloid degradation in neuroblastoma cells. It affected where neprilysin was located without directly impairing its catalytic activity. The [neuron comparison](../current_v17/FULL_RNA.md) gives very small and discordant MME changes (measured +0.00121, separate model −0.00039).

Both available mechanisms in [the table](trace.csv) inhibit neprilysin. [Racecadotril’s metabolite](https://pubmed.ncbi.nlm.nih.gov/22661949/) has poor brain access. [Sacubitril plus valsartan](https://pubmed.ncbi.nlm.nih.gov/26663387/) had no significant effect on cerebrospinal Aβ40 or Aβ42 in a 14-day study of healthy people. The [label](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=14bfc60a-9ddf-cac7-e063-6294a90a597b) includes hypotension and angioedema risks. **Do not select either inhibitor for an Alzheimer’s efficacy study on this evidence.** This interpretation makes no claim about changing prescribed heart failure care. Whether increased clearance preserves cognition remains open.

### EGFR and the tissue in which to test it

[GCST90558104](https://www.ebi.ac.uk/gwas/studies/GCST90558104) is the single qualifying study at EGFR, with 1,286 cases and 1,523 controls as recorded here. The [Chinese meta-analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC11497642/) reports rs1815157, geographic differences in evidence and high astrocyte expression. The catalog includes a harmonization flag. The association does not map the allele to the direction or intensity of kinase inhibition. Measured and separate model neuronal RNA changes are −0.00649 and −0.00021, respectively. [A subsequent comparison of 538 paired donors](cells/README.md) found a positive difference in astrocytes. The measured training mean beat both ParticleGAN variants there.

The 22 parent IDs flagged at EGFR include multiple mechanisms and formulations. Their flags cannot verify current approvals. [Radiolabeled osimertinib](https://pubmed.ncbi.nlm.nih.gov/31006308/) enters the brain. That observation cannot establish tolerable engagement of normal EGFR in astrocytes. [Oncology prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=5e81b4a7-b971-45e1-9c31-29cea8c87ce7) warns of potentially fatal lung toxicity and QT prolongation. **Do not advance an oncology inhibitor from this screen.**

[Shared replay in COPD PR 120](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/human_targets/REPLAY.md) · [Study records, flags and effects in September](source_traits.csv.gz) · [All model predictions](combined.csv.gz)
