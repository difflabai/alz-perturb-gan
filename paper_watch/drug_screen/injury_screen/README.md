# Five marketed ingredients moved three measures of neuronal injury toward healthy cultures

We reanalyzed all 63 interventions in Greenberg and colleagues’ screen of human cortical cultures from people with Sanfilippo syndrome type A, a genetic childhood dementia. **Five oral-market ingredients passed our three-measure screening rule.** Allopurinol produced the most consistent shift at 2,200 µM. Theophylline produced a smaller shift at 3 µM, and its later synaptic measurements gave limited support. The experiment identifies signals worth comparing in another model. People in this study did not receive these treatments. [Study and public data](https://doi.org/10.1038/s41467-026-76837-1) · [Frozen selection rule](PROTOCOL.md) · [Every condition and outcome](phenotypes.csv)

## What moved toward healthy cultures?

The study counted MAP2-positive neurons and GFAP-positive astrocytes with stained nuclei and measured the impedance of the cultures, an electrical property affected by coverage, adhesion and morphology. This impedance readout does not measure neuronal firing. On a scale where healthy cultures averaged approximately 1, untreated disease cultures averaged 0.875 for neuronal count, 9.42 for astrocyte count and 1.96 for impedance. The direction of each difference repeated across all seven control plates. A reduction in the excessive astrocyte count can reflect a change in cell state, marker expression or loss of astrocytes. Cell counts and impedance do not establish preservation of individual axons or synapses. [Source Figures 2–3 and S7–S8](https://doi.org/10.1038/s41467-026-76837-1) · [Control counts and plate means](checks.json)

Each score is the proportion by which a treatment reduced the distance between the untreated disease and healthy means. A score of 1 reaches the healthy mean. Overshooting it reduces the score. We required at least 25% distance reduction on each measure and a move toward healthy in both interleaved halves of the wells on every measure. Ranking uses the smallest of the three full-sample scores. All five also moved closer on every measure using medians. The last column is an exploratory sensitivity check. We compared drug means against each of the seven possible plate control pairs and report the least favorable score across plates and measures. A negative value means a choice of reference plate could reverse the apparent improvement on at least one measure. [Scoring code](analyze.py) · [Shortlist with sensitivity checks](shortlist.csv)

| Drug | Nominal µM | Neuronal count | Astrocyte count | Impedance | Least favorable plate score |
| --- | ---: | ---: | ---: | ---: | ---: |
| Allopurinol | 2,200 | 71% | 91% | 85% | 41% |
| Probenecid | 500 | 96% | 95% | 51% | 7% |
| Theophylline | 3 | 88% | 39% | 90% | 18% |
| Hydroxychloroquine | 5 | 38% | 57% | 95% | −28% |
| Telmisartan | 5 | 41% | 30% | 51% | −22% |

The 63 interventions produced 64 dose labels because carbamazepine had an additional explicit 5 µM neuron-count column. There were 57 conditions with three usable endpoints and ten passed before market matching. The oral-market snapshot matched 33 conditions representing 32 distinct drug molecules. Of the 33 conditions, 29 had all three usable endpoints. Five of those 29 passed. Exact identity matters here. The acetyl-D-leucine assay reagent differs from marketed levacetylleucine in stereochemistry. Missing labels and frozen registry exclusions stay in the audit. [Chemical identities, concentrations and exclusions](identity.csv) · [Market definition](../market/PROTOCOL.md)

## Which leads deserve a functional test?

**Allopurinol and probenecid.** In a later experiment from the same lab, the two drugs combined at 367 and 88 µM moved the mean excitatory-to-inhibitory synapse ratio from 1.485 in disease to 1.076, against a healthy reference of 1.000. Total synapse density reached 0.999, compared with 0.888 in disease. The authors reported a significant treated-versus-disease comparison for the ratio. Both measurements were obtained at day 55, following treatment at a later stage and at lower concentrations than the day-30 single-drug screen. The study did not include matched monotherapy arms for these two drugs at the combination concentrations. The individual contribution of each drug and any interaction on synapses remain open. [Published synaptic measurements and treatments, Figure 8 and Table S13](https://doi.org/10.1038/s41467-026-76837-1) · [Recomputed group means](synaptic_followup.csv)

**Theophylline.** Its 3 µM screen result survived both well-half and reference-plate checks. At 10 µM in the later single-drug imaging experiment, its synapse ratio reached 1.367 and its density 0.921. These closed approximately 24% and 30% of their respective gaps. The paper did not report significant single-drug benefit on either comparison. Later electrical work included theophylline in a multi-drug arm, so it cannot establish an individual electrical benefit. [Later synaptic measurements](synaptic_followup.csv)

**Hydroxychloroquine and telmisartan.** Their weakest pooled scores were 38% and 30%, respectively. At least one endpoint moved farther from healthy under the least favorable choice of reference plate for each drug. As a post-ranking clinical check, an 18-month randomized trial in 168 people found no hydroxychloroquine benefit on the course of early Alzheimer’s disease. [Reference-plate sensitivity](shortlist.csv) · [Hydroxychloroquine trial](https://pubmed.ncbi.nlm.nih.gov/11513909/)

## Exposure and downstream harms

Exposure and prescribing information did not enter the ranking. The allopurinol prescribing information reports a total parent plasma peak of roughly 3 µg/mL, or 22 µM, following one studied 300 mg dose. The 2,200 µM screening and 367 µM imaging conditions therefore exceed that example by roughly 100-fold and 17-fold. Neither total plasma nor nominal culture medium gives the free human brain concentration. The human body also produces oxypurinol. In a human interaction study, probenecid reduced circulating oxypurinol even as the combination increased its urate-lowering effect. Compare each parent and the active metabolite at supported free exposures before interpreting the combination's neuronal effects. [Allopurinol pharmacokinetics](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=8f50e91e-66a7-4fd4-888a-9f1986aa661c) · [Human combination study](https://pubmed.ncbi.nlm.nih.gov/18193917/)

Human measurements support entry of theophylline into cerebrospinal fluid. Its prescribing information describes concentration-dependent risks including arrhythmias and seizures. A test in adult Alzheimer’s cultures would need to measure whether it preserves connections while maintaining normal network activity in healthy cultures at supported exposures. [Human CSF measurements](https://pubmed.ncbi.nlm.nih.gov/4008802/) · [Prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=aa80b9f4-8a5d-3e14-e053-2a95a90a8aab)

## What the screen can establish

The researchers pooled ten neural lines from five children with Sanfilippo syndrome and, separately, nine lines from five age-matched healthy children. Each screening graph represents one independent differentiation. Drug-treated wells are technical observations. Their published values have no plate or well identifiers for matching across assays. The odd/even well and possible-plate checks probe dependence on the available measurements. They do not test replication across donors. The released data contain no comprehensive healthy-plus-drug counterpart. The day-30 screen began treatment during maturation. It cannot distinguish prevention from recovery of a previously documented deficit. The same paper's later microelectrode and patch-clamp experiments examined only selected regimens. [Methods, supplement and limitations](https://doi.org/10.1038/s41467-026-76837-1)

The source released 63 named impedance columns (755 drug wells), 64 neuron-count columns (768 drug wells), and astrocyte measurements for 58 named interventions. Five astrocyte labels were missing. Two different astrocyte columns were both labeled SGSH; their 12 observations differ by a constant scale factor, so we marked that endpoint ambiguous. Together with the extra carbamazepine dose, these exclusions leave 57 complete conditions. The apoptosis panel reports well measurements for only seven selected treatments. The publication also summarizes image-based toxicity and loss of cells. Our score does not treat absence from a selected toxicity table as evidence of safety. [Source data 1](https://pmc-oa-opendata.s3.amazonaws.com/PMC13590601.1/41467_2026_76837_MOESM4_ESM.xlsx) · [Source data 2](https://pmc-oa-opendata.s3.amazonaws.com/PMC13590601.1/41467_2026_76837_MOESM5_ESM.xlsx)

## Reproduce

Save the two linked workbooks in one directory using their published names. From the repository root, run the analysis with Python, NumPy, pandas and openpyxl. It verifies both SHA-256 digests and reads the committed, independently resolved molecular identities. Use the second command with the drug-screen RDKit environment to verify those identities against the two frozen market registry tables. [Identity replay](identity.py)

```sh
python -m paper_watch.drug_screen.injury_screen.analyze /path/to/source-workbooks --output /tmp/injury-replay
python -m paper_watch.drug_screen.injury_screen.identity
```
