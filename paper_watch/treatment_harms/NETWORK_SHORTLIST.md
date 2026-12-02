# What the 50 network picks tell us about treatment

**Efavirenz has a human target-engagement signal. No additional pick qualified here for advancement as a treatment for preserving memory or independence.** Two picks with randomized trials in diagnosed Alzheimer’s disease are particularly informative. Rofecoxib failed to slow decline, and quetiapine worsened cognition in one agitation trial despite promoting neurite growth in a separate cell screen. Opipramol merits a smaller, preclinical question about growth at attainable exposure.

## Decisions that changed

- **Quetiapine.** In a 93-person randomized study of people with Alzheimer’s and agitation living in institutional care, quetiapine showed no advantage for agitation. In the subgroup assessable for cognition, the estimated Severe Impairment Battery difference at six weeks was −14.6 points versus placebo (95% CI −25.3 to −4.0). The independent growth screen used developing human neurons. Longer neurites in that setting cannot establish preserved cognition or even protection from injury. A separate mixed-dementia study reported improvement on some agitation measures. Symptom relief, cognition and independence are distinct outcomes. [Alzheimer’s trial](https://pubmed.ncbi.nlm.nih.gov/15722369/) · [Mixed-dementia trial](https://pubmed.ncbi.nlm.nih.gov/17316169/) · [Human-neuron screen](https://pubmed.ncbi.nlm.nih.gov/29361516/)
- **Rofecoxib.** In a three-arm, 351-person randomized Alzheimer’s trial, mean worsening on ADAS-Cog at one year was 7.6 points with rofecoxib and 5.7 with placebo. The difference was nonsignificant, and daily function and other secondary measures showed no consistent advantage. A separate prevention trial in mild cognitive impairment found annual Alzheimer’s diagnosis rates of 6.4% versus 4.5% (hazard ratio 1.46, 95% CI 1.09–1.94). Both populations weigh against advancing this pick. [Treatment trial](https://pubmed.ncbi.nlm.nih.gov/12783912/) · [Prevention trial](https://pubmed.ncbi.nlm.nih.gov/15742005/)
- **Opipramol and sertindole.** Opipramol promoted neurite growth at both tested concentrations. Its prescribing information reports sedation, about 91% plasma protein binding, and parent concentrations of 14–64 ng/mL measured 12 hours after repeated administration. Human free-brain exposure and protection of electrically active, injured neurons remain open. A blinded injury experiment with measured free exposure could decide whether to pursue it. Sertindole’s growth signal appeared at 5 µM, and one original tau-screen ATP measurement fell below the viability cutoff. In a randomized schizophrenia safety study of 9,858 patients, independent adjudicators counted 31 cardiac deaths on sertindole versus 12 on risperidone (HR 2.84, 95% CI 1.45–5.55). All-cause mortality was similar and the cardiac estimate depends on how deaths were adjudicated. Keep this as a safety comparison. [Matched cell results](../drug_screen/results/neurite_overlap.csv) · [Opipramol product information](https://www.fachinfo.de/fi/pdf/021390) · [Sertindole safety trial](https://pubmed.ncbi.nlm.nih.gov/20384598/)
- **Other clinical contexts.** A randomized pravastatin biomarker study carries an Alzheimer’s condition label but enrolled cognitively normal adults. PROSPER found no cognitive advantage in 5,804 older adults at vascular risk. Paroxetine was studied against imipramine for depression in people with dementia. The indexed pimozide dementia-psychosis report was a case report. These records do not demonstrate protection of cognition or daily function in diagnosed Alzheimer’s. [Pravastatin registry record](https://clinicaltrials.gov/study/NCT00303277) · [PROSPER cognition](https://pubmed.ncbi.nlm.nih.gov/19653027/) · [Paroxetine study](https://pubmed.ncbi.nlm.nih.gov/9526179/) · [Pimozide report](https://pubmed.ncbi.nlm.nih.gov/3571792/)
- **Efavirenz.** The five-person pilot supports a change in cholesterol turnover. Preserving synapses at achievable exposures to both the parent and a potentially harmful breakdown product remains the treatment decision. [Pilot](https://pubmed.ncbi.nlm.nih.gov/36581878/) · [Lead assessment and frozen independent prediction](../functional_rescue/EFAVIRENZ.md)

## Coverage and limits

The table includes every row marked `network_selected=True` in the frozen output, ten per chemical-family fold. Ranks are within folds. CAS numbers identify the screened catalog form. Two opaque source names were resolved as cyproheptadine hydrochloride sesquihydrate and sanguinarine chloride through the frozen PubChem mapping. GBR 12909 is vanoxerine dihydrochloride, and homidium bromide is ethidium bromide. [Frozen scores](../drug_screen/results/held_out_predictions.csv) · [Chemical identities](../drug_screen/pubchem.csv)

On 2 December 2026 we retrieved all 3,431 interventional records returned by the ClinicalTrials.gov API for the condition query `Alzheimer Disease`. We matched canonical ingredient names, CAS numbers and PubChem synonyms against the reported intervention names and aliases, then checked the population and purpose of the matches. Four ingredients matched. Three of them had randomized trials in diagnosed Alzheimer’s confirmed by primary papers. Targeted literature checks also identified trials in other populations. Older trials, unregistered studies, unlisted aliases, combination products and records in other registries can be missed. This bounded review cannot establish the absence of other evidence. [Matched study identifiers](registry_matches.json) · [Registry query](https://clinicaltrials.gov/api/v2/studies?query.cond=Alzheimer%20Disease&filter.advanced=AREA%5BStudyType%5DINTERVENTIONAL&countTotal=true&pageSize=1) · [Quetiapine CATIE-AD registry](https://clinicaltrials.gov/study/NCT00015548)

Nine of the 50 compounds also had published, selected outcomes in the independently mapped human-neuron growth and toxicity tables. Four were cytotoxic, two inhibited growth and three promoted growth. None of those results measures functional recovery after Alzheimer’s injury. **Unadjudicated** means the available screen and this search did not establish whether the compound protects people. It is neither evidence of safety nor evidence of failure. [Independent assay and limits](../drug_screen/FUNCTIONAL_CHECK.md)

| Screened compound | Screen CAS | Fold / rank | Evidence affecting the decision |
| --- | --- | --- | --- |
| Abacavir sulfate | 188062-50-2 | 3 / 7 | Unadjudicated. |
| Amprolium | 121-25-5 | 3 / 6 | Unadjudicated. |
| Avobenzone | 70356-09-1 | 4 / 2 | Unadjudicated. |
| Azacyclonol | 115-46-8 | 1 / 3 | Unadjudicated. |
| Bacitracin | 1405-87-4 | 2 / 3 | Unadjudicated. |
| Bithionol | 97-18-7 | 3 / 9 | Unadjudicated. |
| Cetylpyridinium chloride | 6004-24-6 | 1 / 4 | Repeat tau and ATP hit. Human treatment benefit unadjudicated. |
| Chloroxine | 773-76-2 | 3 / 2 | Unadjudicated. |
| Chlorquinaldol | 72-80-0 | 3 / 3 | Unadjudicated. |
| Clofazimine | 2030-63-9 | 0 / 4 | Cytotoxic at 5 µM in human induced neurons. |
| Cloperastine hydrochloride | 14984-68-0 | 1 / 2 | Unadjudicated. |
| Cyproheptadine hydrochloride sesquihydrate | 41354-29-4 | 4 / 3 | Unadjudicated. |
| Digitoxigenin | 143-62-4 | 2 / 5 | Unadjudicated. |
| Digoxigenin | 1672-46-4 | 2 / 2 | Unadjudicated. |
| Docosanol | 661-19-8 | 0 / 7 | Unadjudicated. |
| Efavirenz | 154598-52-4 | 2 / 6 | Brain cholesterol biomarker in a randomized AD pilot. Experimental lead. |
| Enilconazole | 35554-44-0 | 3 / 1 | Unadjudicated. |
| Erythrosine sodium | 16423-68-0 | 0 / 1 | Unadjudicated. |
| Ethidium bromide | 1239-45-8 | 2 / 10 | Unadjudicated. |
| Fenbendazole | 43210-67-9 | 2 / 4 | Unadjudicated. |
| Fenipentol | 583-03-9 | 0 / 6 | Unadjudicated. |
| Fluticasone propionate | 80474-14-2 | 1 / 1 | Unadjudicated. |
| Hexylresorcinol | 136-77-6 | 0 / 5 | Unadjudicated. |
| Ibutilide fumarate | 122647-32-9 | 0 / 2 | Unadjudicated. |
| Lidoflazine | 3416-26-0 | 4 / 9 | Unadjudicated. |
| Methiazole | 108579-67-5 | 2 / 1 | Unadjudicated. |
| Methiothepin maleate | 19728-88-2 | 3 / 8 | Unadjudicated. |
| Mupirocin | 12650-69-0 | 2 / 9 | Unadjudicated. |
| Nalidixic acid | 389-08-2 | 4 / 10 | Unadjudicated. |
| Nitrofurazone | 59-87-0 | 1 / 9 | Unadjudicated. |
| Opipramol dihydrochloride | 909-39-7 | 1 / 8 | Growth at 0.5 and 5 µM. Secondary cell-model question. |
| Orlistat | 96829-58-2 | 4 / 1 | Unadjudicated. |
| Ouabain | 11018-89-6 | 0 / 3 | Neurite growth inhibited at 0.5 and 5 µM. |
| Paroxetine hydrochloride | 64006-44-6 | 1 / 10 | Mixed-dementia depression trial, active comparator. Memory preservation unassessed. |
| Periciazine | 2622-26-6 | 1 / 5 | Unadjudicated. |
| Phenelzine sulfate | 156-51-4 | 0 / 8 | Unadjudicated. |
| Pimozide | 2062-78-4 | 4 / 8 | Indexed dementia psychosis case report. AD treatment benefit unadjudicated. |
| Pravastatin sodium | 81093-37-0 | 4 / 4 | Cognitively normal biomarker trial. Vascular-risk cognition trial neutral. |
| Propidium iodide | 25535-16-4 | 2 / 7 | Cytotoxic at 5 µM in human induced neurons. |
| Propoxycaine hydrochloride | 550-83-4 | 0 / 9 | Unadjudicated. |
| Proscillaridin A | 466-06-8 | 4 / 6 | Neurite growth inhibited at 0.5 and 5 µM. |
| Quetiapine hemifumarate | 111974-69-7 | 3 / 4 | AD behavioral RCTs, unfavorable cognition. Growth at 5 µM. |
| Rofecoxib | 162011-90-7 | 1 / 6 | AD progression RCT with no benefit. MCI prevention trial favored placebo. |
| Roxarsone | 121-19-7 | 0 / 10 | Unadjudicated. |
| Sanguinarine chloride | 5578-73-4 | 3 / 5 | Cytotoxic at 0.5 and 5 µM in human induced neurons. |
| Sertindole | 106516-24-9 | 1 / 7 | Growth at 5 µM. Competing cardiac risk and low ATP in a tau-screen replicate. |
| Tribenoside | 10310-32-4 | 2 / 8 | Unadjudicated. |
| Vanoxerine dihydrochloride | 67469-78-7 | 4 / 5 | Cytotoxic at 0.5 and 5 µM in human induced neurons. |
| Vatalanib | 212141-51-0 | 3 / 10 | Unadjudicated. |
| Zaprinast | 37762-06-4 | 4 / 7 | Unadjudicated. |
