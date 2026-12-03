# Do lower amyloid readings travel with healthier neurons?

**The two independent experiments provide no direct confirmation for the Kondo shortlist.** Across 1,168 resolved Kondo parent structures we matched three drugs in a second amyloid screen and six in a structural protection screen. None of those nine passed the original Kondo rule. Neither independent source supplies a usable measurement for primaquine or trifluoperazine, the two primary passers matched under the original oral-market structure rules. Their effects on neuronal structure and function therefore remain open. [Original screen and selection](../amyloid/PROTOCOL.md) · [Matched sources and measurements](matched.csv) · [Counts](summary.json)

## Can fewer cells explain the apparent amyloid effect?

Kondo measured extracellular Aβ by immunoassay. Its supplementary methods describe adjustment for total protein in neurons, and its main methods describe normalization to the vehicle wells on each plate. We retained the separately reported surviving-cell count. Dividing these already adjusted values by the cell count would add a second correction without access to raw protein or peptide quantities. A surviving neuron can also change its activity or secretion without dying. These data alone cannot distinguish changes in APP cleavage, general secretion, peptide clearance or interference with the measurement. [Kondo methods](https://pubmed.ncbi.nlm.nih.gov/29166618/) · [Supplemental experimental procedures](https://ars.els-cdn.com/content/image/1-s2.0-S2211124717315899-mmc1.pdf)

Nishioka and colleagues used human embryonic stem-cell-derived neurons expressing mutant presenilin. After 10 days at 5 µM, they measured Aβ40 and adjusted it for a metabolic viability assay (WST-1). Of 2,408 screened entries, 246 passed the first screen, 127 advanced to the second screen and 95 passed it. Supplementary Table S1 names **12** chemicals and supplies second-stage Aβ40 plus viability for **six**. Four cleared our predetermined independent criteria, including all three exact Kondo overlaps. These are selected measurements. A missing entry cannot stand in for a negative control. [Independent screen](https://pubmed.ncbi.nlm.nih.gov/27641902/) · [Supplementary Table S1](https://pmc-oa-opendata.s3.amazonaws.com/PMC5027582.1/srep33427-s1.pdf)

| Chemical | Nishioka retest Aβ40 / viability, % of vehicle | Kondo primary Aβ42 / survival, % of vehicle |
| --- | ---: | ---: |
| Fluvastatin | 37 / 96 | 88 / 95 |
| Rosuvastatin | 19 / 91 | 92 / 85 |
| Sulconazole | 25 / 104 | 98 / 101 |

The second laboratory could detect large reductions of Aβ40 in metabolically active cultures. In Kondo's 2 µM, 48-hour experiment, none of the same three produced the required 20% reduction in Aβ42. The peptides, concentrations, exposure durations and neuronal models differ. Concurrently measuring both peptide species, cell health and neuronal function at matched exposures would distinguish these explanations better. [All 12 published rows](nishioka_s1.csv) · [Locked rules](PROTOCOL.md)

## Which drugs preserved connections under an amyloid challenge?

Bassil and colleagues screened **70 deliberately chosen compounds** in human cortical neuron/astrocyte cultures and cultures with additional microglia. Drugs were added before an externally applied amyloid challenge. Their tables contain 175 reported drug–dose–culture measurements. For our shared 12.5 µM comparison, 13 compounds had numeric results in the two-cell-type culture and 29 in the three-cell-type culture. The tables gave both results for only **nine** compounds. Three passed our dendrite, synapse and harm criteria in the first configuration and 12 in the second. **Zero of the nine evaluable compounds passed in both.** Missing source rows are unknown. The two culture configurations come from the same laboratory. These were measurements of neuronal structures and cell markers, rather than recordings of electrical function. [Primary study](https://pubmed.ncbi.nlm.nih.gov/34471104/) · [All 175 reported conditions](bassil_readouts.csv) · [Source tables](https://pmc-oa-opendata.s3.amazonaws.com/PMC8410795.1/41467_2021_25344_MOESM1_ESM.pdf)

- **Tacrolimus illustrates a different kind of effect.** In the culture containing microglia, it closed 34% of the dendrite deficit, 34% of the synapse deficit and 52% of the axon-marker deficit at 12.5 µM. The publication supplies no double-culture result at that dose and no neuronal-count result for that triple culture. In Kondo, extracellular Aβ42 remained at 101% of vehicle. The two screens address different treatment hypotheses.
- **Teniposide illustrates a misleading single measurement.** Kondo Aβ42 was 33% of vehicle while the surviving-cell count was 34%. In the triple culture, the axon marker suggested 50% rescue, dendrite rescue was −17% and synapse rescue was 3% at 12.5 µM. The double culture at 50 µM also showed a negative neuronal-count response. Lower amyloid and preservation of one marker would each have been insufficient grounds to advance this compound.
- **Daunorubicin depended strongly on dose and culture context.** Its Kondo surviving-cell count was 33% of vehicle. In the double culture, 25 µM gave −122% dendrite rescue, −23% neuronal-count rescue and −27% synapse rescue despite an axon-marker increase. The triple culture at 0.78 µM gave favorable dendrite, synapse and axon measurements. The studies did not establish a consistently protective exposure.
- The remaining matched parent drugs were demeclocycline, edaravone and zileuton. Demeclocycline had double-culture results at 25 and 50 µM. Edaravone and zileuton appeared in the source library but had no values in the published outcome tables. [Full source library](bassil_library.csv) · [Matched observations](matched.csv)

These results leave a practical decision. The two primary passers matched under the original oral-market structure rules still need direct injury-versus-treatment comparisons at supported exposure, with viable neurons, dendrites, synapses and activity measured together. The historical functional-screen data support retaining both outcomes and the actual injury controls in such a comparison.

## Coverage and reproduction

Brownjohn and colleagues screened trisomy-21 iPSC-derived neurons for changes in APP processing. The public article package contains figure panels and supplemental methods. Neither the publisher package nor the Cambridge repository identifies an all-compound table pairing each primary outcome with cell health. We did not use the investigators' named examples as a new shortlist. [Brownjohn study](https://pubmed.ncbi.nlm.nih.gov/28285880/) · [Cambridge deposit](https://www.repository.cam.ac.uk/handle/1810/263907)

Nishioka Table S1 was transcribed in full from page 6 of its supplement (SHA-256 `24b011392f5b7778cd73d787c93fadea048a7a2f7b21cfe4f0582c65fad64058`). For Bassil, the extractor reads Tables S1–S3 on PDF pages 17–26 and checks each reported row against the 70-member library. Twelve of 12 Nishioka entries and 65 of 70 Bassil entries resolved to one standardized organic parent under the same rules as Kondo. Salts with unresolved organic components and ambiguous registry lookups were retained as unmatched. No absence from a selected outcome table was coded as a failed assay. [PubChem snapshot](pubchem.csv) · [Primary selection and follow-up table](../amyloid/parent_results.csv)

From the repository root, the first command regenerates the cross-check from frozen data. The second is optional and recreates the Bassil source tables from the original supplemental PDF with pdfplumber. The third refreshes the external name lookup and requires access to PubChem.

```sh
python -m paper_watch.drug_screen.amyloid_check.crosscheck
python -m paper_watch.drug_screen.amyloid_check.extract_bassil /path/to/41467_2021_25344_MOESM1_ESM.pdf
python -m paper_watch.drug_screen.amyloid_check.resolve_external /path/to/cache
```

The same source tables also cover a small fraction of the separately trained model's marketed drug ranking. [Post-ranking measurements and their coverage](RANKED_QUEUE.md)
