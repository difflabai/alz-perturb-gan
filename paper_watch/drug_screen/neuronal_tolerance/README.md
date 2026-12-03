# What an independent neuron injury screen adds

**Atorvastatin calcium reduced neurite growth at a much lower concentration than it reduced neuron count.** It had passed the repository’s tau and ATP retest. In a separate EPA experiment, human cortical neurons exposed to atorvastatin calcium at a nominal 0.10 µM for 48 hours grew 69.4% less total neurite length per neuron than controls. The neuron count was 11.6% lower. These are separate medians of three readings at that concentration. An ATP or cell-count check alone can miss a substantial change in the projections through which neurons connect. [Original EPA compound curves](https://comptox.epa.gov/dashboard/chemical/invitrodb/DTXSID6044303) · [Tau and ATP results](../market/measured_hits.csv) · [Dose-level readings summarized](tau_retest_dose_medians.csv)

The fitted concentrations for crossing the assay-specific response thresholds were **0.0202 µM for neurite length and 0.762 µM for neuron count**, a 37.7-fold separation. Both thresholds corresponded to approximately a 30% reduction. Both estimates fell within the measured range of 0.003–100 µM, and EPA attached no curve-quality flag to either fit. At 0.10 µM, the three neurite readings ranged from −81.3% to −65.5%. Neuron-count readings ranged from −36.6% to −11.4%. [Study curves and flags](market_matches.csv) · [EPA neurite-length endpoint](https://comptox.epa.gov/dashboard/assay-endpoints/3069) · [EPA neuron-count endpoint](https://comptox.epa.gov/dashboard/assay-endpoints/3070)

![Median changes in neurite length and neuron count across ten concentrations of atorvastatin calcium](atorvastatin.png)

Each dot is the median of three source observations. Vertical lines span their minimum and maximum. Exposure began two hours after plating human iPSC-derived cortical neurons from one donor. The experiment measured **growth of new projections**. It did not track loss of established adult brain connections or assess memory. Brain exposure, protein binding and duration differ between culture and people. These results cannot determine patient harm or a clinical dose. For the Alzheimer's program, advancing a tau-lowering compound on ATP alone would overlook an observed injury signal. A meaningful next check would measure tau, neurites and neuronal activity together in mature neurons over matched free-drug exposures and require a range in which the intended effect and preserved function coexist. A clinical trial of atorvastatin in mild-to-moderate Alzheimer's disease also found no significant clinical benefit. [EPA assay protocol](https://clowder.edap-cluster.com/files/68a37ceae4b02565fc7b53de) · [LEADe randomized trial](https://pubmed.ncbi.nlm.nih.gov/20200346/)

## What the complete six endpoints showed

The [frozen rules](PROTOCOL.md) specified three human iPSC neuronal systems. The six archived endpoint workbooks provided 706 numeric concentration-response fits across 292 substance identifiers. EPA’s dashboard supplied 25,694 normalized replicate observations for the same 706 fits. Threshold activity required EPA's continuous hit call of at least 0.90. All qualifying fitted effects in these six endpoints had a negative sign, including the peripheral assay that fits both directions. The cortical cell-health endpoint counts neurons. The peripheral assay measures viable cells and neurite area. [EPA release and documentation](https://clowder.edap-cluster.com/spaces/687e388ce4b02565bc3e28e4) · [Source hashes](source_manifest.json)

| Human neuronal system | Paired samples | Neurite loss only | Cell-health loss only | Both | Neither | Both, neurite threshold at ≥3× lower concentration | ≥10× |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cortical glutamatergic | 255 | 28 | 11 | 50 | 166 | 12 | 7 |
| Cortical GABAergic | 27 | 2 | 4 | 9 | 12 | 0 | 0 |
| Peripheral | 71 | 8 | 5 | 21 | 37 | 4 | 0 |

The final columns are subsets of “Both.” For all 16 pairs reaching threefold separation, both fitted concentrations lay inside the profiled range. “Neurite loss only” means that only this endpoint passed the prespecified hit threshold within that assay. It does not establish a quantitative margin or normal cell health by another measure. The 353 sample–system pairs include repeat samples and substances tested in multiple systems. The EPA chemical panel is a selected toxicity-testing collection, so these counts cannot estimate the frequency of injury among marketed drugs. [Counts](summary.json)

## Which Alzheimer’s leads had measurements

| Frozen cohort | Distinct eligible parents | With an exact paired measurement |
|---|---:|---:|
| FDA oral-drug screen | 826 | 26 |
| Additional FDA parents represented only by other routes | 376 | 10 |
| Previously unseen oral drugs ranked by the network | 401 | 4 |
| First five primary network picks | 5 | 0 |
| Oral compounds passing the original tau and ATP tests | 4 | 1 |
| Oral compounds passing the tau and ATP retest | 2 | 1 |
| Oral amyloid primary hits | 2 | 0 |
| Additional-route amyloid primary hit | 1 | 0 |
| Marketed compounds passing the neuron, astrocyte and impedance injury gates | 5 | 0 |

The cohorts overlap. The 800 oral drugs without an exact paired measurement remain unassessed here. Of the 26 covered oral parents, 15 appeared in glutamatergic neurons, 14 in peripheral neurons and none in the GABAergic panel. Some compounds produced different calls across separate test samples or cell systems. The alphabetic match table retains every matched sample, both endpoint hit calls, quality flags, test range and fitted concentration, including disagreements. [All matched sample results](market_matches.csv) · [Counts and denominators](summary.json)

## Identity and replay

EPA supplied structures for the tested substances through DSSTox. We required the RDKit InChIKey from the original SMILES to equal EPA’s full reference key before applying the repository’s salt-removal, charge-neutralization and stereochemistry-preserving parent procedure. Of 292 substance identifiers, 254 passed and mapped to 252 distinct permitted parents. Nineteen lacked a structure or reference key, nine failed the structure or key check and ten had no single organic parent. Only exact standardized parent matches counted. [Source identities](identity_snapshot.csv) · [Identity dispositions](identity_audit.csv)

The compact [numeric snapshot](curve_snapshot.csv.gz) includes every endpoint–sample record, with concentration and response lists in corresponding source order. It contains normalized measurements, not raw microscope images. EPA’s displayed concentration arrays have rounded values for some samples. We retain its fitted-model range and original concentration count separately. The archived workbook and dashboard agreed, to numerical tolerance, on all 706 hit calls, AC50s and benchmark concentrations. ACC is the concentration at each endpoint's defined response cutoff. The archive, individual workbooks, dashboard responses, extracted tables and upstream FDA files have recorded SHA-256 digests. [Archive and input manifest](source_manifest.json) · [Screen input digests](summary.json)

From this directory with the drug screen’s RDKit environment, pandas, NumPy, openpyxl, requests and matplotlib installed, these commands replay the analysis offline or regenerate the snapshot from EPA.

```bash
python analyze.py --output /tmp/neuronal-tolerance-results
python sources.py /tmp/neuronal-tolerance-source --output /tmp/neuronal-tolerance-rebuilt
```

The second command downloads the 193 MB EPA PubChem export and retrieves six assay identity tables plus the 292 chemical-specific curve responses. The original Sherman neurite screen’s accessible compound workbooks contain selected outcomes. This separate EPA collection supplies known screened denominators and concentration measurements across all three pairs. [EPA archived download](https://clowder.edap-cluster.com/api/files/6a85a260e4b0731a36bd04cc/blob) · [Earlier Sherman audit](../market/neurite_audit.json)
