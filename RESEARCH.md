# Alzheimer’s treatment research

**Treatment decision · 12 December 2026**

[Replicate the EC5026 mouse learning curve](research/treatment/ephx2/share.md) and check [losmapimod exposure](research/treatment/glia/p38/share.md). In [198 people on rivastigmine](research/treatment/rivastigmine/README.md), 81 held one score while the other worsened. Baseline models missed the target for predicting preservation of both cognition and daily function. No new intervention has demonstrated benefit in people here. [Decisions and evidence](research/treatment/README.md) · [Earlier PRs](research/treatment/previous.csv)

A [model of central exposure](research/treatment/brain_exposure/README.md) ranked five of five drugs above a human spinal-fluid threshold, but missed by more than threefold on 10 of 32. It cannot justify the concentration for a neuron study.

## Research approach

Start with effects measured in human neurons. Kondo and colleagues measured amyloid secretion and surviving cells after 1,258 drug-library entries were applied to cortical neurons from one familial Alzheimer’s donor. We mapped the entries to 1,168 chemical parents, held out whole chemical families and compared four ranking rules at ten picks per fold. For new drug identities we searched marketed formulations for neighbors of measured hits. Cell counts, neurites, synapses and electrical activity each answer a different question. [Source data and selection rules](paper_watch/drug_screen/amyloid/README.md) · [Family-held-out design](paper_watch/drug_screen/amyloid_model/PROTOCOL.md)

Use a marketed formulation with a known brain-exposure profile as a clinical reference. Add a synthetic peptide through its published target or assay and a supplement through an exact ingredient or trial formulation. Register exposure, active metabolites, tolerability and donor identity before comparing them. [Shared candidate search and ranking protocol](research/PROTOCOL.md)

## Candidate leaderboard

**Earlier screens.** The tables preserve the original rankings and their endpoints. See the [Treatment decisions and model results](research/treatment/README.md) for which compounds merit follow-up now.

The marketed-drug queue has 460 previously untested, identity-checked parents. Twenty-seven had a measured joint hit among their five closest chemical neighbors. Each positive vote depended on one neighbor. These ranks prioritize a blinded experiment. [All 460 ranks](paper_watch/drug_screen/amyloid_model/identity_checked_market.csv) · [Evidence for all 27](paper_watch/drug_screen/amyloid/model_supported.csv)

| Model rank | Marketed candidate | What determines the next decision |
| --- | --- | --- |
| 1 | Balsalazide disodium | Its neighbor betamipron passed the lower-concentration amyloid retest. The marketed prodrug is cleaved in the colon. Verify the active species and free brain exposure. |
| 2 | Benznidazole | Its only positive neighbor, nialamide, missed the amyloid retest. Test the candidate directly for neuronal protection. |
| 3 | Isocarboxazid | Shares the same nialamide evidence. Treat the two predictions as dependent when planning scarce assay slots. |

### Clinical references and other candidate classes

- **Available drug — memantine.** In a randomized add-on trial in moderate-to-severe Alzheimer’s, daily-function scores declined by 2.0 points with memantine and 3.4 with placebo over 24 weeks. It also preserved axon length in an amyloid-challenge culture. Use it as a functional comparator. For a repurposing hypothesis, efavirenz needs paired parent/metabolite measurements because its metabolite can injure neuronal connections. [Memantine trial](https://pubmed.ncbi.nlm.nih.gov/14734594/) · [Culture evidence and harms](paper_watch/functional_rescue/README.md) · [Efavirenz decision](paper_watch/functional_rescue/EFAVIRENZ.md)
- **Custom peptide reference — PRI-002.** This investigational oral D-peptide targets amyloid oligomers. The sponsor’s phase 2 topline report says the study met its safety endpoint and missed its primary efficacy endpoint, change in CDR-SB at 48 weeks. Use this known material to evaluate whether an oligomer assay tracks function. Any new analogue needs its own identity, exposure and neuronal-function measurements. [Phase 1b study](https://www.nature.com/articles/s41467-025-59295-z) · [Phase 2 topline](https://priavoid.com/2026/11/17/priavoid-announces-topline-phase-2-data-for-oral-all-d-peptide-pri-002-in-alzheimers-disease-at-ctad-2026/)
- **Supplement — alpha-tocopherol.** In TEAM-AD, people with mild-to-moderate disease on a cholinesterase inhibitor assigned vitamin E lost 3.15 fewer daily-function points than placebo on average (95% CI 0.92–5.39). Record the studied formulation and concomitant medicines when assessing transfer and harms. DHA supplementation provides a negative trial comparator for cognitive decline. [TEAM-AD](https://pubmed.ncbi.nlm.nih.gov/24381967/) · [DHA trial](https://pubmed.ncbi.nlm.nih.gov/21045096/)

## Benchmark leaderboard

Each row replays the original ten selections per held-out fold. A hit required Aβ42 at most 80% of vehicle, an Aβ42/Aβ40 ratio no higher than vehicle, and surviving-cell count at least 90% of vehicle. The 50 slots span five folds. The tissue came from one person. [Original selections and outcomes](paper_watch/drug_screen/amyloid_model/held_out.csv)

<!-- begin scored round -->

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Neighbors, amyloid and count | 7 / 50 | 0 |
| Neighbors, amyloid only | 4 / 50 | 0 |
| Ridge, amyloid and count | 3 / 50 | 0 |
| Ridge, amyloid only | 0 / 50 | 0 |

<!-- end scored round -->

At this budget random selection averaged 0.77 hits. The family-resampled 95% interval for the leading rule’s precision was 3.0%–24.6%, conditional on the fitted predictions. Resolving one mixture and rebuilding folds yielded 4/50, below the original five-hit threshold. Excluding registry-identified heterogeneous materials more broadly yielded 6/50 after refitting. Four of the original seven passed the lower-concentration amyloid retest, which lacked a second survival measurement. [Model comparison](paper_watch/drug_screen/amyloid_model/README.md) · [Identity sensitivity](paper_watch/drug_screen/amyloid_model/IDENTITIES.md) · [Retest results](paper_watch/drug_screen/amyloid/held_out_followup.csv)

<!-- begin follow-ups -->

### Lower-concentration retest

Pass the original joint screen and the 1 µM amyloid retest. The same frozen selections face a second concentration. The original investigators retested selected compounds and used a second clone from the same person. Survival was measured only in the first screen. Unresolved slots are primary hits without retest outcomes. [Source](paper_watch/drug_screen/amyloid/held_out_followup.csv) · [Registered lists](research/rounds/2026-12-05-amyloid-retest/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Neighbors, amyloid and count | 4 / 50 | 2 |
| Ridge, amyloid and count | 2 / 50 | 1 |
| Neighbors, amyloid only | 1 / 50 | 3 |
| Ridge, amyloid only | 0 / 50 | 0 |

### Neuron and glia preservation using CellGemma representations

All six margins met in at least two later runs. Retrospective family-held ranking. Drug-only text, measured and generated states use the same pool. Previous assay outcomes are known. [Source](research/treatment/cell_state/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-cell-state/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| First measured minimum margin | 2 / 5 | 0 |
| Model before cell input | 1 / 5 | 0 |
| Measured difference | 1 / 5 | 0 |
| Structure and model before cell input | 1 / 5 | 0 |
| Structure and joint fit difference | 1 / 5 | 0 |
| Training mean | 0 / 5 | 0 |
| Three chemical neighbors | 0 / 5 | 0 |
| Chemical kernel | 0 / 5 | 0 |
| Drug text | 0 / 5 | 0 |
| Reference input | 0 / 5 | 0 |
| Measured case input | 0 / 5 | 0 |
| Joint fit difference | 0 / 5 | 0 |
| Separate fit difference | 0 / 5 | 0 |
| Structure and drug text | 0 / 5 | 0 |
| Structure and reference input | 0 / 5 | 0 |
| Structure and measured case input | 0 / 5 | 0 |
| Structure and measured difference | 0 / 5 | 0 |
| Structure and separate fit difference | 0 / 5 | 0 |
| First measured neuron rescue | 0 / 5 | 0 |

### Alzheimer’s disease · retrieval of clinical development targets

Direct clinical precedence at Phase 2 or later, including preapproval and approval. Retrospective target prioritization on Open Targets 26.09. No qualifying record counts as a retrieval miss. A hit cannot establish therapeutic benefit. [Source](research/treatment/human_targets/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-clinical-targets/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Number of drugs | 13 / 20 | 0 |
| Reference expression | 6 / 20 | 0 |
| Joint ParticleGAN | 5 / 20 | 0 |
| Separate ParticleGAN | 4 / 20 | 0 |
| Measured change | 4 / 20 | 0 |
| Empirical reconstruction | 4 / 20 | 0 |
| Number of drugs and genetics | 4 / 20 | 0 |
| CellGemma residual | 3 / 20 | 0 |
| Separate ParticleGAN and CellGemma | 3 / 20 | 0 |
| Human genetics | 2 / 20 | 0 |
| Separate ParticleGAN and genetics | 2 / 20 | 0 |
| Measured change and genetics | 1 / 20 | 0 |

### Do the same compounds preserve supporting cells?

Neuron and glia thresholds met in at least two of three held repeats. Rat cell counts. Some examples from the study were known. These results do not measure memory. Retrospective export of ordered choices committed at 09472f4 before scoring. [Source](research/treatment/glia/README.md) · [Registered lists](research/rounds/2026-12-12-glia/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Minimum margin | 2 / 5 | 0 |
| MAPK14 annotation | 2 / 5 | 0 |
| Structure regression | 2 / 5 | 0 |
| Target regression | 2 / 5 | 0 |
| Equal kernel mixture | 2 / 5 | 0 |
| Neuron response | 0 / 5 | 0 |
| Tau and ATP networks | 0 / 5 | 0 |

### Neuron and glia counts using independent RNA profiles

All six margins met in at least two later runs. Retrospective comparison using 24-hour LINCS profiles. Complete chemical families are held out for prediction. The original endpoint measurements are known. [Source](research/treatment/lincs/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-lincs/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| First measured minimum margin | 2 / 5 | 0 |
| Training mean | 0 / 5 | 0 |
| Three chemical neighbors | 0 / 5 | 0 |
| Three RNA neighbors | 0 / 5 | 0 |
| Chemical kernel | 0 / 5 | 0 |
| RNA kernel | 0 / 5 | 0 |
| Chemistry plus RNA | 0 / 5 | 0 |
| Cell line count and agreement | 0 / 5 | 0 |
| Mixture with measured contrast | 0 / 5 | 0 |
| Mixture with ParticleGAN | 0 / 5 | 0 |
| Mixture with separate fits | 0 / 5 | 0 |
| First measured neuron rescue | 0 / 5 | 0 |

### Transfer from the tau screen to miR-132

At least 1.5 times the batch vehicle median and above every retained vehicle control. Primary analysis of new chemical structures. This is a reporter of RNA abundance. Retrospective export of ordered choices committed at c77fdb4 before scoring. [Source](research/treatment/mir132/README.md) · [Registered lists](research/rounds/2026-12-12-mir132/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Tau and ATP networks | 0 / 10 | 0 |
| Nearest confirmed tau hit | 0 / 10 | 0 |
| Five chemical neighbors | 0 / 10 | 0 |
| Chemical ridge | 0 / 10 | 0 |

### Neuron and glia preservation on the JUMP overlap

Two of three later repeats meet all six count thresholds. Retrospective family-held predictions. The two observed rules require screening the entire library. This measures counts in rat cell cultures. [Source](research/treatment/morphology/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-morphology/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Three image neighbors | 1 / 5 | 0 |
| Chemical kernel | 1 / 5 | 0 |
| First measured minimum margin | 1 / 5 | 0 |
| Training mean | 0 / 5 | 0 |
| Three chemical neighbors | 0 / 5 | 0 |
| Image kernel | 0 / 5 | 0 |
| Equal kernel mixture | 0 / 5 | 0 |
| Image response length | 0 / 5 | 0 |
| First measured neuron rescue | 0 / 5 | 0 |

### Alzheimer’s · placebo comparisons by mapped target

Favorable active versus placebo contrast on a specified primary measure with nominal two-sided P below 0.05 or a 95% interval excluding no effect. Retrospective. ClinicalTrials.gov protocol snapshot processed 11 December 2026. One study per parent. A pass on one measure does not establish an overall benefit or tolerable safety. [Source](research/treatment/trial_effects/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-placebo/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Other indications | 2 / 5 | 1 |
| Study enrollment | 2 / 5 | 0 |
| Reference abundance | 1 / 5 | 0 |
| Number of drugs | 1 / 5 | 1 |
| Separate ParticleGAN | 0 / 5 | 1 |
| Joint ParticleGAN | 0 / 5 | 1 |
| Measured change | 0 / 5 | 1 |
| Empirical reconstruction | 0 / 5 | 1 |

### Alzheimer’s · placebo comparisons by small molecule

Favorable active versus placebo contrast on a specified primary measure with nominal two-sided P below 0.05 or a 95% interval excluding no effect. Retrospective. ClinicalTrials.gov protocol snapshot processed 11 December 2026. One study per parent. A pass on one measure does not establish an overall benefit or tolerable safety. [Source](research/treatment/trial_effects/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-placebo-molecules/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Other indications | 2 / 4 | 1 |
| Joint ParticleGAN with CellGemma | 2 / 4 | 0 |
| Measured state with CellGemma | 2 / 4 | 0 |
| Separate ParticleGAN | 1 / 4 | 0 |
| Joint ParticleGAN | 1 / 4 | 0 |
| Measured change | 1 / 4 | 1 |
| Empirical reconstruction | 1 / 4 | 0 |
| Reference abundance | 1 / 4 | 0 |
| Number of drugs | 1 / 4 | 1 |
| Study enrollment | 1 / 4 | 0 |
| Separate ParticleGAN with CellGemma | 1 / 4 | 0 |

### Alzheimer’s disease · transfer from two reference interventions

Favorable primary contrast with placebo on a fixed endpoint with two-sided P below 0.05 or a 95% interval excluding no effect. Retrospective transfer using representations of compounds and disease states. Same trials as the small molecule comparison. No credit for approval, trial phase or target annotation. [Source](research/treatment/transfer/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-pretrained/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Separate state with tau network only | 3 / 4 | 0 |
| CellGemma on separate ParticleGAN | 3 / 4 | 0 |
| CellGemma on joint ParticleGAN | 3 / 4 | 0 |
| CellGemma on measured state | 3 / 4 | 0 |
| CellGemma on reference state | 3 / 4 | 0 |
| ParticleGAN with CellGemma, ChemBERTa and tau network | 2 / 4 | 1 |
| Measured state with the same networks | 2 / 4 | 1 |
| Joint ParticleGAN with the same networks | 2 / 4 | 0 |
| Reference state with the same networks | 2 / 4 | 0 |
| Morgan similarity | 2 / 4 | 0 |
| Same target and action | 2 / 4 | 1 |
| Shared mechanism target | 2 / 4 | 1 |
| Measured state with CellGemma | 2 / 4 | 0 |
| Other indications | 2 / 4 | 1 |
| Before cell profile with the same networks | 1 / 4 | 0 |
| ChemBERTa and tau network | 1 / 4 | 1 |
| Separate state with ChemBERTa only | 1 / 4 | 1 |
| CellGemma before cell profile | 1 / 4 | 1 |
| Separate ParticleGAN with CellGemma | 1 / 4 | 0 |
| Separate ParticleGAN | 1 / 4 | 0 |
| Measured change | 1 / 4 | 1 |
| Study enrollment | 1 / 4 | 0 |
| ChemBERTa | 0 / 4 | 1 |
| Tau and viability network | 0 / 4 | 1 |

### Alzheimer’s disease · retrieval of human genetic support

Direct disease GWAS evidence with Locus-to-Gene score at least 0.5. Retrospective target prioritization on Open Targets 26.09. No qualifying record counts as a retrieval miss. A hit cannot establish therapeutic benefit. [Source](research/treatment/human_targets/PROTOCOL.md) · [Registered lists](research/rounds/2026-12-12-risk-genes/picks.json)

| Ranking method | Confirmed hits / slots | Unresolved |
| --- | ---: | ---: |
| Separate ParticleGAN | 2 / 20 | 0 |
| Joint ParticleGAN | 2 / 20 | 0 |
| Measured change | 2 / 20 | 0 |
| Empirical reconstruction | 2 / 20 | 0 |
| Reference expression | 2 / 20 | 0 |
| CellGemma residual | 2 / 20 | 0 |
| Number of drugs | 1 / 20 | 0 |
| Separate ParticleGAN and CellGemma | 1 / 20 | 0 |

<!-- end follow-ups -->

## Next experiment

Compare saracatinib at 2, 5 and 10 nM under amyloid stress across independent neuronal donors. Check measured free drug, sodium current, firing, synaptic integrity and viability. Stop if the benefit disappears below 10 nM or harms accompany it. Include memantine as a functional reference and atorvastatin as an injury comparator. The human trial did not establish efficacy. [Treatment decisions and model results](research/treatment/README.md)

## Evidence and reproduction

Run `python3 -B research/build.py --check` from the repository root to verify the scored round and report. The JSON includes each selected identity, outcome and input hash. [Machine-readable leaderboard](docs/leaderboard.json) · [Round adapter](research/round.py) · [How to score the next round](research/PROTOCOL.md#replay-or-open-a-round)

[Evidence and open decisions](STATUS.md#treatment-research) · [SEA-AD gene explorer](docs/microglia.html) · [NeuroKO benchmark](docs/neuroko-40k/index.html)
