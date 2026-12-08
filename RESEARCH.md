# Alzheimer’s treatment research

In 351 Japanese patients with severe Alzheimer’s disease, increasing donepezil from 10 to 23 mg yielded a 0.0-point cognitive advantage at 24 weeks (95% CI −1.7 to +1.8). In a separate Korean trial, a slower increase reduced nausea from 13/54 to 10/106, with uncertain improvement in overall completion. ParticleGAN predicted 7.9 fewer nausea cases per 100 against 14.6 fewer observed. [Dose comparisons, frozen forecasts and functional outcomes](https://github.com/difflabai/alz-perturb-gan/tree/research/donepezil-escalation-v17/research/donepezil_escalation)

In VALID, 71/248 eligible families assigned home occupational therapy and 58/215 assigned usual care had documented maintenance of daily function at 26 weeks. The therapy group was more often assessed. Across 230 held families, offering 115 places by ParticleGAN yielded an estimated +2.4 maintenances per 100 versus a lottery (95% interval −4.5 to +9.1). The results give no basis for rationing access with this score. [Individual forecasts, leisure participation and follow-up](https://github.com/difflabai/alz-perturb-gan/tree/research/valid-home-v17/research/valid_home)

With four early caregiver interviews for 16 Irish participants, a frozen ParticleGAN forecast reached one of the three documented losses of daily function. Ranking by baseline cognitive screen reached two. Among 11 people assessed after group activity practice, caregiver distress fell for eight, including four whose daily function declined. Keep both outcomes in the evaluation. [Frozen interviews and outcomes at home](https://github.com/difflabai/alz-perturb-gan/blob/research/daily-task-transfer-v17/research/daily_task_transfer/README.md)

In ACTIVE, memory training yielded seven more documented two-year word-list gains per 100 than no contact. The frozen ParticleGAN rule for 315 places among 633 people in three held centers had an estimated one-year advantage of two gains per 100 over lottery (95% interval −1 to +5). In the 272-person functional subset its choices scored worse on everyday problem solving at two years. Keep access to training independent of this forecast. [Frozen offers, all trial participants and functional outcomes](research/active_memory_places/README.md)

In 23 Swiss dementia care homes, adding monthly nurse-led care-planning meetings to structured symptom assessment had an uncertain effect on staff-rated quality of life. Accounting for study period gave −1.33 points on the 100-point scale (95% CI −5.71 to +3.05). In 66 held-out residents awaiting the program, real-only regression forecast six-month quality of life with 10.13 points of error compared with 10.38 for ParticleGAN. [Randomized rollout, missing follow-up and frozen forecasts](research/person_profile_care/README.md)

Among 426 older adults with low measured flavanol intake, a randomized cocoa extract improved one-year recall by 0.635 words on a 20-word test. The three-year estimate was 0.14 words (95% CI −0.44 to +0.72). Frozen no-assay predictions did not establish who should receive the supplement. [COSMOS-Web individual treatment comparisons](research/flavanol_memory/README.md)

Among 62 people with Alzheimer’s dementia receiving rivastigmine patches, nine with stable or improved MMSE still lost 5–25 points of daily function. With 16 caregiver interviews, logistic regression reached ten of 21 people with functional loss and the prespecified ParticleGAN rule reached six. In an independent randomized trial restricted to people with confirmed cognitive and functional decline, the higher patch strength slowed instrumental daily-activity loss but increased nausea and vomiting. [Frozen functional review, patient outcomes and randomized dose comparison](research/rivastigmine_review/README.md)

In a randomized comparison of two memory aids for mild cognitive impairment or mild dementia, ten of 11 held participants who completed half or fewer of their first-week calls and photos later completed less than half. With seven review slots, simple regression found seven later low completers, ParticleGAN six. The model identified no supported subgroup for choosing timed reminders over a coached voice recorder. [Frozen app choices, measured task completion and home crossover evidence](research/home_reminders/README.md)

Among eight PRI-002 recipients with full week-four profiles, a single one-hour blood measurement identified all three with the lowest later exposure. Direct ParticleGAN found two. Reconstructing a discrepant concentration from the published figure changed the numerical errors and preserved those choices. Exposure did not establish who improved on delayed recall. [Frozen monitoring test, source reconciliation and memory outcomes](research/pri002_monitoring/README.md)

Four weeks after stopping PRI-002, the nine active recipients gained 2.69 more word-list learning points than the ten placebo recipients and 1.02 fewer delayed-recall words. A frozen ParticleGAN predicted individual delayed-recall change with 2.05 words of error versus 1.08 for the training-arm mean. The larger trial missed its 48-week primary efficacy endpoint. [Participant forecasts, memory measures and daily function](research/pri002_recall/README.md)

Seven of ten ketogenic-diet completers improved by at least four ADAS-Cog points. Of six responders retested a month after stopping, one retained that gain. A diary-based ParticleGAN had greater error than the other patients’ mean change. A separate 26-person randomized crossover trial favored the diet by 3.13 daily-function points over 12 weeks, with five ketogenic-period withdrawals. [Individual cognitive forecasts, post-diet follow-up and randomized function](research/ketogenic_cognition/README.md)

Six months after training for amnestic MCI, 11/21 people receiving strategy coaching and 10/22 receiving ordinary cognitive exercises made fewer delayed-recall errors while preserving correct submissions. ParticleGAN targeting 15 coaching places gave an estimated +0.93 net recall points per eligible person over random offers, or +0.57 after regression adjustment (95% interval −0.02 to +1.17). Its prediction error improved by 0.07 points against the required 0.5. [Frozen patient forecasts, recall outcomes and everyday function](research/metacognitive_recall/README.md)

Among residents taking an antipsychotic at entry, 7/69 in WHELD staff-training homes and 8/72 receiving usual care were off medication with stable or improved agitation at nine months. Only five of those 15 had medication histories that corroborated prior use. In held care homes, a class-balanced ParticleGAN reached three of the 15 in 46 research places and missed all five corroborated cases. [Participant forecasts, medication histories and functional outcomes](research/antipsychotic_training/README.md)

After an acute hospital admission with confusion, 43 of 115 people whose cognition improved needed help getting between bed and chair at 90 days. With 164 early checks, ParticleGAN reached 91 of the 150 known to need help and logistic regression reached 99. Specialist ward care improved the hospital experience, while its effect on later independent transfers remained uncertain. [Frozen patient-level predictions and randomized ward outcomes](research/acute_hospital_recovery/README.md)

WHELD staff training improved proxy-rated quality of life and reduced agitation in the randomized care-home trial. Across 847 residents in 67 home ID groups, prioritizing homes by ParticleGAN estimated 0.7 more residents per 100 with documented quality of life maintained than a lottery at the same training capacity (95% interval −3.4 to +4.9). A stage-based rule also varied across blocks. [Frozen home offers, resident outcomes and randomized training evidence](research/wheld_allocation/README.md)

After six weeks of group PARO sessions for mild dementia, ten of the 19 people who gained at least two cognitive-test points at week 10 had shown no such gain at week 6. With seven review appointments in a held setting, ParticleGAN and logistic regression each found two of five people whose scores fell after sessions ended. [Frozen forecasts, observed trajectories and a randomized plush-toy comparison](research/paro_followup/README.md)

In a randomized pilot of supervised exercise added to cognitive training and diet, seven of 15 older adults gained a point of delayed recall in each group. ParticleGAN tied ridge regression on the value of prioritizing 15 places. The broader memory battery favored exercise by six points and warrants replication with everyday function measured. [Frozen individual forecasts and randomized memory outcomes](research/exercise_memory/README.md)

In 17 people with paired saracatinib measurements, a proportional blood-to-CSF model had 0.57 nM held-out error versus 4.17 for the original ParticleGAN. Anchoring ParticleGAN to the line recovered 0.57 nM. The later trial’s rounded molar summary allows at most two of 13 sampled participants to have reached the 10 nM used in a functional neuron assay. Test 2 and 5 nM alongside 10 nM before advancing the compound. [Paired human exposures, model comparison and bounds on assay coverage](research/saracatinib_exposure/README.md)

In a human neuron screen, three compounds failed a higher concentration yet protected synapses and dendrites at a lower one after microglia were added. ParticleGAN’s five choices had one confirmed hit, one failure and three unknowns. Direct source measurements found two confirmed hits. Keep lower concentrations in the retest and use GNE-3511 as a laboratory comparator. [Whole-compound forecasts, dose reversals and the saracatinib clinical comparison](research/synapse_screen/README.md)

A direct training recall score matched ParticleGAN in finding five of seven people with low later recall of a personal event. In a second study the model assigned zero probability of low recognition to all 20 app users, including five who subsequently scored low. Continue to check the practised memory directly. [Held-out predictions and observed memory outcomes](research/memory_practice/README.md)

In DOMINO-AD, continuing donepezil for one year reduced estimated nursing-home placement from 37% to 20% in people already taking it. ParticleGAN predicted the one-year difference among participants starting memantine within half a percentage point, then substantially overstated the four-year advantage. [Patient outcomes, held-out forecasts and treatment duration](research/donepezil_placement/README.md)

In a retrospective test across two human brain donors, ParticleGAN and the source measurements both ranked 1C22 first for preserving electrical plasticity in mouse slices. Both retained measurements at two concentrations for all three candidates. The lecanemab analogue ranked last of six for human-neuron branch protection in all three structural experiments, making it an important clinical benchmark for the next functional panel. [Electrical predictions, source discrepancies and exposure](research/antibody_plasticity/README.md)

A controlled test showed that the shared ALZ generator missed a known two-standard-deviation treatment difference. Separate networks recovered 1.92–2.05 SD, but in the THC–CBD trial they would have shortened follow-up for four people who maintained both outcomes. Retain the full assessments. [Positive controls and held-out decisions](research/treatment_conditioning/README.md)

In a small randomized THC–CBD trial, 4/13 treated participants and 4/12 placebo participants maintained both cognition on ADAS-Cog and caregiver-rated dementia severity at week 26. Of four evaluable people flagged by the early ParticleGAN forecast for abbreviated follow-up, two maintained both. Keep full outcome collection in a replication. [Held-out forecasts and observed trial outcomes](research/cannabinoid_cognitive_function/README.md)

In early Alzheimer’s disease with two APOE ε4 copies, estimated CDR-SB benefit was −0.28 points for lecanemab and +0.41 for donanemab. Both intervals included zero. Their original regimens added roughly 29 and 37 MRI-detected swelling events per 100 treated in this group. A simple forecast that reduced differences between genotypes was closest on the independent trial’s clinical scale. [Clinical benefit, daily function and harm by genotype](research/antibody_genotype_benefit/README.md)

A rule trained on the Holthoff trial would offer aerobic exercise to 75 of 76 ADEPT participants at a ten-point minimum benefit. The choice matched simple group rates and added little over a universal offer. Separate UK trials found benefit on individually practised goals in GREAT and higher costs without better general daily function in VALID. [Randomized offer comparison and service costs](research/replication_priorities/rehabilitation_offers/README.md)

In ADEPT, 17/21 participants with early decline and 11/46 without it finished below their own baseline. Simple source group rates had lower prediction error than ParticleGAN. The early score can prioritize a follow-up hypothesis, although it missed 11 of 28 assessed later declines. [External rehabilitation trial](research/replication_priorities/functional_checkpoint/README.md)

In the 34 mg HARMONY Alzheimer subgroup, psychosis relapse was documented in 14/59 assigned to stop pimavanserin and 6/57 assigned to continue. The hazard ratio for continuation was 0.47 (95% CI 0.18–1.21). The earlier risperidone model came close to the documented relapse fraction, but uncertainty and early censoring prevent a patient-level stopping rule. The modest model advantage in the 34 mg subgroup disappeared in the sponsor’s broader 123-person Alzheimer analysis. [Reduced-course evidence and forecasts](research/replication_priorities/shorter_course/README.md)

Over 76 weeks, the published combined-tau curves imply about 31 additional days before a sustained increase in Clinical Dementia Rating global stage with donanemab. The mean early hazard forecast the later treatment difference within one day. Both ParticleGAN settings and the transferred model had larger errors. [Trial curves and forecast results](research/replication_priorities/time_before_event/README.md) [Uncertainty and timing of the gain](research/replication_priorities/time_before_event/README.md#how-much-gain-is-supported)

Can a drug screen pick compounds that preserve human neurons and, eventually, memory and daily independence? Accounting for cell survival found seven amyloid-screen hits in 50 picks. The next test is whether the picks protect neuronal connections.

Randomized trials distinguish slowing daily decline from reducing agitation. A forecast tested across three disease projects underestimated adverse-event stops in a flexible-dose agitation trial. [Treatment decisions and cross-trial forecasts](research/replication_priorities/treatment_forecasts/README.md)

Twenty-five completed outcomes per arm improved forecasts of the remaining participants when combined with earlier trial rates. A small sample from a different trial increased the error for adverse-event study exits. [Local outcomes and forecasts](research/replication_priorities/local_outcomes/README.md)

For flexible-dose brexpiprazole, trial 284 permits a small disadvantage or an advantage in the proportion achieving agitation relief without an adverse-event exit. [Joint treatment outcomes](research/replication_priorities/joint_outcomes/README.md)

In the ADEPT workbook, 14/39 aerobic-exercise participants and 13/37 stretching participants maintained both daily function and delayed recall. The report also compares evidence for rehabilitation directed at a patient-selected everyday task. [Paired rehabilitation outcomes](research/replication_priorities/paired_rehabilitation/README.md)

## Research approach

Start with effects measured in human neurons. Kondo and colleagues measured amyloid secretion and surviving cells after 1,258 drug-library entries were applied to cortical neurons from one familial Alzheimer’s donor. We mapped the entries to 1,168 chemical parents, held out whole chemical families and compared four ranking rules at ten picks per fold. For new drug identities we searched marketed formulations for neighbors of measured hits. Cell counts, neurites, synapses and electrical activity each answer a different question. [Source data and selection rules](paper_watch/drug_screen/amyloid/README.md) · [Family-held-out design](paper_watch/drug_screen/amyloid_model/PROTOCOL.md)

Use a marketed formulation with a known brain-exposure profile as a clinical reference. Add a synthetic peptide through its published target or assay and a supplement through an exact ingredient or trial formulation. Register exposure, active metabolites, tolerability and donor identity before comparing them. [Shared candidate search and ranking protocol](research/PROTOCOL.md)

## Candidate leaderboard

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

<!-- end follow-ups -->

## Next experiment

Test whether the survival-aware ranking can beat an evidence-based list on **neuronal protection**. Freeze equally sized lists after adjudicating feasible free brain exposure for each active species. Use fluvastatin as a biomarker comparator, memantine as a functional reference and atorvastatin as an injury control. In blinded, independent donor cultures measure preserved neurite length and electrical activity alongside viable cells. Establish the minimum functional change from blinded control variability before opening drug identities. Drop a pick that lowers amyloid while impairing function. Advance a method only after its extra functional hits reproduce in new donors. A clinical study would measure cognition, daily function and harms over time. [Functional study and exposure decisions](paper_watch/drug_screen/DISCOVERY.md) · [Injury controls](paper_watch/drug_screen/neuronal_tolerance/README.md)

## Evidence and reproduction

Run `python3 -B research/build.py --check` from the repository root to verify the scored round and report. The JSON includes each selected identity, outcome and input hash. [Machine-readable leaderboard](docs/leaderboard.json) · [Round adapter](research/round.py) · [How to score the next round](research/PROTOCOL.md#replay-or-open-a-round)

[Evidence and open decisions](STATUS.md#treatment-research) · [SEA-AD gene explorer](docs/microglia.html) · [NeuroKO benchmark](docs/neuroko-40k/index.html)
