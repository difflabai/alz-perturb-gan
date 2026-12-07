# Which Alzheimer’s programs would a two-place research shortlist miss?

[Should baseline cognition decide who receives additional exercise for Alzheimer’s?](rehabilitation_offers/README.md)

[Does a week-13 decline in daily function identify who still needs help at six months?](functional_checkpoint/README.md)

[What is the relapse risk when an antipsychotic is stopped after an Alzheimer’s patient responds?](shorter_course/README.md)

[How much time did donanemab add before a sustained change in dementia stage?](time_before_event/README.md) [Uncertainty and timing of the gain](time_before_event/README.md#how-much-gain-is-supported)

[Did aerobic exercise preserve both delayed recall and everyday function?](paired_rehabilitation/README.md)

[How many people had agitation relief without an adverse-event exit?](joint_outcomes/README.md)

[Can a small local sample improve treatment forecasts?](local_outcomes/README.md)

[Which Alzheimer’s treatment effects carried into another trial?](treatment_forecasts/README.md)

[How often do people stop brexpiprazole for adverse effects during treatment for agitation?](agitation_tolerability/README.md)

[Can dementia severity identify who benefits from supervised aerobic exercise?](aerobic_rehabilitation/README.md)

[Does coordinated dementia care give people more time at home?](home_time/README.md)

[Did hearing care reduce falls?](hearing_falls/README.md)

[Can a risk score identify who gains cognitively from hearing care?](hearing_care/README.md)

[Do participant and caregiver ratings confirm gains in daily function?](participant_decisions/README.md#did-participants-and-caregivers-agree-on-gains-in-daily-function)

[Did gains in word recall coincide with better daily function?](participant_decisions/README.md)

[Does genotype-specific edema risk transfer from donanemab to lecanemab?](marker_replication/README.md)

[Does APOE genotype help predict brain swelling with modified donanemab titration?](pretreatment/README.md)

[Does a rivastigmine patch improve tolerability enough to change the choice of formulation?](regimen_decisions/README.md)

[How often did adverse effects lead people to stop a higher dose of donepezil?](clinical_events/README.md)

[Does increasing donepezil from 5 to 10 mg improve global function?](external_populations/README.md)

[Predicting stage progression and global improvement with separate treatment-arm models](arm_sharing/README.md)

[Donanemab, confirmed stage progression and the need for frequent help at home](daily_function/README.md)

[What donanemab participants experienced at 24 and 52 weeks](early_visits/README.md)

[Donepezil, cognition and daily function in a separate Lewy body dementia trial](setting_evidence/README.md)

[Prospective TRAILBLAZER-ALZ 7 forecast for donanemab and one-year cognitive decline](prospective/README.md)

[Forecasts of placebo decline and antibody benefit](background_risk/README.md)

[Lecanemab edema predictions at a second memory clinic](care_setting/README.md) · [Source-only calibration and later trial results](risk_readout/README.md)

Two review slots allocated by ParticleGAN’s confirmation probabilities would have omitted both lecanemab and donanemab. The size of the earlier trial effect for each drug would have selected both. Each subsequently showed slower decline in an independently randomized population.

## What the randomized trials measured

In CLARITY AD, people with early symptomatic Alzheimer’s disease and confirmed amyloid who received lecanemab averaged 0.45 fewer points of decline on the Clinical Dementia Rating Sum of Boxes (CDR-SB) over 18 months (95% CI 0.23 to 0.67). The difference on the ADCS-MCI-ADL daily-function scale was 2.0 points (1.2 to 2.8). Amyloid-related edema or effusion (ARIA-E) occurred in 12.6% with lecanemab and 1.7% with placebo. [CLARITY AD](https://doi.org/10.1056/NEJMoa2212948)

TRAILBLAZER-ALZ 2 enrolled people with early symptomatic disease and amyloid and tau pathology. At 76 weeks, the low/medium tau group assigned donanemab had 0.67 fewer CDR-SB points of decline (0.40 to 0.95) and a 1.83-point advantage in instrumental daily activities (0.91 to 2.75). An exploratory analysis counted progression to a higher global CDR stage at two consecutive visits. Its hazard ratio was 0.61 (0.47 to 0.80) in the low/medium tau group and 0.63 (0.51 to 0.77) in the combined population. ARIA-E occurred in 24.0% versus 1.9% in the full safety population. The measured benefit was slower progression. The next research decision is whether individual-level data can reliably identify people with a greater absolute chance of retaining function at an acceptable risk of symptomatic ARIA. [TRAILBLAZER-ALZ 2, Figure 3 and Table 3](https://jamanetwork.com/journals/jama/fullarticle/2807533)

## Did the observed benefit differ by sex?

Sex-specific differences pointed in opposite directions in the two antibody trials. The whole-program model gave women and men the same forecast within each drug. [Subgroup estimates and uncertainty](subgroups/README.md)

In a separate clinic cohort, MRI detected ARIA-E in 57 of 468 lecanemab recipients. The archived genotype-specific ParticleGAN predictions implied 7.9 cases and the direct trial frequencies implied 53.4. [External safety comparison](external/README.md)

## What fits in two review slots

The table counts programs with at least one separate trial whose lower 95% benefit limit cleared zero. Each drug counts once. Each column selects two of four drugs using only the anchor data. Expected counts average ties uniformly. A program with several trials has more opportunities to qualify. [Trial-by-trial counts and all-trials criterion](programs.csv)

| Ranking rule | By forecast effect | By forecast confirmation probability |
| --- | ---: | ---: |
| Same drug’s anchor trial | 2 of 3 | 1 of 3 |
| Zero effect | 1.5 of 3 | 1.5 of 3 |
| Gaussian prior | 2 of 3 | 1 of 3 |
| Empirical prior | 1 of 3 | 1 of 3 |
| ParticleGAN primary | 1 of 3 | 1 of 3 |
| ParticleGAN challenger | 1 of 3 | 1 of 3 |

Gantenerumab ranked first by both model scores. GRADUATE II’s CDR-SB interval included zero. The other slot went to aducanumab on probability and to donanemab on magnitude. EMERGE favored aducanumab, while its anchor ENGAGE had a point estimate in the opposite direction. No program cleared the source’s stricter two-trial test after adjustment across the four drugs. An additional lower-dose gantenerumab trial, SCarlet RoAD, left the shortlist result unchanged. [GRADUATE I and II](https://doi.org/10.1056/NEJMoa2304430) · [EMERGE and ENGAGE](https://doi.org/10.14283/jpad.2022.30)

## How to reproduce the comparison

The four-program panel was selected retrospectively. The source fits learned from anchor trials for three other drugs and updated the estimate with the target drug’s own anchor. The confirmation trials had distinct participants, and some sister trials ran concurrently. Their outcomes were public by the time this shortlist audit was designed. Here the probability is the chance of a follow-up trial clearing a specified lower confidence bound given a planned standard error. We set that standard error equal to the anchor’s for the table. The effect-ranking scale is CDR-SB points of decline averted per 78 weeks. The source approximates change as linear across trial horizons. Individual study estimates above use their original follow-up times. [Frozen forecasts and fit instructions](https://github.com/difflabai/alz-perturb-gan/tree/9730b16b14f5297135b87036c46fc07e3fd7f26f/research/trial_replication) · [Trial sources and statistical methods](https://github.com/difflabai/alz-perturb-gan/tree/9730b16b14f5297135b87036c46fc07e3fd7f26f/research/replicated_benefit)

For the primary margin, results include budgets of one through four programs. At two slots we also vary the benefit margin, allow half or twice the anchor standard error and include additional trial evidence when available. The code enumerates ties to ten decimal places. The stricter two-trial result in the program file includes the anchor and applies a Holm adjustment across drugs. [All budgets and sensitivity results](coverage.csv) · [Individual scores and ranks](rankings.csv)

The 16 source fits used ParticleGAN 0.16.2 with the shared ALZ Unified v17 formulation, two seeds and two transport settings. Run the following from the repository root with Python 3. The audit checks the archived input hashes and reproduces all three tables offline. The manifest identifies the exact source commit and file for each input. [Source manifest](manifest.json) · [Shared formulation](inputs/formulation.json) · [Released wheel](https://pypi.org/project/particlegan/0.16.2/)

```sh
python3 research/replication_priorities/audit.py --check
```
