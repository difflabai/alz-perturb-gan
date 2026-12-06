# Can a local placement rate predict the effect of caregiver counseling?

The three-country trial gives families a reason to consider structured counseling even though its effect on nursing-home placement was uncertain. In the original 158-spouse randomized study, five individual or family sessions over three months with ongoing access to advice reduced caregiver depressive symptoms over two years. In the follow-up analysis of 155 families, 35/79 patients in the counseling arm and 36/76 controls entered a nursing home. The crude difference was **31 fewer placements per 1,000** (95% interval 183 fewer to 123 more). The adjusted time-to-placement hazard ratio was 1.06 (0.63 to 1.78). All patients received donepezil. [Caregiver depression trial](https://pubmed.ncbi.nlm.nih.gov/18978250/) · [Placement and survival study, Tables 2 and 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC2738999/)

The observed placement difference ranged from 269 fewer per 1,000 in Australia to 139 more in the UK and 38 more in the US. Each site included only 51 or 52 participants and these exploratory site results share the same trial. Country-specific services, caregiving arrangements, disease severity and censoring limit transfer. Follow-up averaged 5.4 years and extended to 8.5 years. The New York source program had offered counseling on demand for longer, and Minnesota involved adult-child caregivers. [Site contrasts and intervals](observed_effects.csv) · [Source and Minnesota context](../arm_transport/README.md)

**Living at home.** Neither the admission margin nor survival alone gives the number alive without prior nursing-home admission at the last observation. Using each site’s printed arm counts, between 7 and 37 of 79 intervention patients and between 7 and 29 of 76 controls could meet both conditions. The resulting difference ranges from 293 fewer to 376 more per 1,000. These are overlap bounds for the reported sample. Table 3’s marginal total column for vital status disagrees with its arm cells, so we used only the six site-by-arm columns. A family’s preference, safety at home and caregiver well-being remain separate outcomes. [Site margins](status_margins.csv) · [Joint-outcome bounds](clinical_bounds.csv)

## Does knowing the local control risk improve the forecast?

With the pooled three-country control rate, the model predicted 44.1% versus 44.3% observed. The transported empirical estimate was 42.1%. Using Minnesota’s control risk instead gave an empirical prediction of 22.8%. The near match in the pooled sample did not carry over uniformly to individual countries. The model comparison uses the primary ALZ formulation with separate source-arm fits. All percentages in the forecast columns refer to the treated arm.

| Evaluation | Control observed | Treated observed | Original model | Model with local control | Empirical odds ratio with local control | Empirical risk difference with local control |
|---|---:|---:|---:|---:|---:|---:|
| Three-country | 36/76 | 35/79 (44.3%) | 48.9% | 44.1% | 42.1% | 42.0% |
| Minnesota | 14/53 | 11/54 (20.4%) | 48.9% | 24.3% | 22.8% | 21.4% |
| Australia | 20/26 | 13/26 (50.0%) | 48.9% | 73.4% | 71.8% | 70.5% |
| UK | 10/24 | 15/27 (55.6%) | 48.9% | 38.8% | 36.8% | 36.6% |
| US | 6/26 | 7/26 (26.9%) | 48.9% | 21.7% | 20.3% | 18.7% |

The primary model did not establish an advantage over both prespecified references in Three-country. Its paired Brier difference was −0.000499 (95% bound −0.005285 to 0.004106) against the empirical odds-ratio forecast and −0.002110 (95% bound −0.012796 to 0.008996) against the original model. Lower Brier loss is better. These bounds condition on the published forecasts and local controls. [Scored forecasts](external_scores.csv) · [Paired loss bounds](paired_brier.csv) · [Decision](decision.json)

The empirical model gives a 95% predictive interval of **20 to 48 events among 79** in Three-country. It propagates source and control-arm sampling uncertainty under a common odds ratio, plus variation in the treated count. Differences in the true treatment effect across settings would introduce additional uncertainty. The local comparator outcomes come from the evaluation trial itself. Planning before enrollment requires an independent baseline estimate from a comparable population. [Predictive intervals](empirical_intervals.csv) · [Alternative control sources and denominators](local_controls.csv)

## Reproduce

The input probabilities come from the twelve previously trained ParticleGAN 0.16.2 checkpoints using the shared ALZ `unified_v17` configuration. This experiment freezes new predictions without refitting the generators. It uses reported source-arm denominators for smoothing. Neither synthetic draws nor repeated reports add clinical participants. The target publications were available when the protocol was written. [Frozen protocol](PROTOCOL.md) · [Checkpoint-backed source predictions](../arm_transport/forecasts.csv) · [ALZ formulation](../patient_outcomes/formulation.json) · [ParticleGAN release](https://pypi.org/project/particlegan/0.16.2/)

From the repository root, the integrated replay reconstructs the source forecasts from weights before recomputing seven analysis outputs. For an isolated run with those source forecasts present, execute `calibrate.py freeze`, `calibrate.py score` and `clinical.py` in `research/local_risk`.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```
