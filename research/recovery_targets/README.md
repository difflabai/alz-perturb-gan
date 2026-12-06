# How often does cognition improve while daily function is preserved on rivastigmine?

The randomized IDEAL trial provides a treatment comparison for people with mild-to-moderate Alzheimer’s dementia. At 24 weeks, the 9.5 mg/24 h patch produced about seven additional responders per 100 compared with placebo on two different definitions. The published three-domain definition required at least four points of ADAS-cog improvement and no worsening on either clinician-rated global status or activities of daily living. The open-label Korean study recorded daily function and specific skin symptoms for the same people, which lets us examine what those measures mean in combination. [IDEAL randomized trial](https://doi.org/10.1002/gps.1788) · [EMA, Tables 2 and 3](https://www.ema.europa.eu/en/documents/product-information/exelon-epar-product-information_en.pdf#page=42) · [Park cohort](https://doi.org/10.1371/journal.pone.0182123)

| IDEAL outcome at 24 weeks | 9.5 mg/24 h patch | Capsules up to 6 mg twice daily | Placebo |
| --- | ---: | ---: | ---: |
| Four-point cognitive improvement, last observation carried forward | 68/248 (27.4%) | 72/253 (28.5%) | 56/281 (19.9%) |
| Four-point improvement among those observed at week 24 | 58/209 (27.8%) | 64/214 (29.9%) | 48/243 (19.8%) |
| Cognitive improvement with preserved global status and daily function | 17.4% | 19.0% | 10.5% |

The patch–placebo difference for the cognitive criterion was 7.5 percentage points (unadjusted 95% CI 0.3 to 14.7), and 6.8 points in the analysis that also retrieved dropouts. For the three-domain response the difference was 6.9 points from the rounded percentages. The EMA table lists analysis populations of 251, 256 and 282. We use the published percentages directly because the table does not give responder counts. The patch and capsules differed by −1.0 points for cognition alone (95% CI −8.9 to +6.8). In the randomized safety comparison, nausea occurred in 7.2% on the patch versus 23.1% on capsules and vomiting in 6.2% versus 17.0%. These data support discussing route and tolerability when symptomatic treatment is being considered. [Sponsor, p. 13](https://www.novctrd.com/ctrdweb/trialresult/trialresults/pdf?trialResultId=2255#page=13) · [Randomized comparisons](randomized.csv) · [IDEAL tolerability](https://pubmed.ncbi.nlm.nih.gov/17380489/)

## Daily function and skin symptoms in the same person

In Korea, 47/198 assessed patch recipients gained at least four ADAS-cog points. Of those, 30 also maintained or improved ADCS-ADL and 24 had neither itch nor rash recorded. That last outcome occurred in 19/136 with minimal white matter hyperintensities and 5/62 with moderate changes. It records two specific symptoms, and earlier values could be carried forward in the efficacy analysis. The 102 excluded enrollees widen the possible proportion meeting all three criteria to 8%–42% of the original 300. A patient can miss a four-point improvement and still decline more slowly than they would without treatment. The Korean study had no untreated arm and used a different third criterion from IDEAL. Clinical benefit for an individual and treatment selection by MRI severity remain undetermined. [Within-person outcomes](recovery.csv) · [Park study and safety data](https://doi.org/10.1371/journal.pone.0182123)

## Does the previous risk score help with follow-up?

In the original 99 validation participants, 87 missed at least one criterion. With 33 slots, ParticleGAN identified 32 of the 87, logistic regression 31 and the prevalence-only ranking 29. The two models shared 22 picks. Eleven of the 11 picked only by ParticleGAN missed the goal, as did ten of the 11 picked only by logistic regression. This one-person difference gives little basis for choosing a model. The high shortfall rate also means most people missing the goal were outside either priority list. Follow-up effectiveness was never randomized. [Frozen selection](../activity_outcomes/forecasts.csv) · [Capture at fixed capacity](priority.csv) · [Who changed lists](priority_overlap.csv)

## Reproduction

The analysis uses the previously frozen baseline scores without refitting. Those fits use the ALZ Unified v17 trainer and ParticleGAN 0.16.2. The analysis checks the original score file’s SHA-256, validation membership, and one-third capacity. Comparisons cover ParticleGAN, logistic regression, an empirical kernel and a prevalence-only ranking. The prior protocol concerned a different outcome, so this extension tests selection and does not interpret those probabilities as estimates of the new endpoint. [Endpoint extension](PROTOCOL.md) · [Original forecasts and fits](../activity_outcomes/README.md) · [ALZ formulation](../patient_outcomes/formulation.json)

From the repository root in the pinned study environment, run the following commands.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt openpyxl==3.1.5
python -B research/verify_formulation.py --check-pypi
python -B research/recovery_targets/evaluate.py
python -B research/replay_treatment.py
```
