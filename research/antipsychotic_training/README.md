# Antipsychotic use, agitation and daily function after care-home staff training

Care-home staff training improved average quality of life and agitation in WHELD. Among residents already taking an antipsychotic, the public records show little difference between arms in being off medication nine months later with agitation stable or improved. This occurred in **7 of 69** residents assigned to staff training and **8 of 72** assigned to usual care. The difference was −1.0 per 100 baseline users (approximate 95% interval −9.3 to +8.8). Only five of the 15 cases also had corroborating medication histories. These data give little basis for using a baseline prediction to select residents for discontinuation. [Randomized trial](https://doi.org/10.1371/journal.pmed.1002500) · [Primary analysis plan](PROTOCOL.md) · [Randomized comparisons](randomized_comparisons.csv)

## What changed for individual residents?

WHELD assigned care homes to staff training in person-centred activities, social interaction and medication review, or to usual care. Individual residents’ clinicians decided whether to change prescriptions. The analysis includes people with dementia living in UK nursing homes. The trial enrolled several dementia types. This subgroup has no public Alzheimer-specific diagnosis, drug name, taper schedule, administration dates or reason for changing medication. [Public participant data and dictionary](https://doi.org/10.5061/dryad.75373)

| Nine-month finding among residents on an antipsychotic at entry | Staff training | Usual care |
| --- | ---: | ---: |
| Baseline users | 69 | 72 |
| Follow-up medication status recorded | 51 | 51 |
| Still on an antipsychotic | 41 | 38 |
| Off an antipsychotic | 10 | 13 |
| Off and agitation stable or improved | 7 | 8 |
| Also corroborated by the follow-up medication history | 2 | 3 |
| Off and stable on both agitation and delusions/hallucinations | 5 | 5 |
| Off and stable on both agitation and functional stage | 4 | 6 |
| Recorded death without follow-up | 14 | 11 |

Among the 23 people off medication at the second visit, eight had worse agitation. Of the 15 with stable or improved agitation, five had worse delusions or hallucinations. Four of 14 with paired functional stages worsened. Five began at the most severe stage, where the scale cannot record further decline. Of the nine with paired stages and room to worsen, four declined. These are observations in the same residents. Their medication changes were not randomized. The archive cannot establish when symptoms changed relative to stopping. [Paired outcomes](observed_transitions.csv) · [Symptom, history and functional-stage checks](confirmation.csv)

At entry, every exposed resident had an explicit prescription on the assessment day. At the second visit, 14 of the 23 apparent discontinuations were coded as having had **no antipsychotic in the preceding 12 months**, despite the planned nine-month interval. Ten of the 15 apparent stable discontinuations had this conflict. The five corroborated cases both recorded use in the prior year and explicitly recorded no prescription that day. The source has no individual assessment dates to resolve the discrepancy. Both reporting fields may have originated from the same record. Applying the stricter definition gave a training-minus-usual-care difference of −1.3 per 100 (−7.5 to +4.6). Historical medication administration records would distinguish sustained discontinuation, a temporary interruption and a coding discrepancy. [Medication coding audit](medication_coding.csv) · [Corroborated comparisons](confirmed_contrasts.csv)

Medication status at follow-up was missing for 39 baseline users. Counting known continued use, increased agitation or death without follow-up as incompatible with a documented success left 15 whose missing information could change the result. Extreme assignments in those 15 give a difference from −14.9 to +6.3 per 100 across all baseline users. Among baseline nonusers with follow-up status, 8/215 in training homes and 7/259 in usual-care homes were on an antipsychotic later. There were another 22 residents with unknown entry status. The public file identifies 69 versus 72 baseline current users, while the journal’s Table 1 lists 75 versus 78. At nine months the journal reports a whole-trial relative risk for antipsychotic use of 1.06 (95% CI 0.62 to 1.82). This differs from our joint outcome in baseline users. [Bounds](missing_bounds.csv) · [Trial results](https://doi.org/10.1371/journal.pmed.1002500)

## Can a baseline forecast help select people for a supervised review study?

The 141 baseline users came from 60 home ID groups. Three nonoverlapping ID blocks contained 52, 56 and 33 residents. We held out whole blocks and fitted on residents in the other two blocks using entry agitation, delusions and hallucinations, functional stage and care assignment. No resident or home contributed to both sides of a split. We froze predictions for the reserved block of 33 before using its outcomes in any fit. An earlier analysis of these data had examined marginal stopping and agitation rates. This is retrospective validation on a public file. [Original held-block forecasts](https://github.com/difflabai/alz-perturb-gan/commit/bf3f096) · [Cross-fitted forecasts for the other blocks](https://github.com/difflabai/alz-perturb-gan/commit/5d772fe)

The original ParticleGAN assigned **zero probability to all 141 residents**. With one documented success among the 33 reserved residents, predicting zero gave a smaller error than the simple comparators. Every resident received the same rank. Across all blocks the Brier error was 0.1064 for ParticleGAN, 0.0987 for the training rate by care arm, and 0.1038 for logistic regression. Lower is better. When 46 research places were available, the original model matched the lottery exactly at 4.88 of 15 recorded successes reached, averaging over ties. The model failed the prespecified accuracy and selection requirements. [Held-home scores](held_scores.csv) · [Fresh-draw replay](redraw.csv)

The exploratory refit gave success and failure the same weight during training, then corrected the resulting odds for each training set’s observed event rate. This restored variation, but the model often became overconfident. In the block of 56 residents it predicted 54.9% success on average and observed 10.7%. Across all blocks, its Brier error rose to 0.251 compared with 0.097 for pooled training prevalence. Its 46 study places reached three of 15 recorded successes, and **none of the five** whose histories corroborated earlier use. The lottery would reach 4.88 and 1.63 respectively on average. This refit was specified after seeing the original results and tested on the same homes. Further tuning against these records would select on an uncertain label. [Exploratory refit plan](BALANCED.md) · [Forecast calibration](calibration.csv) · [Model comparisons](balanced_scores.csv) · [History-checked selections](history_checked_selections.csv)

![Paired medication and agitation outcomes alongside study selection yields across held homes.](medication_outcomes.png)

The intervals resample home ID groups within trial arm and participant ID block. Prefixes identify 67 groups in the public file compared with 69 homes in the article. The intervals condition on the fitted models and approximate the trial’s dynamic randomization. Giving equal weight to homes with baseline users changed the primary difference to +0.5 per 100 (−11.1 to +11.7). A three-point allowance for agitation worsening made little difference. A prospective test needs dated prescriptions and administrations, the reason for prescribing, prior response, and repeated measurements of target symptoms and daily function. [Sensitivity comparisons](randomized_comparisons.csv) · [Functional follow-up plan](FUNCTION.md)

## What treatment evidence changes the decision?

In an earlier 16-home factorial trial, a structured medication review reduced antipsychotic use (odds ratio 0.17, 95% CI 0.05 to 0.60). The combination with social interaction avoided the worsening of neuropsychiatric symptoms seen with review alone. In another trial restricted to people with Alzheimer's disease whose psychosis or agitation had responded to risperidone, relapse within 16 weeks occurred in 24/40 randomized to stop versus 23/70 assigned to continue. Prior treatment response and the support available during a change matter. NICE calls for reassessing ongoing need at least every six weeks. The nine-month endpoint here measures follow-up and provides no basis for delaying clinical review. [Factorial care-home trial](https://doi.org/10.1176/appi.ajp.2015.15010130) · [Risperidone withdrawal trial](https://doi.org/10.1056/NEJMoa1114058) · [NICE recommendations 1.7.5–1.7.9](https://www.nice.org.uk/guidance/ng97/chapter/recommendations)

## Reproduce

Use Python 3.11 and the [research dependencies](requirements.txt). The training command compares the installed package with the current PyPI wheel and checks the ALZ Unified v17 settings against their recorded hash. This experiment used ParticleGAN 0.16.2. Each method used two named settings, two seeds and 3,000 updates per fit. The two settings produced identical archived arrays at matching seeds in this implementation, giving 12 distinct fits among 24 archives. Restoring weights reproduced the forecasts. Fresh noise reassigned the equivalent of half a place in one block under the balanced primary model. [Fresh balanced draws](balanced_redraw.csv) Rows repeated for class balancing retain their original resident ID. Run from this directory to verify the committed results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
medication_cache=/tmp/wheld-medication
for block in 3 1 2; do
  python -B fit_medication.py "$medication_cache" --block "$block" --jobs 4
  python -B predict_medication.py "$medication_cache" --block "$block"
  python -B fit_medication.py "$medication_cache" --block "$block" --jobs 4 --balanced
  python -B predict_medication.py "$medication_cache" --block "$block" --balanced
done
python -B replay.py "$medication_cache"
python -B replay.py "$medication_cache" --balanced
python -B evaluate.py "$medication_cache"
python -B confirmation.py "$medication_cache"
python -B diagnostics.py "$medication_cache"
python -B figure.py
```
