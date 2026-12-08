# Who benefits from home occupational therapy in dementia?

With 115 places for 230 families held out of training, ParticleGAN estimated **2.4 more families per 100** would maintain daily function at 26 weeks if places went to its choices instead of by lottery (95% interval −4.5 to +9.1). Real-only logistic regression did slightly better. These data give no basis for requiring a favorable score before offering home therapy. For a family whose priority is a particular task, a separate randomized trial found that practising personally chosen goals improved performance ratings on those goals. [Held offer comparisons](contrasts.csv) · [GREAT trial](https://doi.org/10.1002/gps.5076)

![At 26 weeks, home therapy increased recorded follow-up. Its effect on maintaining daily function was uncertain. The estimated advantages of model allocation over four other allocation rules also spanned zero.](home.png)

## What happened to the families?

VALID enrolled 468 people with mild to moderate dementia living at home with family support across 15 English sites. It randomized 249 to 10 hours of occupational therapy over 10 weeks and 219 to usual local services, which could include occupational therapy. Five lacked a baseline functional score. For the other 463 we rescaled the mean of answered Bristol Activities of Daily Living Scale (BADLS) items to 0–60. A higher score means more help needed. Maintenance means the family carer reported the same or less dependence than at baseline. [Wenborn et al., trial](https://doi.org/10.1371/journal.pmed.1003433) · [UCL data and analysis plan, CC BY 4.0](https://doi.org/10.5522/04/13084151)

| 26-week observation | Home therapy (248) | Usual care (215) | Difference per 100 (95% interval) |
| --- | ---: | ---: | ---: |
| Functional assessment available | 206 | 158 | +9.6 (+1.7 to +17.5) |
| Maintained or improved function, documented | 71 | 58 | +1.7 (−6.1 to +9.6) |
| Improved by at least four points, documented | 17 | 18 | −1.5 (−6.2 to +3.4) |
| Maintained both function and leisure participation, documented | 43 | 35 | +1.1 (−5.7 to +7.8) |

Among assessed families, 34.5% maintained function with therapy and 36.7% with usual care. If even 17.3% of unassessed families in each arm maintained function, the crude full-cohort difference would change sign. This is a sensitivity calculation. Among people with measurable leisure and functional outcomes, 77 therapy recipients and 56 usual-care recipients maintained their reported leisure activity count while needing more help with daily tasks. These two outcomes matter separately. Activity counts depended on recall. The released records omit goal-by-goal attainment. [Counts by visit and baseline dependence](trial_counts.csv) · [Missing-outcome scenarios](missing_scenarios.csv) · [Paired outcomes](participation.csv)

Among pairs with follow-up, the rescaled BADLS worsened by 2.42 points with therapy and 2.23 under usual care. The difference was +0.19 points (95% interval −0.86 to +1.23). The difference using raw sums was +0.26, and among 182 pairs identifiable as answering all 20 items on both occasions it was −0.02. Zero totals do not identify how many items were answered. The published adjusted difference on raw BADLS was +0.35 (−0.81 to +1.51). At week 52 only 237 eligible pairs had a follow-up score. The trial curtailed later assessments for scheduling reasons. [Scale, carer competence and subgroup checks](trial_contrasts.csv) · [Trial report](https://doi.org/10.1371/journal.pmed.1003433)

## Did the model identify greater treatment benefit?

We split whole families before fitting. The generators learned separate distributions under therapy and usual care in 233 development families using baseline dependence, cognition, the interview on daily activities, and carer competence. The predictions and 115 offers were committed before the 230 reserved families' outcomes were opened. The published overall result was known. Among the families offered places by the model, 16/67 assigned therapy and 10/48 assigned usual care maintained function. Among those passed over, it was 18/57 and 21/58. Only one randomized outcome is observed per family. [Protocol](PROTOCOL.md) · [Frozen offers](https://github.com/difflabai/alz-perturb-gan/commit/b5d502b66a5e114ee19e321db1ba71d53206e592) · [Observed subgroup contrasts](subgroups.csv)

The model's advantage over logistic targeting was −0.9 per 100 (−5.9 to +3.7). The assigned-arm Brier error was 0.208 for ParticleGAN, 0.205 for logistic regression and 0.204 for a constant per arm. The model failed the five-per-100 threshold and the predictive-error criterion. A missing-outcome analysis allowed the model's difference versus lottery to range from −8.3 to +13.7 per 100. An unadjusted comparison estimated +8.2 additional assessments per 100, split between +4.4 documented maintenances and +3.8 documented worsenings. The observed outcomes provide little evidence for preferential access based on these four entry measures. [Prediction errors](errors.csv) · [Estimates for each rule](policy.csv) · [Follow-up decomposition](offer_followup.csv)

Intervals resample treated therapists and individual usual-care families and hold the offers fixed. The release omits center and randomization block, so we used the held allocation fraction and could not validate transfer to new services. Caregiver burden and the purpose of therapy also matter. In VALID, 729 of 920 goals set by treated families were achieved in full. Usual-care families did not set comparable goals. The investigators recorded 131 serious adverse events through week 26 and attributed none to the intervention or its absence. In GREAT, both arms rated tasks they chose at baseline, and goal-oriented cognitive rehabilitation improved the three-month rating by 1.58 points on a ten-point scale (95% CI 1.27–1.90). That is evidence for practicing a defined everyday activity, with general independence assessed separately. [VALID](https://doi.org/10.1371/journal.pmed.1003433) · [GREAT, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/)

## Reproduce

Install [requirements.txt](requirements.txt) in Python 3.11. The scripts check the source file digest, the current published ParticleGAN wheel against the installed code, and the ALZ Unified v17 formulation. Both reference settings and seeds, three checkpoints and fresh restored draws are included.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
study=research/valid_home
cache=/tmp/valid-home
python -B "$study/fit.py" "$cache" --jobs 8
python -B "$study/predict.py" "$cache"
python -B "$study/evaluate.py" "$cache"
python -B "$study/followup.py" "$cache"
python -B "$study/plot.py" "$cache/home.png"
cmp "$cache/home.png" "$study/home.png"
```
