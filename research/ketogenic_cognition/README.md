# What do ketone diaries tell us about cognition and daily function in Alzheimer’s disease?

Seven of ten KDRAFT participants who completed three months on a ketogenic diet improved by at least four ADAS-Cog points. Six of those seven returned one month after stopping. **One of the six still had a four-point improvement from the original baseline.** Frequent urine ketones missed two on-diet improvers, and the participant-level model was less accurate than the training-group mean. In a separate randomized crossover trial, the clearest benefit was preservation of daily function over 12 weeks. A replication has reason to measure that outcome directly, together with cognition after the intervention and the work required of partners. [KDRAFT](https://doi.org/10.1016/j.trci.2017.11.002) · [Randomized crossover trial](https://doi.org/10.1186/s13195-021-00783-x)

![Recorded ketone days and cognitive gain in ten completers. Among seven on-diet responders, one retained the gain after stopping, five fell below the threshold and one was unmeasured.](ketones_and_cognition.png)

## Individual responses in KDRAFT

The Kansas study tested a very-high-fat, medium-chain triglyceride (MCT)-supplemented diet in 15 people with Alzheimer’s disease. Five withdrew in weeks 2–5, all citing caregiver burden. These included all four participants with moderate dementia and one of seven with very mild dementia. Five completers reported diarrhea. Seven of the original 15 both completed the diet and had a documented four-point gain. The study had no usual-diet control. [All 15 dispositions](disposition.csv) · [Original Table 1 and methods](https://doi.org/10.1016/j.trci.2017.11.002)

We linked the ten completers by the subject IDs printed under two figures. They recorded urine acetoacetate daily. The authors counted unrecorded days as negative. Of six participants with at least trace ketones on half the days, five had a four-point improvement. Two of the four below the diary cutoff also improved that much. Two people with positive diaries on about 94–95% of days had markedly different changes. One improved by eight points and the other declined by six. The latter stopped a cholinesterase inhibitor during the study. Excluding that participant leaves five of five above the cutoff and two of four below it with a four-point gain. This observation cannot separate diet, medication and other changes. [Paired measurements](paired.csv) · [Thresholds and medication sensitivity](diary_gates.csv)

ADAS-Cog scores averaged 25.5 at entry, 21.4 on diet and 25.3 at washout (ten, ten and nine assessed, respectively, with lower scores indicating better cognition). Participant 01 improved by eight points on diet but missed washout. Thus between one and two of all seven on-diet responders could have retained a four-point gain. One other person first reached that threshold after stopping. Two trajectories merge at the same three-month score, so either participant 06 or 13 retained the gain. Both possible linkages give the same counts at three, four and five points. We recovered the same line segments from both figure renderings and verified the visit means and standard deviations for all completers and for those following the medication protocol. The four-point threshold is illustrative. The washout observation cannot establish an effect of stopping. [Both admissible trajectories](trajectories.csv) · [Persistence counts](persistence.csv) · [Visit checks against Table 3](visit_checks.csv)

## Could the diary predict cognitive change?

Each of five folds excluded two entire people. ParticleGAN learned the joint distribution of diary percentage and observed ADAS-Cog improvement from the other eight. The held person's diary was the only input used to forecast their change. The percentage covers the same three months as the outcome. This tests a monitoring shortcut. A pretreatment decision would need different information. The plots were visible before the protocol, and the individual forecasts were committed before comparative scoring. [Protocol](PROTOCOL.md) · [Frozen forecasts and weights](https://github.com/difflabai/alz-perturb-gan/commit/e88e493b5ad764c1d8674471436b2ada6bf37951)

| Predictor | Mean absolute error, ADAS-Cog points | Brier error for a ≥4-point gain |
| --- | ---: | ---: |
| Training mean and response rate | 3.75 | 0.244 |
| Ridge regression with training residuals | 3.88 | 0.333 |
| Three nearest measured diaries | 4.70 | 0.289 |
| ParticleGAN, prespecified final checkpoint | 4.22 | 0.325 |

The final model exceeded the training-mean point error by 0.47 points (paired bootstrap 95% interval −0.08 to +1.11 at fixed forecasts). At 750 updates its mean absolute error was 3.60, but its probability error was 0.355. No checkpoint met the required one-point improvement. The small study offers no support for replacing cognitive assessments with a diary forecast. [Scores](scores.csv) · [Paired uncertainty](paired_scores.csv)

## Did the randomized diet improve everyday function?

The New Zealand study randomized 26 people with probable Alzheimer’s disease to diet order. Everyone was offered both a **modified ketogenic diet** and their usual diet with low-fat guidance for 12 weeks each, with ten weeks between diets. This was a different regimen from the MCT-supplemented Kansas pilot. Relative to the usual-diet period, the ketogenic period averaged **3.13 points better on ADCS-ADL**. Daily function was nearly unchanged on the ketogenic diet (+0.13) and fell on usual diet (−3.00). The effect describes a mean difference in change. It does not give the fraction of individuals who preserved a particular activity. [Randomized outcomes, Tables 2–4](https://doi.org/10.1186/s13195-021-00783-x) · [Reconstructed comparisons](randomized.csv)

| Outcome (higher is better) | First period, ketogenic minus usual | Second period, ketogenic minus usual | Reported paired difference across periods |
| --- | ---: | ---: | ---: |
| Daily function, ADCS-ADL | +4.68 | +1.58 | +3.13 |
| Cognition, ACE-III | +5.22 | −0.98 | +2.12 |
| Quality of life, QOL-AD | +4.01 | +2.72 | +3.37 |

The daily-function direction held in the first period alone (+4.68, approximate 95% interval +1.33 to +8.03) and within each treatment order (+1.76 for ketogenic first and +4.50 for usual first). For cognition, the within-sequence differences were +5.37 and −1.13. The overall paired ACE-III difference had an approximate interval of −1.39 to +5.63. These intervals use the published rounded means and SDs and condition on the investigators’ regression imputations. Partners and patients knew what they were eating. Long-term daily function after the diet ended was not established. [Sequence comparisons and calculations](randomized.csv)

All 26 completed usual diet and 21 completed the ketogenic diet. Four declined dietary changes and one withdrew after excess coconut oil and diarrhea. Only 13 patients and 14 partners intended to continue the diet. The diet produced 2.62 kg more mean weight loss and a 0.38 mmol/L greater mean LDL increase than usual diet. These trade-offs matter when people are already losing weight or depend on someone else for meals. With the five week-12 ketogenic withdrawal scores imputed, a hypothetical downward shift averaging 5.88 ADCS-ADL points across those five scores would reduce the reported advantage to the investigators' two-point threshold. A shift of 16.28 would bring it to zero. The missing scores are unknown. A larger randomized trial with supported meal preparation, direct functional follow-up even after withdrawal and recorded partner burden could test whether the advantage lasts. [Withdrawal flow and adverse effects](https://doi.org/10.1186/s13195-021-00783-x) · [Imputation sensitivity](missing_function.csv)

## Reproduce

Use the [Python dependencies](requirements.txt) and Poppler's `pdfimages`. From this directory each command compares its results with the committed output by default.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cache_dir=/tmp/alz-diet
python -B diet.py "$cache_dir"
python -B trajectories.py "$cache_dir"
python -B pilot_check.py "$cache_dir"
python -B fit_diet.py "$cache_dir" --jobs 4
python -B predict.py "$cache_dir"
python -B predict.py "$cache_dir" --replay
python -B evaluate.py "$cache_dir"
python -B crossover.py "$cache_dir"
python -B figure.py
```

All 20 fits used ParticleGAN 0.16.2, verified against PyPI, with the identical ALZ Unified v17 specification. Each held-person split used two seeds and both reference settings. The reader checks source hashes. The two image renderings agreed on every three-month cognitive change; diary fractions differed by less than 0.25 percentage points. A second download and refit reproduced every saved array in all 20 archives. Both reference settings gave identical arrays at each matched fold and seed. Restoring the generators reproduced the original draws. New noise changed the primary cognitive predictions by a mean of 0.015 points. [Reference formulation](../replication_priorities/inputs/formulation.json) · [Fresh predictions](fresh.csv)
