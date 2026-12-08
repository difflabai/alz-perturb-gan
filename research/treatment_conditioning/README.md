# Does the ALZ model learn a difference between treatments?

**The shared ALZ network missed a known treatment difference large enough to move both outcomes by two standard deviations.** Training separate networks for the two arms recovered the difference on the same records, with the same ParticleGAN release and recipe. The shared network had already lost the signal before we thresholded the generated scores. Use the matched positive and sham controls when interpreting a flat treatment forecast. [Frozen protocol](PROTOCOL.md) · [Control results](control_criteria.csv)

![Recovery of the imposed treatment difference and the number of participants who would have reduced follow-up](treatment_conditioning.png)

## What did the controlled fits distinguish?

The template comprised the 14 complete people in one training fold of the randomized THC–CBD trial. We duplicated each early MMSE and pair of later scores, then introduced an exactly known arm difference in the late coordinates. The imposed 2 SD separation corresponds to 20.44 ADAS-Cog change points and 7.83 caregiver DSRS change points. The deliberately constructed values are a software test. With both outcomes thresholded at maintenance, 1/14 and 9/14 template records met the criteria in the respective positive-control arms. In the sham, both copies were identical. [Construction and training](fit.py)

| Model | ADAS-Cog contrast, template SD | DSRS contrast, template SD | Largest absolute sham contrast on either late measure |
| --- | ---: | ---: | ---: |
| Known control | 2.00 | 2.00 | 0 |
| Shared, 3,000 updates | −0.00012 to +0.00005 | −0.00009 to −0.00004 | <0.0001 |
| Separate, 3,000 per arm | 1.92 to 2.02 | 1.98 to 2.05 | 0 |
| Separate, 1,500 per arm | 1.85 to 1.96 | 1.87 to 1.93 | 0 |

Ranges span the two prescribed seeds, 22 and 251. At 1,500 updates per separate arm, both designs have consumed 3,000 training updates in total. Separate networks have more parameters and fewer observations per network. At 3,000 updates, the shared positive-control forecasts put joint maintenance at about 44% in both arms for one seed and 36% in both for the other. The separate networks gave 6% versus 70% and 6% versus 74%. Recovery of a continuous mean difference and accurate calibration of an event probability are distinct tests. [All checkpoints, both settings and empirical reference](arm_contrasts.csv)

We restored each final shared generator, critic and prior, held the input noise fixed, and captured the first layer's inputs under both assignments. The one-hot label changed in both networks. Every other input coordinate matched. All 4,096 outputs per arm reproduced the saved draws exactly. On the positive control the critic's score on the same real rows shifted by about 2 logit units when the label changed. The generator's average shifts for the two late outcomes were each less than 0.0003 of their generated SD. The loss of treatment separation occurs in the fitted shared generator in this implementation. Identifying which optimizer, loss or architectural choice caused it requires a further controlled change. [Weight and input trace](trace.py) · [Recorded sensitivities](label_trace.csv)

## What happened in the randomized trial?

**Keep the week-26 visit for everyone.** Separate arm models flagged eight of 25 assessed participants for less follow-up. Four of those eight actually maintained both cognition and caregiver-rated function. The shared model had flagged four and missed two maintainers. Each method also flagged one person whose week-26 outcomes were missing. The clinical data supplied 14, 17 and 17 complete training records across the three folds. Splitting these small samples by arm made a treatment difference easier to express and gave worse predictions for new people. [Individual decisions](clinical_decisions.csv) · [Qualification criteria](clinical_criteria.csv)

| Forecast in the assigned arm | Held-out Brier error ↓ | Flagged among 25 assessed | Maintained both among flagged |
| --- | ---: | ---: | ---: |
| Pooled frequency in training people | 0.223 | 0 | 0 |
| Training frequency within the same arm | 0.240 | 0 | 0 |
| Shared ParticleGAN | 0.233 | 4 | 2 |
| Shared with training-arm mean correction | 0.262 | 7 | 3 |
| Separate arm ParticleGANs | 0.357 | 8 | 4 |

At a given observed early MMSE, the shared model's two arm forecasts were identical for 21/28 people and differed by at most 0.34 percentage points. Separate models had a median absolute gap of 37.4 points and a maximum of 81.8 points. The mean Brier error was 0.124 higher than the shared model (paired participant bootstrap 95% interval +0.026 to +0.231) and 0.134 higher than pooled frequency (+0.008 to +0.274). The bootstrap holds the trained forecasts fixed and does not measure between-trial uncertainty. The two seeds separately flagged three or four actual maintainers, and every matched primary/challenger pair produced identical stored arrays. Neither adjustment met the criteria for advancing an abbreviated follow-up rule. [Clinical scores by seed and checkpoint](clinical_scores.csv) · [Paired differences](clinical_comparisons.csv)

The original randomized trial had 29 enrollees, 28 in the public follow-up workbook and 25 with both week-26 outcomes. The daily oral extract contained 0.350 mg THC and 0.245 mg CBD. Four of 13 evaluable treated participants and four of 12 placebo participants maintained both ADAS-Cog and caregiver-rated DSRS. Eight of 14 on extract and four of 14 on placebo reported drowsiness. The comparison here uses week-12 MMSE measured after assignment, so its clinical use is to inform trial follow-up. Participant-specific treatment effects remain unidentified. [Original trial](https://doi.org/10.1177/13872877251389608) · [Public participant source](https://data.mendeley.com/datasets/j5xdt8fd3s/4) · [Clinical outcomes and harms](../cannabinoid_cognitive_function/README.md)

## Reproduction

Run from this directory in the parent's pinned training environment. Each training command checks the ALZ formulation hash, current PyPI version, published wheel and installed sources. The study reuses 12 archived shared clinical fits and adds 48 new 3,000-update fits. Twenty-four test the positive and sham controls and twenty-four fit the two clinical arms in the three folds. Every clinical forecast excludes the corresponding participant from preprocessing and fitting. The two settings and two seeds assess model behavior on the same 28 people. Each saved archive contains network and prior states, scaling, a training-source hash and draws at four checkpoints. [Exact ALZ settings](../replication_priorities/inputs/formulation.json) · [Parent trial and folds](../cannabinoid_cognitive_function/README.md)

```bash
for setting in primary challenger; do
  for seed in 22 251; do
    for control in positive sham; do
      for condition in shared 0 1; do
        python -B fit.py "$control" 0 "$condition" "$setting" "$seed"
      done
    done
    for fold in 0 1 2; do
      for arm in 0 1; do
        python -B fit.py clinical "$fold" "$arm" "$setting" "$seed"
      done
    done
  done
done
python -B trace.py
python -B forecast.py
python -B score.py
python -B figure.py
```
