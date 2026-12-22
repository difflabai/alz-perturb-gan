# How we tested daily function from thinking scores

[Patient summary](MATCHED_EVIDENCE.md) · [Plan](MATCHED_EVIDENCE_PLAN.md) · [Inputs](same_question/inputs.csv) · [Outcomes](same_question/endpoints.csv) · [Harms](same_question/events.csv)

**Retrospective, 22 December 2026.** We selected this drug after seeing earlier results. We recorded the [design](https://github.com/difflabai/alz-perturb-gan/commit/a023e3b6fa4e38cd3298608e2d32c6ac910aa4d9), [training code](https://github.com/difflabai/alz-perturb-gan/commit/e574a9c9f5f6d4fce691429e32ae403360e58324) and [forecasts](https://github.com/difflabai/alz-perturb-gan/commit/f35e1875b2e1d75c509c90d663d27d998a06bd78) before automated scoring. The outcomes were public and known to us. The comparisons measure errors on a selected drug. They cannot estimate the chance of discovering an effective treatment.

## What did we count?

The main comparison is **galantamine 24 mg per day versus placebo** in mild to moderate Alzheimer’s dementia. We required a thinking assessment and a caregiver rating of daily tasks at about six months. This is a narrow check on an existing medicine selected in our earlier search. The Disability Assessment for Dementia (DAD) runs from 0 to 100. Higher scores are better.

| Trial | Thinking benefit | Thinking group sizes | DAD group sizes | DAD benefit | ParticleGAN | Nearby trials |
| --- | ---: | --- | --- | ---: | ---: | ---: |
| [GAL-USA-1](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/21-169_Reminyl_medr_P8.pdf#page=10) | 3.60 | 131 vs 157 | 139 vs 164 | −0.50 | −0.49 | −0.51 |
| [GAL-INT-1](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/21-169_Reminyl_medr_P8.pdf#page=12) | 3.10 | 156 vs 171 | 159 vs 177 | +2.50 | −0.63 | −0.32 |
| [GAL-JPN-5](https://clinicaltrials.gov/study/NCT00814801?tab=results) | 2.59 | 192 vs 191 | 192 vs 191 | +0.50 | −0.15 | +0.30 |

The first two studies used adjusted differences among observed cases at month six. We estimated 95% intervals on DAD from standard errors of 1.75 and 1.70. The review tables give p = 0.943 and 0.270 under the reported analyses. Those p-values need not match a normal approximation from a printed estimate and standard error. For Japan we used the reported adjusted week 24 differences and interval as specified in our [pre-fit correction](MATCHED_EVIDENCE_PLAN.md). Separate counts for the two outcomes preclude treating these as paired individual scores.

**How does this fit other research?** [Cochrane analysis 13.2](https://pmc.ncbi.nlm.nih.gov/articles/PMC11536474/) found +2.12 points (0.75 to 3.49) in 1,275 people across three studies at maintenance doses of 16 to 24 mg per day. The review used intention-to-treat results, different selection criteria and overlapping evidence. Three rows here do not add three independent replications of that review. A change in a group mean cannot be translated directly into time living independently.

## Harms and missing outcomes

| Study | Stopped for an adverse event | Extra per 100 (95% interval) | What stopped? |
| --- | --- | ---: | --- |
| [US](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/21-169_Reminyl_medr_P7.pdf#page=29) | 49/212 vs 16/213 | +15.60 (+8.85 to +22.35) | Study treatment |
| [International](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2001/21-169_Reminyl_medr_P8.pdf#page=1) | 31/220 vs 19/215 | +5.25 (−0.79 to +11.32) | Study treatment |
| [Japan, 24 mg](https://clinicaltrials.gov/study/NCT00814801?tab=results) | 19/194 vs 15/194 | +2.06 (−3.70 to +7.88) | Trial participation |

In the US study 68 vs 41 people stopped treatment for any reason, compared with 44 vs 29 internationally. Those studies escalated quickly compared with [current UK product information](https://www.medicines.org.uk/emc/product/10499/smpc). The results among people with observed scores may favor those who tolerated treatment. Japan reported nausea in 32/194 vs 11/194, +10.82 per 100 (4.63 to 17.19). The [review](https://www.cochrane.org/evidence/CD001747_does-galantamine-help-people-dementia-due-alzheimers-disease-and-people-mild-cognitive-impairment) also found more nausea and withdrawals. We lack joint data on treatment continuation, side effects and function.

## Would a different dose, time or analysis help?

* In [Japan](https://clinicaltrials.gov/study/NCT00814801?tab=results) the 16 mg group shared the same placebo arm. It gained 1.49 thinking points and 1.80 DAD points (−0.20 to 3.70) versus placebo. The forecast was 0.68. These intervals leave open both the benefit and which dose did better.
* At two years in a [flexible-dose trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/), scores declined in both groups. DAD favored galantamine by 2.65 in the [registry](https://clinicaltrials.gov/study/NCT00679627?tab=results). The 95% interval was 1.01 to 4.29 using separate arm standard deviations and 906 per arm. The [published figure](DAD.md) gives 0.93 to 4.37 from different analysis counts. Earlier scores were carried forward and the study closed early. Its MMSE thinking advantage was 0.73 out of 30. The model forecast 0.63 DAD points. We kept this different follow-up separate.
* We checked rounded arm values for Japan and unadjusted US and international differences. The US estimate changed from −0.50 to −0.10 and the forecast from −0.49 to +0.11. Japan at 24 mg changed to +0.60 with a forecast of −0.12. See [other inputs](same_question/extra.csv). Replacing an adjusted outcome after scoring could change an apparent directional match.
* We rescaled the thinking difference to points per 100, reversing ADAS-Cog (70 points) and retaining the MMSE direction. Training uses the ADCS daily activities scale normalized to 100. The test uses DAD. A common range does not make these instruments interchangeable. The [earlier DAD analysis](DAD.md) reused this training panel. All 54 [replays](same_question/replay.csv) matched the old draw hashes with forecast differences below 0.000000000001. They add no independent evidence.

## How well did ParticleGAN predict the size of the benefit?

We excluded galantamine and rivastigmine, both absent from the training panel. The [main training data](same_question/training.csv) cover 41 trials of 32 drugs. Each drug had equal weight, divided between its trials. The outcome of the treatment being tested was held out. Each test trial had one vote. Every main test input lay inside the range of magnitudes in training.

| Method | Average absolute error in DAD points, lower is better |
| --- | ---: |
| **ParticleGAN, main estimate** | 1.26 |
| Line through zero on real trials | 1.21 |
| Average of similar real trials | 1.01 |
| Assume no effect | 1.17 |
| ParticleGAN with unrelated inputs and outcomes | 1.13 |
| ParticleGAN without added training noise | 1.25 |
| ParticleGAN on the first half of training medicines | 1.03 |

At 750, 1,500 and 3,000 steps the main errors were 1.33, 1.22 and 1.26. The two final seeds scored 1.25 and 1.31. Neither beat the best simple method. Leaving out each main trial in turn never gave the main model the lead over all the controls. Copying the rescaled thinking difference missed by 3.59. With half the treatments, the nearby estimate missed by 1.10. The main model got one of three pairwise orderings right. The nearby estimate got two. Even the deliberately broken training pairs beat the main model on absolute error here. There is no basis to credit the model with learning a useful link.

The half-size run is a sensitivity check on one fixed subset of the same trials. The small number of trials and a single selected drug make comparisons of tuning choices unstable. The calculations do not pool participants, adjust for all the questions tried or convert a screening threshold into a clinical recommendation.

## Reproduce the estimates

1. [Assemble the contrasts](matched_evidence_trial.py). We transcribed the linked evidence into separate endpoint and safety files. Where possible we calculated an unadjusted difference between independent proportions with a 95% Newcombe interval using Wilson limits without continuity correction. Each source’s adjusted analysis stays separate. We retain the original follow-up and event definitions. Figures are rounded for reading.
2. [Fit and freeze](matched_evidence_fit.py). The [ALZ unified_v17 settings](../formulation.active.json) run on [ParticleGAN 0.19.1](RELEASE.md). Standardize within training data, reversing both signs together to enforce symmetry. This adds no trials. The main model learns a joint distribution of input and outcome from batches with independent Gaussian noise of 0.1 on both standardized coordinates and a variance correction. The broken-pair control samples outcomes independently. The plain fit omits this smoothing. We kept [all runs](same_question/runs.csv), including both seeds (22 and 251). All 8 reached 3,000 steps.
3. [Predict](outside_fit.py) on 4,096 draws per checkpoint per seed with inference noise 0.25. Weight outcomes by proximity to the query using a Gaussian with width 0.5 in standardized units. Subtract the estimate after reversing the query sign and halve the difference. Average the final two seed estimates. Use the same sign convention for real-study controls. This clinical model uses trial summaries alone. The [earlier shortlist](PREFERENCES.md) used separate molecular evidence.
4. [Check](matched_evidence_eval.py) the [locked forecasts](same_question/forecasts.json), [every error](same_question/errors.csv), [scores](same_question/summary.csv) and [omitted-trial checks](same_question/comparisons.csv). The stored generators and priors reproduce the recorded draw hashes.

Use Python 3.11 in the [release environment](../requirements.txt) from this directory. Set `WHEEL` to the published wheel for 0.19.1. The following replay uses the committed inputs without fetching trial records.

```bash
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=..:../trial_effects
python -B matched_evidence_fit.py --wheel "$WHEEL"
python -B matched_evidence_trial.py --check
python -B matched_evidence_eval.py --check
python -B -m unittest test_matched_evidence
```

For a fresh fit, run the following in the same environment. It trains outside the repository and compares against the committed forecasts.

```bash
MODELS="$(mktemp -d)"
python -B matched_evidence_fit.py --wheel "$WHEEL" --root "$MODELS" --fit $(seq 0 7)
python -B matched_evidence_fit.py --wheel "$WHEEL" --root "$MODELS"
```
