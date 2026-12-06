# Does baseline recall identify who gains from adding exercise and cognitive training?

A simple rule identified a group worth testing. In 79 E.Mu.N.I. participants with one-year assessments, people who initially recalled 10 or fewer of 15 words had a larger estimated gain from the added training than those above 10. The difference between the two treatment effects was 1.38 words (95% CI −0.31 to 3.07). The interval includes no difference. This retrospective result needs a new cohort with the cutoff fixed in advance.

The comparison is multilevel training plus diet advice and tramiprosate versus the same diet advice and supplement. The 79 records represent 39 of 44 multilevel and 40 of 44 partial-intervention participants. The health-education arm addresses a different question. The cohort had subjective cognitive concerns. Follow-up measured delayed recall at 12 months. [Trial report](https://pubmed.ncbi.nlm.nih.gov/40366507/) · [Source workbook](https://doi.org/10.5281/zenodo.15315692)

## What baseline function added

In the lower-recall group, the added-training contrast was +1.48 words in one test fold and +1.43 in the other. In the higher-recall group it was −0.24 and +0.46. At an illustrative one-word treatment burden, the simple group means selected all 45 lower-recall participants and estimated a net gain of +0.25 and +0.26 words per eligible participant across the two folds. ParticleGAN selected nobody at this threshold. The threshold expresses a hypothetical trade-off. The study did not measure a one-word treatment burden. [Group counts](support.csv) · [Held-out effects and uncertainty](contrasts.csv) · [Exploratory interaction](interactions.csv) · [Results at each burden](policies.csv)

Among lower-recall participants, 12/21 receiving added training and 12/24 receiving the comparison program both recalled at least one more word and reported fewer everyday memory difficulties. The difference was +7 percentage points (95% CI −21 to +33). This leaves the everyday benefit uncertain. The study provides no estimate of dementia prevention or preserved independence. [Functional event counts](functional_events.csv) · [Parent clinical analysis](../baseline_prognosis/README.md)

A larger trial provides an independent check on the broader hypothesis. In US POINTER, 2,111 older adults at risk of cognitive decline were randomized to structured or self-guided lifestyle programs. The prespecified subgroup analysis found a larger effect on global cognition among participants with lower baseline global cognition (interaction P = .02). US POINTER used a different intervention contrast and a composite cognitive outcome. Whether the 10-word recall cutoff predicts added memory or everyday benefit remains open. [US POINTER randomized trial](https://pubmed.ncbi.nlm.nih.gov/40720610/)

## Held-out predictions

The model learned observed change in each treatment arm. The baseline cutoff and group means were calculated on training participants. Each participant was held out once. The first error measures agreement with held-out group differences. The second compares predicted and actual change under the treatment each participant received. Both are mean absolute errors in words, weighted by the number of held-out participants. Lower values indicate closer agreement. [Results by fold](scores.csv)

| Prediction | Error in group treatment difference | Error in observed change |
| --- | ---: | ---: |
| Arm mean | 0.70 | 1.61 |
| Arm-by-group mean | 0.34 | 1.56 |
| Equal-weight average of both means | 0.48 | 1.55 |
| ParticleGAN primary | 0.70 | 1.57 |
| ParticleGAN challenger | 0.69 | 1.57 |

At the middle trade-off of one additional word recalled, the primary model did not beat both uniform choices in both folds. The two folds come from one cohort. Independent data would be needed to validate a choice of treatment. [Decision rule](PROTOCOL.md) · [Checks by fold](decision.json)

## Why the two ParticleGAN settings previously produced identical weights

The shared ALZ configuration uses ParticleGAN 0.16.2, Unified v17, and positive prior noise. In the prior prognosis study the generator produced three values together. On the checksum-matched training inputs the released trainer took its vector pullback update on all four traced steps of each fold. This bypassed the generator operation where the two configurations use different transport constants. The prior 3,000-step fits yielded bit-identical generator, critic and prior tensors at each matched seed.

Here the generator predicts one change score with treatment arm included as a condition. In the traced treatment batches, the generator called the transport loss. All four new matched-seed checkpoint pairs differed at 3,000 steps. In a controlled probe, varying the number of conditions from one to four preserved the route. Changing a variable scalar to a constant scalar or a two- or three-coordinate input selected the pullback route. The change in route explains the earlier duplicate fits for these inputs. It supplies no additional patients or independent confirmation. [Recorded calls](route_probe.csv) · [Checkpoint comparisons](paired_fits.csv) · [Released dispatch predicate](https://github.com/HyperGAN/ParticleGAN/blob/v0.16.2/particlegan/_unified_v17/prior.py#L1540-L1575) · [Released training loop](https://github.com/HyperGAN/ParticleGAN/blob/v0.16.2/particlegan/training.py#L1048-L1116)

## Reproduction

The parent study reader verifies the source workbook by SHA-256. The original participant folds and the shared two configurations, seeds 22 and 251, and 3,000 updates per fit are recorded in the repository. The subgroup analysis is retrospective. Welch intervals describe individual held-out group contrasts where both arms have at least two observations. There is no multiplicity adjustment. [Clinical design](design.json) · [Training formulation](../patient_outcomes/formulation.json) · [Package release](https://pypi.org/project/particlegan/0.16.2/)

```sh
python -m pip install -r research/baseline_prognosis/requirements.txt
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B research/conditioned_benefit/evaluate.py
python -B research/conditioned_benefit/routing.py
python -B research/conditioned_benefit/interactions.py
python -B research/verify_formulation.py --check-pypi
```

To retrain a single checkpoint in an isolated checkout, run `python -B research/conditioned_benefit/learn.py fit 0 primary 22`.
