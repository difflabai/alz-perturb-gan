# Does an absence of agitation rule out pain in a dementia care home?

At nine months, **68 of 261 residents with no recorded agitation or aggression** had an Abbey Pain Scale score indicating at least mild pain. Across both arms, assessing pain only when agitation was present would have missed 68 of 176 pain-positive assessments.

## Who still had pain?

The WHELD cluster trial randomized care homes to staff training in person-centred care, activity and medication review or to usual care. The released records cover several causes of dementia. The paired observations below come from 552 residents with both an Abbey score and the agitation/aggression domain of the Neuropsychiatric Inventory for Nursing Homes (NPI-NH) at nine months. These are observer ratings. “No agitation” means a zero on that domain at the assessment. [WHELD trial](https://doi.org/10.1371/journal.pmed.1002500) · [Public dataset](https://doi.org/10.5061/dryad.75373)

| Care arm | No agitation, Abbey ≥3 | Agitation present, Abbey ≥3 |
| --- | ---: | ---: |
| Person-centred care | 26/123 | 49/133 |
| Usual care | 42/138 | 59/158 |

Four of 30 residents with moderate or severe rated pain (Abbey ≥8) also had zero on the agitation domain. The measures capture different aspects of distress. Pain assessment therefore remains relevant even when staff observe no agitation. [Linked observations at both pain thresholds](linked.csv)

Of 404 residents assigned WHELD and 443 assigned usual care, 256 and 296 had follow-up pain scores. Respectively, 98 and 82 died without follow-up and a further 50 and 65 lacked a pain score. Differential observation limits a comparison between survivors. The released file has no explicit home identifier for estimating cluster-adjusted uncertainty. The trial's published cluster-adjusted difference favored WHELD by 4.27 points on the Cohen–Mansfield Agitation Inventory (95% CI 1.15–7.39), with no significant difference in pain. [Trial analysis](https://www.ncbi.nlm.nih.gov/books/NBK559832/) · [Arm counts](arms.csv)

## Which treatment has direct evidence?

A separate Norwegian trial randomized 60 nursing-home units including 352 residents with moderate-to-severe dementia and clinically important behavioral symptoms. An eight-week stepwise pain-treatment protocol reduced agitation by 7.0 CMAI points relative to usual care (95% CI 3.7–10.3) and reduced observed pain by 1.3 MOBID-2 points (0.8–1.7). Three residents were excluded because of drowsiness or nausea. Cognition and activities of daily living showed no clear improvement. The protocol used different analgesics according to clinical assessment, so the trial supports assessment and a monitored treatment approach in this population. It cannot identify the responsible drug or predict whether an individual resident without agitation will benefit. [Husebo randomized trial](https://doi.org/10.1136/bmj.d4065)

## Could the comparator model predict symptoms under active treatment?

The reference set contained 295 usual-care residents. Of 404 intervention residents with baseline scores, 256 had an observed pain outcome. ParticleGAN improved on carrying forward baseline pain but performed similarly to ridge regression. The difference of 0.003 Abbey points in mean absolute error does not support model-based clinical triage.

| Method | Mean absolute error | Root mean square error | Mean signed error |
| --- | ---: | ---: | ---: |
| ParticleGAN primary | 2.086 | 2.884 | 0.063 |
| ParticleGAN challenger | 2.086 | 2.884 | 0.063 |
| Baseline symptom carried forward | 2.355 | 3.623 | -0.207 |
| Comparator mean | 2.164 | 2.934 | 0.163 |
| Baseline plus mean comparator change | 2.417 | 3.638 | -0.390 |
| Ridge regression | 2.083 | 2.876 | 0.084 |
| Observed-data kernel | 2.087 | 2.892 | 0.060 |

Errors are in the symptom scale’s original units, with positive bias meaning predicted symptoms were worse than measured. Each fit learned from comparator participants with observed follow-up. All forecasts used baseline measurements only. Both settings trained for 3,000 updates with seeds 22 and 251 on ParticleGAN 0.16.2 using the ALZ Unified v17 implementation. The two settings yielded the same predictions here. The trial was public during the analysis. The frozen prediction digests document the order of computation. These forecasts do not estimate a person’s benefit from treatment. [Frozen forecasts](https://github.com/difflabai/alz-perturb-gan/commit/2c182a89469c95469aac80d3b5d17ebc679aeb27) · [Model evaluation](scores.csv) · [Protocol](PROTOCOL.md)

## Reproduce

Run from the repository root. The preparation script validates the source file and keeps participant records in a local cache. The forecast script uses the comparator-only training table and active-arm baseline table. Set single-threaded BLAS for exact numerical replay.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/symptom_assessment/prepare.py
python -B research/symptom_assessment/train.py freeze
python -B research/symptom_assessment/score.py
python -B research/symptom_assessment/clinical.py
python -B research/verify_formulation.py --check-pypi
```

For a fresh fit, run `train.py fit primary 22` using the same path and repeat for each setting and seed in a separate checkout. The training receipt records training-set hashes, learning-curve measurements, package version, update count and forecast digest.
