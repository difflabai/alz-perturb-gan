# Does a rivastigmine patch ease treatment for people who have trouble with capsules?

In IDEAL, using the patch reduced nausea by 15.9 cases per 100 people over 24 weeks. The independent Chinese trial estimated 4.7 fewer per 100, with a 95% interval from 10.1 fewer to 0.8 more. More patch recipients reached their target dose. The Chinese trial left uncertainty about whether the patch preserved the prespecified amount of cognitive benefit.

Both double-blind, double-dummy trials enrolled people with mild-to-moderate probable Alzheimer’s disease and compared a target rivastigmine patch dose of 9.5 mg/24 h with capsules targeting 6 mg twice daily. In the Chinese study, 88.5% on patch and 58.4% on capsules reached target dose for at least four weeks of maintenance. Fewer required dose reduction or interruption for side effects (20.2% versus 35.1%). Application-site itching occurred in 27/247 versus 7/251, and adverse events led to discontinuation in 12.9% versus 11.9%. A patch may help a patient whose capsule dose is limited by nausea, while skin irritation and persistence remain relevant. [IDEAL trial](https://pubmed.ncbi.nlm.nih.gov/17646619/) · [Chinese randomized trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6492844/)

On ADAS-Cog the 24-week patch-minus-capsule adjusted difference was +0.1 points (95% CI −1.2 to +1.5). The upper limit exceeded the trial’s +1.25-point noninferiority margin. For everyday function, the per-protocol observed-case ADCS-ADL difference was −0.5 points (−2.7 to +1.7). The trials compared symptomatic treatment over six months. [Cognitive and functional results, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6492844/)

The symptom counts below cover reported nausea and vomiting in the safety populations. The Chinese registry records both in its nonserious adverse-event table and has neither term in its serious-event table. The paper’s smaller counts are restricted to investigator-attributed treatment reactions. One person could experience both symptoms. [FDA IDEAL review, p. 86](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2007/022083s000_MedR_P1.pdf#page=86) · [Chinese trial registry, adverse events](https://clinicaltrials.gov/study/NCT01399125?tab=results)

## Randomized outcomes

Differences are patch minus capsules per 100 people. Intervals are pointwise Newcombe 95% intervals for crude proportions. Lower event risk is favorable.

| Trial | Outcome | Patch | Capsules | Difference per 100 (95% CI) |
|---|---|---:|---:|---:|
| IDEAL | Nausea | 21/291 | 68/294 | −15.91 (−21.61 to −10.21) |
| IDEAL | Vomiting | 18/291 | 50/294 | −10.82 (−16.04 to −5.69) |
| China | Nausea | 20/247 | 32/251 | −4.65 (−10.12 to +0.77) |
| China | Vomiting | 19/247 | 31/251 | −4.66 (−10.04 to +0.67) |

## How much does a small local sample help?

Each method starts with the same source trial. The generators and empirical methods first estimate the event probability in each arm. The robust methods initially give equal probability to borrowing 25 source-informed observations and using a weak local prior. The local sample updates those weights independently in each arm. The fixed empirical method always borrows. The pooled method gives both arms the same source risk. We also evaluate a wholly local estimate. The final scores average over every possible calibration sample of a given size, drawn without replacement, and score the remaining participants. The number of independent trials stays fixed. [Frozen design](PROTOCOL.md) · [Source probabilities](priors.csv)

The first three columns show expected absolute error in the held-out treatment difference, in percentage points. Lower values are better. At zero local patients the held-out group is the entire trial. At larger calibration sizes the remaining observed treatment difference varies across splits.

| Method | No local patients | 25 per arm | 100 per arm | Log loss at 25 per arm |
|---|---:|---:|---:|---:|
| ParticleGAN, primary | 4.65 | 5.28 | 4.10 | 0.3438 |
| ParticleGAN, alternative | 4.65 | 5.28 | 4.10 | 0.3438 |
| Empirical arm risks, robust | 2.97 | 6.21 | 4.36 | 0.3455 |
| Pooled arm risk, robust | 4.65 | 5.34 | 4.11 | 0.3444 |
| Empirical arm risks, fixed | 10.60 | 6.04 | 4.28 | 0.3425 |
| Local patients only | 4.65 | 7.00 | 4.44 | 0.3524 |

At 25 local participants per arm, the primary generator met the prespecified comparison against both the robust arm-specific empirical rule and the wholly local rule. Its primary source risk was 14.64% in both arms. In an exploratory label check across all eight fits, 8 produced some different continuous scores when the treatment label changed, with 0 classification changes among 32,768 paired draws. Every fit produced equal positive counts in the two arms. Any predicted treatment difference after calibration therefore came from local participants. [Paired label audit](label_checks.csv) · [Source draw counts](draws.csv) · [All prespecified comparisons](comparisons.csv)

At 25 patients per arm, pooling the observed source risks achieved 5.34 points of difference error, close to the generator’s 5.28. Fixed empirical borrowing gave lower log loss. The model’s advantage on the registered comparison gives little reason to rely on it to forecast the patch’s tolerability advantage in a new clinic.

The calculation conditions on published aggregate counts. It measures prediction error under repeated splits of these particular trials. It cannot establish individual treatment effects or the expected error in every new clinic. Calibration sizes 10 and 50 and borrowing strengths 5 and 100 are available alongside both endpoints. [Full learning curves and borrowing weights](curves.csv)

## Reproduce

Use the [shared study environment](../clinical_response_replication/README.md). All eight new fits use the [ALZ Unified v17 settings](../patient_outcomes/formulation.json), ParticleGAN 0.16.2, two seeds, two transport settings and 3,000 updates per fit. The source-only freeze uses 4,096 draws per seed and arm. Each draw is synthetic. The independent units for clinical comparisons are trial participants.

```sh
python research/verify_formulation.py --check-pypi
python research/regimen_delivery/train.py prepare
python research/regimen_delivery/analyze.py freeze
python research/regimen_delivery/analyze.py score
python research/regimen_delivery/labels.py
python research/regimen_delivery/test_borrowing.py
```

Refit the primary endpoint and setting with seed 22 using `python research/regimen_delivery/train.py fit primary primary 22`. The [checkpoint receipts](fits) record the training curves and source hashes.
