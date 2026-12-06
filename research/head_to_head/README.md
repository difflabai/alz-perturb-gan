# Can placebo-controlled trials rank galantamine and donepezil?

Two randomized comparisons favored different drugs on the same cognitive scale. ParticleGAN predicted a 0.03-point difference. Its average error tied every reference at 1.90 ADAS-Cog points. The trials offer little basis for choosing between these regimens on everyday function.

## Direct treatment evidence

At 16 weeks in Zhang, mean ADAS-Cog/11 change was −5.4 on galantamine and −4.0 on donepezil. Lower scores indicate better cognition. The between-arm primary comparison was statistically inconclusive. Of 116 and 117 randomized in China, 110 and 108 entered the full analysis set. Mean ADCS-ADL changes were +2.0 and +3.1. Nausea occurred in 15/116 and 25/117, a difference of −8.4 percentage points (95% interval −18.1 to +1.3). Six and ten participants stopped because of adverse events. [Zhang et al., Figure 2 and Table 3](https://doi.org/10.2147/NDT.S38747)

At 12 weeks in Jones, galantamine and donepezil produced mean cognitive changes of −2.3 and −4.7 points. Satisfaction and ease of use were the primary outcomes in this open-label trial of 120 participants. Donepezil reached its target dose sooner. Mean Disability Assessment for Dementia changes were −0.4 and +1.6 points, and nausea occurred in 23.2% and 15.6%. The different scales, schedules and blinding make a pooled daily-function or tolerability estimate difficult to interpret. [Jones et al.](https://doi.org/10.1002/gps.1038) · [Health Technology Assessment extraction](https://njl-admin.nihr.ac.uk/document/download/2001299#page=84) · [Hansen et al., trial comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC2546466/)

At 52 weeks, the rater-blinded Wilcock study found no significant overall difference in ADAS-Cog or Bristol daily living scores. IQWiG tabulated cognitive worsening of +2.22 and +3.43, giving a −1.21-point contrast. The AHRQ evidence table prints the opposite signs, which gives +1.21. The primary model’s absolute errors under those conventions are 1.24 and 1.18 points. This is one duration sensitivity and contributes no trial to the short-term primary score. [Wilcock et al.](https://doi.org/10.2165/00002512-200320100-00006) · [IQWiG comparison](https://d-nb.info/1024473767/34#page=43) · [AHRQ evidence table](https://www.ncbi.nlm.nih.gov/sites/books/NBK556560/?report=printable)

## Predictions from placebo-controlled trials

The training set contains 14 independent study clusters. Placebo-controlled trials from both partitions of the earlier study enter this refit. Each direct trial stays outside model fitting and tuning. The validation is retrospective and some direct results appeared in earlier reports. Leave-one-source-trial-out validation selected full pooling across drugs. Each forecast subtracts the comparator’s placebo-relative effect from the active treatment’s. Lower values favor the active drug. All prespecified comparisons had sufficient source data. [Training data](development.csv) · [Frozen protocol](PROTOCOL.md) · [Source validation losses](source_cv.csv)

Values below are ADAS-Cog points. The score gives each primary direct trial equal weight.

| Direct trial | Observed | Primary | Challenger | Learned pooling | Random effects | Class mean | No difference |
|---|---:|---:|---:|---:|---:|---:|---:|
| Jones 2004 | +2.400 | +0.027 | +0.041 | +0.000 | -0.103 | +0.021 | +0.000 |
| Zhang 2012 | -1.400 | +0.027 | +0.041 | +0.000 | -0.103 | +0.021 | +0.000 |
| **Mean absolute error** | | 1.900 | 1.900 | 1.900 | 1.900 | 1.900 | 1.900 |

Every frozen forecast falls between the two measured cognitive contrasts. With two observations, every point inside that interval has the same mean absolute error. The result does not establish equivalent effects on cognition. The prespecified superiority rule requires smaller error and a two-sided sign-test p < 0.05 against both no difference and learned pooling. With 2 independent primary comparisons, even unanimous wins could only reach p = 0.50. Applicability depends on similarities in treatment, severity, exposure and follow-up across studies. [All trial-level forecasts and errors](scores.csv) · [Paired comparisons](comparison.csv) · [Clinical calculations](clinical.json)

## Reproduce

The four new fits use the ALZ `unified_v17` recipe in ParticleGAN 0.16.2. The primary and challenger each run 3,000 updates with seeds 22 and 251. Each condition’s forecast averages the two seed-specific medians from 512 draws per seed. The archived fits record the training file hash, effective optimizer rates, learning curves and forecasts. From the repository root, run the following commands. [Shared settings](../patient_outcomes/formulation.json) · [Checkpoint receipts](fits) · [Release](https://pypi.org/project/particlegan/0.16.2/)

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python research/replay_treatment.py
```

To refit one seed, run `python research/head_to_head/train.py fit primary 22` with the recorded dependencies and single-threaded CPU math. The full replay verifies all four archived fits and regenerates the eleven reported files.
