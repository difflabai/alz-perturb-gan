# Can historical placebo cohorts predict decline in early Alzheimer’s disease?

In four antibody trials, carrying forward each drug’s earlier treatment difference gave a mean absolute error of **0.225 CDR-SB points** for the benefit in the later trial. ParticleGAN averaged **0.257**. ParticleGAN estimated mean decline in the treated groups more closely. For a research shortlist based on the size of the treatment benefit, the earlier randomized difference remains the stronger benchmark in this panel.

| Source of expected placebo decline | Treatment estimate | Error in placebo decline | Error in treated decline | Error in benefit |
| --- | --- | ---: | ---: | ---: |
| Same drug | Earlier randomized difference | 0.320 | 0.223 | 0.225 |
| Same drug | ParticleGAN | 0.320 | 0.135 | 0.257 |
| Median of other programs | ParticleGAN | 0.297 | 0.308 | 0.257 |
| EXPEDITION 3 | ParticleGAN | 0.360 | 0.507 | 0.257 |

All errors are CDR-SB points at each trial’s follow-up, averaged equally across drugs. The primary model estimates an additive treatment difference, so changing the expected placebo decline shifts the predicted treated mean by the same amount.

**Disease stage mattered in CLARITY AD.** Placebo participants declined 1.66 points over 18 months. The earlier lecanemab trial projected 1.50. Projecting from mild dementia alone gave 2.20. Weighting historical prodromal and mild-dementia groups to approximate CLARITY’s enrollment gave 1.59. The model still predicted only 0.26 points of slowing, compared with the randomized estimate of 0.45. The stage calculation uses aggregate enrollment and approximates a match between two studies’ staging definitions. [CLARITY AD](https://doi.org/10.1056/NEJMoa2212948) · [Enrollment by clinical stage](https://doi.org/10.14283/jpad.2023.123) · [Historical cohorts](historical.csv)

**A trial’s own planning assumptions can also miss.** GRADUATE II assumed 2.5 points of placebo decline at 104 weeks and 30% slowing. Extending those assumptions linearly to 116 weeks yields 2.79 points of placebo decline and 0.84 points of benefit. Observed placebo decline was 3.01 and the estimated benefit was 0.19 (95% CI −0.17 to 0.55). Using the sister trial’s placebo group and ParticleGAN gave 3.65 and 0.46. A closer estimate of background decline alone would still leave substantial uncertainty about benefit. [GRADUATE II protocol, p. 31](https://cdn.clinicaltrials.gov/large-docs/73/NCT03443973/Prot_002.pdf#page=31) · [GRADUATE trial outcomes](https://doi.org/10.1056/NEJMoa2304430)

## Reproduce the comparison

This retrospective test pairs the frozen ALZ Unified-v17 ParticleGAN efficacy estimates with historical comparison arms. All trial outcomes were public at design time. Forecasts were saved using source data only, before the scoring step. Neither neural variant met the predeclared requirement to outperform all three simple benchmarks on both treated outcome and benefit across the full panel and each drug omission. [Protocol](PROTOCOL.md) · [Model provenance](../manifest.json) · [Benchmark comparisons](advancement.csv)

From the repository root, verify the saved forecasts and scores with Python’s standard library.

```sh
python3 research/replication_priorities/background_risk/forecast.py
python3 research/replication_priorities/background_risk/score.py
```

[Historical comparison arms](historical.csv) · [Forecasts](forecasts.csv) · [Observed trial arms and sources](observed.csv) · [Trial-level errors](trial_errors.csv) · [Errors averaged by drug](scores.csv)
