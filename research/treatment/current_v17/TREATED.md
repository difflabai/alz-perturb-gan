# Did more genes uncover a useful neuron response?

**Neither bumetanide nor sildenafil moved up our list.** We added 19,490 genes to the bumetanide comparison. The response still went slightly in the wrong direction. Sildenafil looked better only at very high levels.

We started with [neurons grown from stem cells](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE182761). We compared three cultures on bumetanide at 10 µM with three vehicle controls at six hours. We asked whether the response went against the [brain difference in people aged 80 and up](SEATTLE.md). Repeated cultures do not give us an estimate of the variation between people.

**A separate test yielded six lab signals.** We also checked [63 drug comparisons in a neural cell line](NEURAL.md). None of the six established an effect at an achievable active level in the human brain.

## Same samples, different genes

Higher is closer to the direction we hoped for. Zero means no alignment. Negative means the change ran the other way. The scores run from −1 to +1. They measure direction in RNA, with no units of patient benefit.

| Genes in the comparison | Number | ParticleGAN | Direct average | Average in eight dimensions |
|---|---:|---:|---:|---:|
| Small panel | 936 | −0.027 | −0.068 | −0.066 |
| Extra genes alone | 19,490 | −0.021 | −0.055 | −0.036 |
| All shared genes | 20,426 | −0.021 | −0.056 | −0.038 |

The score moved closer to zero without turning positive. These are culture comparisons. We have no patient confidence interval.

Bumetanide also gave −0.002 against untreated cells and −0.020 against vehicle on the alternate count scale. The lab used over 12,000 times our [earlier estimate of the free peak in blood](../tissue_check/README.md).

In the [sildenafil series](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254742) we compared each of two sets to its own vehicle. The series and sample records disagree on genotype. Even the lowest amount was about 160 times our earlier free blood estimate. Blood does not establish the active level in brain. We would need a result at a credible exposure, with neuronal structure and function preserved across people, before inferring relevance to memory or daily activity.

| Sildenafil in µM | Set 1 | Set 2 | Together | Without the strongest gene |
|---:|---:|---:|---:|---:|
| 10 | −0.017 | −0.006 | −0.012 | −0.009 |
| 25 | −0.016 | +0.007 | −0.005 | −0.002 |
| 50 | −0.00001 | +0.012 | +0.006 | +0.009 |
| 75 | +0.012 | +0.037 | +0.026 | +0.028 |
| 100 | +0.027 | +0.055 | +0.043 | +0.045 |

We combined gene changes before scoring. These rows are a sensitivity check. They use repeated cultures.

## How stable was the result?

- On all genes, leaving out one culture at a time gave −0.031 to −0.012. Removing CLU, the strongest individual contributor, gave −0.024.
- 575 genes never varied in these treatment samples. Removing them gave −0.022.
- We checked 1,000 random panels of 936 genes from the same set of 20,426. The small panel scored higher than 46.6% of them, counting ties as half. Their middle 95% spanned −0.120 to +0.081. Shared genes and additional measurements do not increase the number of people.

We carried forward the three [profiles](CONTEXT.md) before converting them to text. The generator used ParticleGAN 0.19.0 with Unified v21, both groups in each update, two seeds and three training folds. For each tissue profile we took the negative cosine of the two changes after subtracting each one's mean across the same genes. We checked the original gene measurements before widening the panel. This was a retrospective test on public data. We knew the earlier results.

[Plan saved before this comparison](https://github.com/difflabai/alz-perturb-gan/commit/18db95070a690c8fc627dcc1779a1dfd3e4d97da) · [All responses and checks](treated/response.csv) · [Random gene sets](treated/sampling.csv) · [Decision](treated/decision.json)

## Reproduce the results

Use the [original two neuron studies and gene dictionary](../tissue_check/REPLAY.md) as `DATA`. Use the [profile environment](CONTEXT.md) with the same CPU thread limits. Run here.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
python -B -m unittest test_treated
python -B treated_score.py "$DATA" --check
```
