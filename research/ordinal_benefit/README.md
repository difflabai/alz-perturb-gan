# How many people might do better on a rivastigmine patch?

In the Japanese study, 59 of 270 people on the rivastigmine patch and 41 of 267 on placebo were rated improved at 24 weeks. Those rates tell us how often improvement was recorded in each group. They leave considerable uncertainty about whose global status would change with treatment.

IDEAL and the Japanese study enrolled people with mild-to-moderate Alzheimer’s disease and compared a patch delivering 9.5 mg rivastigmine per 24 hours with placebo for six months. Both global scales include clinician judgment and caregiver information. In IDEAL, 182/248 patch recipients and 169/278 placebo recipients were stable or improved. In Japan the counts were 168/270 and 152/267. The instruments differ, and both analyses carried forward available ratings under their trial rules. In Japan the co-primary global comparison gave P=0.067. The cognitive contrast favored the patch by 1.2 ADAS-J cog points, and the secondary disability scale declined by 1.9 points on the patch and 4.2 on placebo. These results concern symptomatic treatment over six months. [IDEAL trial](https://doi.org/10.1002/gps.1788) · [Japanese trial, Tables 2–4](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/)

IDEAL also randomized participants to capsules targeting 6 mg twice daily. Among rated participants, 77/248 on the patch and 92/253 on capsules improved by at least one category. When stabilization counted too, the rates were 182/248 and 188/253. The mean global rating rounded to 3.9 in both arms. Nausea occurred in 7.2% on the patch versus 23.1% on capsules, and vomiting in 6.2% versus 17.0%. In Japan, application-site erythema was reported in 113/287 patch and 55/286 placebo recipients. Tolerability supplies a concrete reason to discuss formulation while tracking daily function. The direct patch-versus-capsule comparison below is exploratory and reuses IDEAL’s patch arm. [Sponsor’s seven-category table, p. 14](https://www.novctrd.com/ctrdweb/trialresult/trialresults/pdf?trialResultId=2255#page=14) · [IDEAL tolerability](https://pubmed.ncbi.nlm.nih.gov/17380489/) · [Japanese trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/)

## What can the two groups tell us about personal benefit?

Each participant experiences only one assigned treatment. For each trial we considered every pairing of potential outcomes that reproduces its two observed distributions. The first range below gives the smallest and largest fraction who could have a strictly better category if assigned active treatment. That can include avoiding deterioration. The range for worse outcomes is optimized separately. The final column answers a different, observable comparison between two independently drawn people, one from each arm. Ties count as neither better nor worse. [Method](https://doi.org/10.3102/1076998618776435) · [Arm counts and thresholds](clinical.csv)

| Comparison | Better category | Sampling envelope for better | Worse category | Better than a separate control patient |
|---|---:|---:|---:|---:|
| IDEAL | 12.6–70.3% | 0.0–88.0% | 0.0–54.7% | 44.5% |
| Japan | 6.5–64.9% | 0.0–81.8% | 0.0–53.1% | 39.6% |
| IDEAL patch vs capsule | 3.8–56.7% | 0.0–74.3% | 5.3–63.0% | 36.6% |

The ranges for better and worse plug in the observed frequencies. Sampling uncertainty is additional. The 95% envelope projects simultaneous exact binomial intervals across both arms and all cumulative thresholds in a trial. It treats participants as independent within arms. Applying the causal interpretation requires comparable randomized populations and comparable outcome ascertainment. Selection into a rated subset can undermine that interpretation. Each range concerns one endpoint, and different pairings can attain different extremes. When all randomized participants without a rating in the specified analysis can occupy any rank, the Japanese range for a better rating becomes 0–73.7%. Carrying an earlier observation forward leaves additional uncertainty about actual week-24 status. Regrouping the seven ratings into worse, unchanged and improved gives 6.5–62.2% in Japan. In IDEAL’s patch-versus-capsule comparison, the more detailed scale gives a lower bound of 3.8% favoring the patch and 5.3% favoring capsules before sampling uncertainty. Crossing rank distributions can accommodate both. Both sampling envelopes include zero at their lower end. [Full bounds and missing-outcome sensitivity](bounds.csv) · [Three-category comparison](coarse_bounds.csv)

## Can the first trial forecast the distribution in the next?

Eight new fits use ParticleGAN 0.16.2 and the ALZ Unified v17 formulation. Each source arm has two transport settings and two seeds, with 3,000 updates and 4,096 draws per fit. Each training row represents one recorded person’s category. Both arms use the same rank scale and latent draw seeds. Equal spacing of category labels is a modeling choice. We retained the soft and nearest-rank forecasts, distinct trained weights, optimizer settings, source hashes and learning curves. [Formulation](../patient_outcomes/formulation.json) · [Fit receipts](fits) · [Forecasts before scoring](forecasts.csv)

| Validation | Forecast | Ranked probability score | Log loss |
|---|---|---:|---:|
| Japan | ParticleGAN | 0.08956 | 1.44899 |
| Japan | Earlier trial, separate arms | 0.09019 | 1.47078 |
| Japan | Earlier trial, arms pooled | 0.08995 | 1.46125 |

Smaller scores mean more accurate arm distributions. The rule required both scores to improve against both baselines, with all paired 95% intervals excluding zero. The primary validation missed this rule. The intervals condition on the fitted forecasts and on the validation cohort. The trials and their outcomes were public before selection. In Japan the primary model improved on both scores relative to the earlier trial’s separate arm frequencies. Against pooled source frequencies its ranked-score gain was 0.00039, with a paired 95% interval for model minus pooled of −0.00124 to +0.00046. That uncertainty prevents a claim that it met the full rule. [Prespecified rules](PROTOCOL.md) · [All forecasts scored](scores.csv) · [Paired comparisons](comparisons.csv)

From the same two generated sets of ranks, the fraction with better outcomes under active treatment was 42.3% with shared draw indices, 23.4% with ranks aligned, 39.4% with ranks reversed. All three pairings have identical arm frequencies and identical external validation scores. A shared random seed adds no observations about an individual patient. The forecasted endpoints of the possible benefit range can be checked against the validation arm distributions. [Alternative pairings](couplings.csv) · [Bound endpoint errors](forecast_bounds.csv)

To reproduce the tables, install the [treatment research requirements](../patient_outcomes/requirements.txt) and run the following from the repository root.

```sh
python research/ordinal_benefit/forecast.py
python research/ordinal_benefit/analyze.py
python research/ordinal_benefit/secondary.py
python research/ordinal_benefit/test_ordinal.py
python research/verify_formulation.py --check-pypi
```
