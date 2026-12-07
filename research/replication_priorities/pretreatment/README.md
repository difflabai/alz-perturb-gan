# Does APOE genotype help predict brain swelling with modified donanemab titration?

In TRAILBLAZER-ALZ 6, MRI-detected edema or effusion (ARIA-E) occurred by week 76 in **33/212 people on modified titration versus 50/207 on the original schedule**. Among people with two APOE ε4 copies, the counts were 5/21 versus 12/21. That difference favors modified titration. Its magnitude is uncertain, and the comparison of treatment effects across all three genotypes gave P = 0.12 on the absolute-risk scale. [76-week randomized safety results, table 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC12413699/)

| Schedule comparison | APOE genotype | Modified | Standard | Difference per 100 (95% CI) |
|---|---|---:|---:|---:|
| Modified vs standard | 0 ε4 copies | 10/75 | 11/72 | -1.94 (-13.61 to +9.58) |
| Modified vs standard | 1 ε4 copy | 18/115 | 27/112 | -8.45 (-18.75 to +1.96) |
| Modified vs standard | 2 ε4 copies | 5/21 | 12/21 | -33.33 (-55.96 to -3.72) |

Two standard-schedule and one modified-schedule participants are outside the three reported genotype groups. In the full arms, symptomatic ARIA-E affected 6/212 versus 10/207 on modified versus original titration. The drug reduced amyloid by 70.9 and 72.1 Centiloids at week 76, respectively. The titration study did not measure clinical changes in cognition or daily function. The US label uses the modified titration and identifies higher ARIA risk in ε4 homozygotes. The immediate clinical use of genotype here is risk counseling. The data leave uncertainty about how much *extra* safety benefit the new schedule confers specifically in homozygotes. [Randomized safety and amyloid results](https://pmc.ncbi.nlm.nih.gov/articles/PMC12413699/) · [Study design and clinical-outcome limitation](https://doi.org/10.1002/alz.70062) · [US prescribing information](https://dailymed.nlm.nih.gov/dailymed/fda/fdaDrugXsl.cfm?setid=190352d4-ef62-4679-b4fa-e846e2766afa)

The two-copy minus zero-copy difference between treatment effects was −31.39 per 100 (95% CI −56.78 to +0.44). Small denominators limit precision. The genotype gradient in the original schedule and the effect of changing schedules are separate quantities.

## How the held-out forecasts performed

In the earlier TRAILBLAZER-ALZ 2 original-schedule arm, 58/143 people with two ε4 copies developed ARIA-E. A model trained on those data forecast 40.75% for the original schedule in that genotype. The trial frequency itself gave 40.56%, and the independent TRAILBLAZER-ALZ 6 original-schedule group recorded 12/21 (57.14%). To predict modified titration in the held-out two-copy group, the zero- and one-copy groups gave a common schedule odds ratio of 0.664 (95% CI 0.388 to 1.137). With the observed original-schedule risk this forecast 46.96% on modified titration. With the model’s historical risk it forecast 31.35%, and with the raw historical risk it forecast 31.18%. The observed proportion was 23.81%. The earlier trial did not include the modified regimen. [Original treatment trial, safety table](https://pmc.ncbi.nlm.nih.gov/articles/PMC10352931/) Across the three genotypes, giving each group equal weight, mean absolute error was 4.78 percentage points with the primary model and 4.68 with the corresponding source-count method.

Every target stratum is held out once. The local estimator uses only the two other strata to estimate a common treatment odds ratio (Mantel–Haenszel with a large-sample 95% interval). The main conditional comparison then supplies the observed comparator risk in the held-out group. That value would require a separate source in prospective use. Errors measure trial-arm probabilities. They do not predict who will experience an event. [Source-only risk forecasts](external.csv) · [Odds ratios from other groups](other_strata.csv) · [Held-out forecasts](predictions.csv) · [Prediction errors by method](scores.csv)

## Reproduction

The retrospective comparisons were specified before fitting the new development cohorts. Source-only models use ParticleGAN 0.16.2, the original ALZ Unified v17 configuration, eightfold event sampling, separate fits per arm, two seeds and both transport settings. Odds correction is applied before averaging seeds. All four prespecified readouts are retained. The treatment risk differences use unadjusted Newcombe intervals. The extreme-group comparison combines independent subgroup bounds by the method of variance estimates recovery. The three-group Q test uses binomial variances and two degrees of freedom. Subgroup intervals and P values are exploratory. [Protocol](PROTOCOL.md) · [Counts](observed.csv) · [Observed effects](effects.csv) · [Interaction estimates](interactions.csv) · [ALZ formulation](../inputs/formulation.json)

The three source folders correspond to APOE ε4 copy number.

From the repository root, verify the scores offline with the first command. With the [pinned training dependencies](../risk_readout/requirements.txt), the loop refits each source member and checks the installed package against the current PyPI wheel.

```sh
root=research/replication_priorities
python3 -B "$root/pretreatment/evaluate.py"
for folder in pretreatment/zero pretreatment/one pretreatment/two; do
  for setting in primary challenger; do
    for seed in 22 251; do
      python3 -B "$root/clinical_events/train_arms.py" enriched "$setting" "$seed" --data-dir "$root/$folder" --check-pypi || exit 1
    done
  done
done
```
