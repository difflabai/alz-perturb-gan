# A memory correlate fails a test in immunized brains

**Do not rank treatments by pushing GPNMB, LPL and MYO1E down.** Higher microglial expression of these three genes tracked earlier memory loss in [Seattle](../share.md). Accounting for pathology weakened that finding. In a different study we asked a narrower question. After amyloid immunization, did the same genes tend to be high when less plaque remained? The estimate was near zero and too imprecise to distinguish a protective response from a marker of injury.

[Plan fixed before RNA extraction](https://github.com/difflabai/alz-perturb-gan/commit/39dd08d) · [Decision](decision.csv) · [All associations](associations.csv) · [Clinical checks](clinical.csv)

## What the treatment changed

The [tissue study](https://pmc.ncbi.nlm.nih.gov/articles/PMC12092304/) examined frontal cortex after AN1792, an active amyloid immunization. We matched all 13 immunized donors to the [earlier follow-up](https://pmc.ncbi.nlm.nih.gov/articles/PMC6598630/). All clinical and plaque fields agreed where both sources provided them. Two original injection counts and two earlier APOE genotypes were unavailable. These are two reports on the same people.

| Clinical or autopsy observation | Extensive removal | Limited removal |
|---|---:|---:|
| People | 7 | 6 |
| Median age at death, years | 82 | 80.5 |
| Received 50 / 225 μg | 5 / 2 | 4 / 2 |
| Median of mean antibody titres | 1,707 | 181.5 |
| Median residual plaque score | 0.6 | 2.3 |
| Median months from first dose to death | 64 | 117.5 |
| Severe dementia at last assessment | 7 of 7 | 4 of 6 |

These are selected autopsy cases grouped by a **post-treatment** pathology finding. The comparison cannot estimate whether immunization shortened survival, slowed decline or caused harm. The [randomized follow-up](https://pubmed.ncbi.nlm.nih.gov/18640458/) found no clear improvement in time to severe dementia or survival. Serious inflammatory toxicity including meningoencephalitis limited AN1792 development. The observed plaque removal cannot substitute for maintaining independence. Modern antibodies have different exposure, risks and [direct clinical evidence](../../trial_effects/README.md). One exposed person in the separate lecanemab series would give no independent replication of this group comparison.

## What RNA added

We summed counts once per donor and applied the existing [ParticleGAN 0.18.0 forecasts](../forecast.csv) with the ALZ Unified v17 formulation. We used the continuous residual score for the primary calculation. A negative correlation means higher RNA with less plaque remaining.

| Fixed measure | Spearman correlation | 95% participant bootstrap interval |
|---|---:|---:|
| Three-gene mean, primary | −0.047 | −0.662 to +0.624 |
| Direct PsychAD difference | −0.338 | −0.785 to +0.257 |
| Separate ParticleGAN fits at 3,000 steps | −0.355 | −0.792 to +0.237 |
| Empirical projection | −0.355 | −0.792 to +0.237 |
| APOE | −0.561 | −0.889 to −0.008 |
| TREM2 | −0.545 | −0.880 to +0.062 |

* The [three-gene score](ordering.csv) was higher in 57% of pairs with extensive versus limited removal (95% interval 19–88%). Removing just one person could change the correlation from negative to positive. The filtered and myeloid-enriched spot analyses gave correlations of −0.044 and −0.168. The predeclared decision failed. Months since first immunization tracked the tissue score more closely (ρ = 0.54), a reason to examine sampling time. This is a survivor-selected association.
* The [separate model](model_gain.csv) tied the empirical projection and missed every required advantage. It also placed higher scores in extensive clearance in 60% of pairs, opposite to the hypothesized ordering. No model fit used these 13 observations.
* TREM2 and antibody titre gave the largest absolute correlation across 20 scores and two primary-extraction outcomes (ρ = 0.669, unadjusted permutation P = 0.015, maximum-statistic P = 0.288). APOE and plaque gave 0.050 and 0.599 respectively. The authors' myeloid analysis and this whole-specimen screen ask different questions. The [correction](https://pmc.ncbi.nlm.nih.gov/articles/PMC12092273/) specifies adjusted P < 0.1 for their Fig. 5v.

The [25 specimens](coverage.csv) include six nonimmunized cases and six non-neurological controls, used only as context. The 13 immunized donors contributed 64,821 released barcodes and all were on the same platform. Every marker was [detected](markers.csv) in every full specimen. The enriched subset lost detections, including PLA2G7 in three immunized cases. Counts are mixtures of cells. Regional variation, survival time, plaque distribution and cell abundance limit comparisons to the separately measured Seattle microglia. Plaque burden is a neocortical measure and can differ from local tissue. For a treatment decision, require prospective memory and everyday function with harms measured in the same comparison.

## Reproduce

Use Python 3.11 and the [study environment](../../requirements.txt) with SciPy, pandas, NumPy, threadpoolctl and openpyxl. Set the data directory outside the checkout. Allow about 1 GB of disk space plus working memory. The [source reader](source_trial.py) checks SHA-256 for the two clinical tables, source data workbook, series metadata, file list and the [GSE263034](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE263034) archive. It normalizes punctuation and only four explicit section labels. Do not match the participants using clinical features. The reader verifies the named brain region, treatment and groups. The data directory holds a local cache of per-specimen aggregates. The tables here report group results only.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B source_trial.py "$IMMUNE" --fetch
python -B spot_counts.py "$IMMUNE" --rebuild
python -B pathology.py "$IMMUNE"
python -B -m unittest test_immunization
```

Use `--write` on each script to rebuild its CSVs. The [fixed rules](PROTOCOL.md) give the resampling units, selection criteria, gene lists and thresholds. [Source agreement](agreement.csv) reports overlapping clinical fields. Individual identifiers and RNA matrices are excluded.
