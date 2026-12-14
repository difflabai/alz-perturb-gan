# Which p38 inhibitor findings justify replication?

**Keep losmapimod as a molecular comparator and ask for confirmation of the neflamapimod IL-8 measurements.** The [initial neuron–glia screen](../README.md) tested 227 compounds. These two retained both supporting cell types under the stricter rule in at least two of three reserved repeats. An independent set of human neuronal cultures and a small clinical biomarker study give different reasons to follow them up. Neither establishes preserved memory or day-to-day function. [Two short notes for investigators](share.md)

**[New drug and dose test](model/README.md)**. CellGemma recovered 48/72 exact prompt settings. That improved to 62/72 at a common output length. Neither version matched the ordering in the rat study or showed positive agreement between predicted RNA at 20 µM and the human protein response at that concentration.

## Losmapimod in 3D human cultures

![One RNA-derived direction approaches the control value, but the full protein result differs by normalization.](response.png)

We checked [Table S8](https://ars.els-cdn.com/content/image/1-s2.0-S0896627324008006-mmc2.zip) from [the Neuron study](https://doi.org/10.1016/j.neuron.2024.10.029). There are three nonpathogenic controls, three untreated Aβ42-H samples, three treated Aβ42-H samples and **one** treated control. The authors report lower tau pathology with losmapimod and no significant tau change with neflamapimod. We knew the reported direction before freezing our [comparisons](PROTOCOL.md) and [donor weights](https://github.com/difflabai/alz-perturb-gan/commit/7a085e0). The analysis uses grouped phosphoprotein abundance. It cannot resolve individual phosphorylation sites, protein turnover, function or survival.

**The overall profile missed our threshold.** Group means can look more alike simply because both analyses use the same noisy untreated measurement. We computed each squared mean using cross-products between distinct samples and subtracted twice the between-group product. The resulting difference has the usual independent-replicate interpretation only to the extent the TMT channels are independent. All estimates are per retained protein in squared log2 units.

| Preprocessing | Distance to control before | After | Reduction | Rank among 20 allocations |
| --- | ---: | ---: | ---: | ---: |
| Median centering | 0.357 | 0.282 | 21.2% | 1 |
| Quantile, as in the study | 0.304 | 0.317 | −4.0% | 15 |
| Log only | 0.356 | 0.289 | 18.8% | 2 |

The prespecified reduction was 25% under both main normalizations. The ordinary estimates were 22.5% and −3.1%. Removing the largest single contribution (ARL3) preserved the disagreement. Proteins passing both peptide cutoffs had identical results in the complete-case table. The 5AA and 6AA panels are sensitivity analyses on the same observations. We retained 1,646 unique symbols. The authors report 1,632 after their ID mapping and different filtering. We used a stricter complete-case rule and exact symbols. [Filters](filters.csv) · [Distances](distance.csv) · [Allocations](randomization.csv) · [Omissions](omissions.csv)

In log2 units with median centering, the MAPT measurement fell by 0.46 in disease cultures and by 0.44 in the single treated control relative to their respective untreated means. For HSPB1 the changes were −0.20 and −0.39. This is weak evidence for disease specificity of those two changes. MAPK14, MAPK11 and MAPKAPK2 were absent from this complete panel. [Target readouts](targets.csv) · [Single control](single_control.csv)

### Why the narrower result is interesting

Only **nine** proteins matched the original 256-gene panels pooled across the three folds. We required 20. In a [secondary test](../../current_v17/RECONSTRUCTION.md), after seeing that overlap and two target values, we learned a linear mapping from eight model components to all measured RNA using training donors. We froze the [expanded weights](https://github.com/difflabai/alz-perturb-gan/commit/d86cae7) before computing the full protein results. Predicting more genes [did not beat simpler donor averages](../../current_v17/FULL_RNA.md).

| Weight source on 1,596 matched proteins | Cosine with disease | Cosine with negative drug change |
| --- | ---: | ---: |
| ParticleGAN 0.18.0, conditional | 0.040 | 0.064 |
| ParticleGAN 0.18.0, separate | 0.054 | 0.082 |
| Empirical in the same components | 0.049 | 0.078 |
| Direct RNA difference | 0.059 | 0.095 |

All four scores put each untreated disease sample above every treated disease sample and control. Both direct cosines were small and exceeded both generator alternatives. The table uses median centering. Removing MAPT and HSPB1 together preserved the ordering. These are contrasts of disease or maturation states applied to measured protein changes, not drug predictions from CellGemma. [Results](directions.csv) · [Robustness](direction_checks.csv)

### How much could be explained by donor composition?

**The following analyses are post hoc.** On 1,412 proteins shared with the [bronchial](https://github.com/difflabai/copd-perturb-gan/blob/f98712c/research/treatment/current_v17/FULL_RNA.md) and [osteoclast](https://github.com/difflabai/osteoporosis-perturb-gan/blob/096cab9/research/treatment/current_v17/FULL_RNA.md) models and the single exposed control, the direct neuronal reversal cosine was 0.104. It was −0.065 for airway and 0.021 for bone. Bone had a slightly higher cosine with the untreated disease contrast. Depending on normalization, simple symbol shuffles within abundance bands gave perfect separation in 22–31% of draws. The order alone is weak evidence. [Tissue comparison](specificity.csv) · [Symbol shuffles](shuffle.csv)

In the 540-donor PsychAD slice, 25% of controls and 1% of cases had age labels below 60. We retained 184 controls and 290 cases aged 60 or above, weighting ten shared age and sex strata equally across diagnoses. Mean age capped at 80 was 76.6 and 76.8 years after weighting. The top age band accounts for 64% of each weighted group, leaving room for residual age differences. We also stratified by counts per nucleus. Results were similar. [Prespecified sensitivity checks](DONORS.md) · [Aggregate balance](demographics.csv)

* On the matched direct neuronal score the projected gap fell by 84.4% with median centering and 84.0% with quantile normalization. This is a ratio on **one axis**. The single treated control moved by 26.4% and 14.5% of the same gap. The disease contrast and negative drug change still aligned after dropping each stratum and removing both known targets.
* The reversal cosines were 0.098 and 0.088. With diagnosis labels reassigned within strata, 97 and 31 of 10,000 draws reached those values. An age slope in controls gave 0.055 and 0.047. This reference preserves gene covariance. It cannot remove batch effects, postmortem differences, residual confounding or the selection of the pathway after earlier positive results. [Donor comparisons](age_checks.csv) · [Reassignment](reassignment.csv) · [Decision](donor_test.csv)

A new dataset needs a matched drug-exposed control series, measured free concentrations and an independent neuronal function readout. The directional score merits that question even though the broad profile missed and a generator advantage was absent.

## Neflamapimod in people

![Actual and held-out monotone estimates from seven participants for IL-8 and IL-6.](cytokines.png)

[Study 303](https://doi.org/10.3390/cells15191803) enrolled nine participants with early Alzheimer’s disease. Eight completed treatment and seven contributed complete spinal fluid sampling. We saw the published associations, fixed the [held-out comparison](CLINICAL.md), then digitized [Figure 2](cytokine_plot.csv). Each outcome is the percent change in the participant's median cytokine reading over the sampling window. The text and caption refer to different study days. We used the plotted values. CervoMed funded the study and was involved in the analysis.

| Predictor | IL-8 error | IL-6 error | Better than mean after omissions, IL-8 / IL-6 |
| --- | ---: | ---: | ---: |
| Training mean | 106 | 216 | — |
| Linear | 75 | 188 | 7/7 · 3/7 |
| Saturating, fixed blood-cell potency | 62 | 165 | 7/7 · 5/7 |
| Decreasing isotonic | 45 | 138 | 7/7 · 5/7 |

Errors are leave-one-out root mean squared errors in percentage points. A separate intercept and slope were fitted to the training data for the linear and saturating rules. The latter used the published IL-8 and IL-6 blood-cell EC50s of 7.1 and 6.3 nM as fixed scale parameters. The most flexible rule fitted only a decreasing shape. Its squared error was 82% lower for IL-8 and 59% lower for IL-6 than the mean. The fixed-potency rule improved by 66% and 42%. Neither held for IL-6 after omitting either lowest exposure. The joint rule required both markers. [Performance](cytokine_performance.csv) · [Omissions](cytokine_omit.csv) · [Decision](cytokine_check.csv)

The one-sided rank tests for lower marker change at higher trough were ρ −0.86 for IL-8 and −0.68 for IL-6 (Holm-adjusted P 0.024 and 0.055, 5,040 allocations each). Two-pixel readout changes did not remove the fixed-potency gain. In an additional check we limited impossible predictions below −100% and compared absolute error with a training median. Monotone IL-8 estimates were still better after each omission. The original fixed-potency model produced one impossible IL-8 value and two impossible IL-6 values. [Rank check](cytokine_rank.csv) · [Physical limits](bounded.csv)

Only seven observations inform each comparison. Exposure was not randomized. The largest percentage increases occur at low exposure and baseline values may matter. These data cannot show treatment versus no treatment, a causal threshold or clinical utility. A separate [randomized study in mild Alzheimer’s disease](https://doi.org/10.1186/s13195-021-00843-2) missed its episodic-memory endpoint. We would ask for an independent exposure–marker test with baseline adjustment and a concurrent comparator.

## What exposure can we support?

The rat neuron–glia screen used nominal 1,000 nM. Figures 7–8 of the 3D study show nominal 20,000 nM. We use the latter as a figure concentration. Table S8 does not independently establish free drug in the TMT samples.

* In [Table 2 of a losmapimod study](https://doi.org/10.1111/bcp.14884), the highest of eight mean total peaks was 113 ng/mL, about 295 nM. It came from five participants with facioscapulohumeral muscular dystrophy. The accompanying mean 12-hour exposure corresponds to 141 nM. The two nominal culture concentrations are 3.4 and 68 times even that peak. Different people, media and tissue compartments limit the comparison.
* In [study 303, section 3.2](https://doi.org/10.3390/cells15191803), four participants provided 12 quantifiable CSF readings. These selected samples averaged 0.874 ng/mL (2.00 nM), with simultaneous mean total plasma 14.96 ng/mL (34.3 nM). The mean of paired ratios was 0.062. These are not independent people, peak measurements or free brain concentrations. The 1 µM culture concentration is about 500 times that CSF mean. The much lower IL-6 and IL-8 EC50s were measured in peripheral blood cells.
* Combining [plasma binding](../../plasma/README.md) and [central partition](../../brain_exposure/README.md) regressions gave 1.94 nM for losmapimod at that mean peak, and 0.072 nM for neflamapimod in the selected samples. The latter is about 28-fold below the measured total CSF value, even though compartments and free fractions differ. Neither compound had a close neighbor in the 111-compound partition training set (similarity below 0.19). These estimates are unreliable guides for substitution. Varying only the partition by the historical error factor of 4.25 omits binding uncertainty.

[Measured concentrations and sources](pk.csv) · [Held compounds and predictions](model.csv) · [Partition assumptions](partition.csv) · [Exposure ratios](ratios.csv)

## Replay

Use the pinned [environment](../../requirements.txt) plus Poppler’s `pdfimages` and `pdftotext`. Use a data directory outside the repository with the [PsychAD slice](../../current_v17/README.md), [animal and clinical exposure sources](../../brain_exposure/README.md), and [study 303 paper](https://pmc-oa-opendata.s3.amazonaws.com/PMC13664606.1/PMC13664606.1.pdf) as `PMC13664606.1.pdf`. Put [the Neuron supplement](https://ars.els-cdn.com/content/image/1-s2.0-S0896627324008006-mmc2.zip) in `$PROTEIN` as `mmc2.zip`. Set `$AIRWAY` and `$BONE` to the project roots at the two revisions linked in the tissue comparison. These runs check the committed aggregate results and figures by default. Regenerate with `--write` in order.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B lock.py
python -B proteins.py "$PROTEIN"
python -B specificity.py "$PROTEIN" "$AIRWAY" "$BONE"
python -B adjustment.py "$DATA" "$PROTEIN" "$AIRWAY" "$BONE"
python -B cytokines.py "$DATA"
python -B bounded.py
python -B concentrations.py "$DATA"
python -B figures.py
python -B -m unittest test_protein test_checks
```

The [symbol sensitivity design](SPECIFICITY.md) and [exposure design](CLINICAL.md) were recorded after seeing the initial protein results and before the secondary comparisons. The seven plot positions are approximate, ordered by the x-axis separately in each panel. Their order is not a participant identifier. The biomarker analysis adapts aggregate public results and Figure 2 from [Alam and colleagues, Cells](https://doi.org/10.3390/cells15191803) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). We digitized points, recalculated associations, fitted held-out models and drew a new figure. [Compound data attribution](../../ephx2/DATA.md) applies to the adapted ChEMBL data.
