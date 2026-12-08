# What saracatinib concentration should the next Alzheimer neuron assay test?

**Test 2 and 5 nM alongside the 10 nM functional comparator.** In the year-long Alzheimer trial, 13 treated participants had cerebrospinal fluid (CSF) measured at week 52. Their mean of 4.3 nM and SD of 2.5 allow **at most two** to have reached 10 nM, accounting for rounding. The exact number could be zero. The same moments constrain the sample median to approximately 1.98–6.62 nM, a reason to include measurements well below 10 nM. The same summaries allow 1–10 participants to have reached the trial’s 5 nM target. Those limits apply to the sampled participants. [Feasible counts](exposure_bounds.csv) · [Phase II trial](https://doi.org/10.1001/jamaneurol.2019.2050)

![Free plasma and CSF concentrations in 17 participants by dose, and ranges for the number of 13 later-trial participants reaching each threshold](saracatinib_exposure.png)

The left panel uses paired fasting trough measurements after four weeks. The vertical line is 30 nM free plasma. The right panel shows the lowest and highest counts compatible with the rounded molar summary, across all nonnegative concentration distributions. These intervals express what the publication identifies. [Extracted pairs](participants.csv) · [Phase Ib Figure 1](https://doi.org/10.1186/s13195-015-0119-0)

## Could the blood sample substitute for a CSF measurement?

We recovered all 17 original participant markers from Figure 1B, including overlapping symbols. Each dose group’s CSF values agreed with the independent rendering in Figure 1A to within 0.008 nM. Free plasma and CSF were closely correlated in this sample (R² 0.973). To test prediction at an unfamiliar oral dose, we held out each entire cohort in turn. Nine of 17 held-out plasma values fell outside the corresponding training range.

| Prediction using the other dose cohorts | Mean absolute CSF error, nM |
| --- | ---: |
| Free plasma divided by three | 0.55 |
| Fitted proportional line | 0.57 |
| Fitted line with intercept | 0.63 |
| Three nearest participants | 1.73 |
| Training mean | 4.01 |
| ParticleGAN, primary two-seed ensemble | 4.17 |

The authors described the one-third ratio using this same study. The fitted proportional line provides a comparator estimated exclusively on the other cohorts. It identified 6 of 7 participants above 5 nM with no false positives. The original ParticleGAN called six above the target. All six were below it. In the full-cohort fit the two generators sampled plasma values only between 7.37 and 9.06 nM at the final checkpoint, whereas the measured range was about 2.2–45 nM. This explains why the model returned 3.13 nM CSF for both the 30 and 36 nM plasma queries. [Held-out errors](errors.csv) · [Threshold decisions](threshold_decisions.csv) · [Generated ranges](generated_support.csv) · [Frozen predictions](https://github.com/difflabai/alz-perturb-gan/commit/7c16d2e)

Applying the later trial’s 30 nM free-plasma cutoff to the early paired measurements selected two people. Both reached 10 nM CSF, but the exact 95% interval for 2/2 is 16%–100%. Five of the 15 below the blood cutoff still reached 5 nM CSF. One measured point was 5.01 nM, so moving the CSF cutoff from 5.0 to 5.1 changes that count from five to four. The practical distinction is that a low plasma result here did not reliably identify a person below the 5 nM CSF target. [Cutoff audit and intervals](blood_cutoff.csv)

### Can ParticleGAN improve on the fitted line?

After the primary model failed, we kept the ALZ formulation and trained on each participant’s **deviation from the fitted line**. Both the line and residual model used the training cohorts only. Adding the generated residuals improved the mean absolute error from 4.17 to 0.572 nM. The fitted line alone had 0.572 nM error. Adding the three nearest measured residuals gave 0.487 nM. For the 5 nM target, the Brier score was 0.059 for both ParticleGAN and the line, versus 0.033 for the three measured residuals (lower is better). The improved numerical behavior came from specifying the plasma relationship. This exploratory comparison reused the 17 measured pairs, so it needs a new paired cohort before use. [Secondary protocol](RESIDUAL.md) · [Residual forecast errors](residual_errors.csv) · [Residual threshold decisions](residual_threshold_decisions.csv)

## Does the early relationship transfer to the year-long trial?

The later trial escalated 15 of 78 treated participants from 100 to 125 mg according to week-two plasma. Mean free plasma across weeks 13–52 was 36 nM. Applying the early one-third rule to 36 predicts 12.0 nM CSF. The week-52 subset averaged 4.3 nM. The 36 nM plasma value covers a different population and sampling window. The study did not report corresponding individual plasma measurements for these 13 participants. The numerical gap cautions against assuming early calibration will transfer, and leaves individual prediction error in the later trial unresolved. Mixing the early dose-specific CSF means by the overall escalation fraction predicts 5.42 nM. Using exclusively the early 100 mg or 125 mg group gives 4.66 or 8.63 nM. Dose mix for the 13 remains unknown. [Transfer calculations](transfer.csv) · [Dose-specific observations](dose_summary.csv) · [Clinical trial registry](https://clinicaltrials.gov/study/NCT02167256)

Taking the printed molar mean and SD literally permits at most one observation ≥10 nM. Allowing both values to round independently to the printed tenth permits two. The paper also gives 2.3 (1.3) ng/mL. If both mass and molar summaries independently round the same underlying measurements, intersecting those intervals at molecular weight 542.0 g/mol tightens the upper limit to one. None of the 13 could reach 780 nM under any of these assumptions. We preserved the wider molar-only result as primary. The calculation checks the smallest and largest possible variance for each candidate count, and supplies an example consistent with each allowed count. These are constructed examples. Individual patient concentrations were not reconstructed. [Bound calculation](bounds.py) · [Feasibility examples](feasibility_examples.csv) · [Molecular weight](https://pubchem.ncbi.nlm.nih.gov/compound/Saracatinib)

## What do the cell and patient outcomes support?

In a human cortical neuron line, 10 nM saracatinib given with amyloid challenge closed about 76% of the measured sodium-current gap to control. Separately, three patient-derived neuronal lines with elevated phosphorylated APP showed lower Aβ42 release at 10 nM. The latter outcome is a biomarker. The authors corrected the assembly of Western blots in Figure 5. The earlier tri-culture structural result used at least 780 nM. None of these measurements establishes electrical protection at 2 or 5 nM. A retest can measure free drug and neuronal function at all three nominal exposures across donors, with vehicle and drug-alone controls. A claim of repair also requires a documented functional deficit before treatment. [Electrical measurements](../synapse_screen/electrical.csv) · [Functional study](https://doi.org/10.1002/alz.14044) · [Patient-derived cells](https://doi.org/10.3390/cells9081807) · [Figure correction](https://doi.org/10.3390/cells13121026)

The 52-week randomized trial found no clear benefit on cognition or daily function. ADAS-Cog11 worsened by 7.26 points with saracatinib versus 6.14 on placebo (p=.39), and daily-function scores declined by 9.49 versus 7.64 (p=.29). Gastrointestinal adverse events occurred in 38/79 versus 23/80. Trial exposure, efficacy and tolerability favor a lower-concentration laboratory comparison before any further clinical efficacy claim. [Clinical outcomes](../synapse_screen/clinical.csv) · [Randomized study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6646979/)

## Reproduce the calculations

Use the repository ML environment and Poppler from this directory. The early paper’s vector markers and both concentration axes are extracted from the hash-verified PDF. Model inputs use the same PyPI ParticleGAN 0.16.2 wheel and `unified_v17` settings as the ALZ trainer. Both versions used four training splits (three held-out doses and one fit to all participants), two settings, two seeds and 3,000 updates per fit. The underlying trial results were public, and the later CSF mean was known when the protocol was written. Individual predictions were frozen before scoring and the secondary attempt is labeled exploratory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cache=/tmp/alz-saracatinib-exposure
python -B source.py "$cache"
python -B fit.py --jobs 6
python -B forecast.py
python -B score.py "$cache"
python -B fit.py --jobs 6 --residual
python -B forecast.py --residual
python -B score.py "$cache" --residual
python -B bounds.py
python -B verify.py
python -B figure.py
```

Default commands verify archived data. The refits compare all saved weights and checkpoints. The inference replay restores all 32 final generators and priors, independently sorts conditional draws and checks the feasibility examples against the published moments. [Frozen primary design](PROTOCOL.md) · [Verification](verify.py)
