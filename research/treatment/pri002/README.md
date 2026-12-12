# How much did the early PRI-002 memory signal tell us?

**Keep the word-learning result separate from evidence for everyday function.** In the [19-person phase 1b trial](https://doi.org/10.1038/s41467-025-59295-z), the treated group improved more on learning a word list. The placebo group improved more on later recall. The assignment improved one of the three predictions we tested in held-out patients. There is an unresolved [question about the public blood and spinal fluid measurements](clarification.md).

This is a retrospective check on what we should demand of a candidate. When we [specified the comparisons](https://github.com/difflabai/alz-perturb-gan/commit/a258be7), we already knew the selected early readout and the later trial result. **We did not forecast the larger trial.** The [November 2026 sponsor announcement](https://priavoid.com/2026/11/17/priavoid-announces-topline-phase-2-data-for-oral-all-d-peptide-pri-002-in-alzheimers-disease-at-ctad-2026/) reports that the phase 2 trial met its safety endpoint and missed its primary efficacy endpoint, the change in the Clinical Dementia Rating Sum of Boxes (CDR-SB) at 48 weeks. The [presentation](https://priavoid.com/wp-content/uploads/2026/11/20261117_Priavoid_CTAD-presentation-2026.pdf#page=5) lists 303 participants at baseline and 171 at week 72. The favorable 72-week ADAS-Cog result was exploratory, in the per-protocol subset. The endpoints and follow-up differ. These preliminary later results cannot establish a benefit in independent living or rule out every possible benefit.

## Day 56 after a 28-day treatment period

The smaller trial primarily assessed safety. We used the [published source data](https://pmc.ncbi.nlm.nih.gov/articles/PMC12053642/) for all ten clinical scores in Tables 4 and S5 at both follow-ups. We found identical word scores and missingness across the overlapping source tables and Figure 2. Each comparison uses only participants with both measurements. [Agreement](checks.csv) · [Available observations by arm](observed.csv)

| Measure | Active change | Placebo change | Difference in change | Adjusted for baseline, 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Word learning, higher better | +3.89 (9) | +1.20 (10) | +2.69 | +2.96 (+0.30 to +5.61) |
| Word recall, higher better | +0.78 (9) | +1.80 (10) | −1.02 | −0.51 (−1.52 to +0.50) |
| CDR-SB, lower better | −0.21 (7) | +0.14 (7) | −0.36 | −0.07 (−1.66 to +1.51) |
| MMSE, higher better | +0.11 (9) | +0.40 (10) | −0.29 | −0.24 (−1.29 to +0.81) |

**The learning result merits an accurate account.** The day 56 scores, 19.33 versus 15.50, reproduce the reported standardized difference of 0.94. The initial advantage was 1.14 points. The difference in change stayed positive after omitting any participant (+2.22 to +3.22). The smaller day 28 change difference was +0.85. The treated group started 2.27 points ahead on recall, leaving different room to improve. A smaller gain here is insufficient to conclude treatment harmed recall.

We used our own two-sided comparison of mean changes. For learning, 4,583 of 92,378 allocations were at least as extreme (P = 0.0496). Holm over 20 changes gave 0.992. No comparison met the family threshold. This is a different analysis from the paper's visit-specific rank tests and longitudinal models. The allocations preserve the observed arm counts. They cannot recreate the trial blocks or adjust for missing outcomes. The table gives unadjusted-for-multiplicity, small-sample t intervals with HC3 standard errors for a regression on arm and baseline. [All clinical estimates](effects.csv)

## Can the models predict change in a patient left out of training?

Mean squared error in the original score units squared, lower is better. Each test held out one participant per arm. We averaged errors for each participant before averaging across participants. Group membership or baseline changes the prediction. The unobserved outcome on the other treatment remains unknown.

| Day 56 change | People with complete inputs | Training mean | Arm means | Four-score ridge | Ridge plus arm | Ridge with interactions |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Learning | 16 | 9.21 | **8.91** | 11.12 | 9.73 | 9.99 |
| Recall | 16 | 1.40 | 1.27 | **1.23** | 1.37 | 1.30 |
| CDR-SB | 14 | **1.45** | 1.63 | 1.59 | 1.82 | 1.65 |

Adding assignment to the regularized model lowered learning error by 12.6%, raised recall error by 11.4% and raised CDR-SB error by 14.9%. The [early clinical flag](decision.csv) failed. An arm-specific average predicted learning better than the full model. No individual responder rule follows. The small number of people, missing baseline ratings and reuse of participants across folds limit precision. [Both arms, absolute errors, single-score models and learning curves](predictions.csv)

## Could blood exposure explain a coherent response?

We [specified a separate comparison](EXPOSURE.md) before reading the individual blood values. All nine treated participants contributed a day 1 peak. We used study codes on Figure 1 and Tables 3 and 4, with a second analysis removing the two rows involved in a duplicate code in S8. We kept the two uncoded columns of Figure 3 together as released.

* The Figure 3 points give a rank correlation of **−0.70** (two-sided permutation P = 0.0433) between blood exposure and the amyloid oligomer slope. The sorted blood values agree with the day 1 observed peaks to within 0.003 ng/mL. The sorted slopes differ from half the change between the two Table 3 visits by up to 0.2542. Changing row order alone cannot explain this. The figure caption refers to day 56, the results text and table to day 28. Different time points, analysis values or coding could explain the difference. [Original points summarized](figure3.csv) · [Reconstruction checks](reconstruction.csv)
* The day 1 peak versus change in the day 1 and day 28 oligomer table gave **−0.43** (P = 0.250). The corresponding correlations with day 56 changes in learning and recall were −0.24 and +0.04. Across the eight exposure comparisons none survived Holm adjustment. The strongest day 28 clinical association was with recall (ρ = +0.64, n = 8, P = 0.10). It did not extend to learning. [Rank, baseline and omission checks](association.csv)
* In the treated group alone, adding day 1 peak to a baseline ridge model lowered held-person squared error for the **marker** from 0.466 to 0.390. Error increased for learning (5.10 to 5.41), recall (0.85 to 0.98) and CDR-SB (1.14 to 1.23). Removing both potentially ambiguous rows retained the adverse error direction for both memory scores. The training mean alone beat both models on the two clinical memory tests. Day 28 peak helped recall alone in the complete comparison. [Patient-level error summaries](exposure_models.csv)

We found matching concentration rows in both blood sheets, but different study codes on one, and differences in some day 28 means from the appendix. [Cross-check](blood_check.csv) · [Means](blood_summary.csv) · [Draft for the authors](clarification.md). Observed peaks can miss the actual maximum. Blood levels were not randomly assigned. These records cannot justify changing exposure or assuming a marker will predict a cognitive benefit.

## Reproduce

Use Python 3.11 with NumPy 1.26, pandas 1.5, SciPy 1.16, openpyxl 3.1 and Requests. The scripts verify the two source workbooks by SHA-256 and retain them in the specified folder outside the repository. Published output contains only aggregate analyses. No external records are joined.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B clinical.py "$SOURCE"
python -B effects.py "$SOURCE"
python -B predict.py "$SOURCE"
python -B exposure.py "$SOURCE"
python -B -m unittest test_pri test_exposure
```

The default checks the saved tables. Use `--write` in the same order to regenerate. [Clinical design](PROTOCOL.md) · [Exposure design](EXPOSURE.md)
