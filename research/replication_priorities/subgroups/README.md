# Did the sex difference repeat across anti-amyloid trials?

In CLARITY AD the estimated reduction in CDR-SB decline with lecanemab was larger in men. In the low/medium tau population of TRAILBLAZER-ALZ 2, women and men both had favorable donanemab estimates, with a slightly larger point estimate in women. These placebo comparisons give insufficient evidence for choosing one antibody over the other by sex.

| Trial and population | CDR-SB points of decline averted in women (95% CI) | In men (95% CI) | Whole-trial ParticleGAN forecast for either group |
| --- | ---: | ---: | ---: |
| Lecanemab, CLARITY AD, 18 months | 0.20 (−0.1 to 0.5) | 0.73 (0.4 to 1.0) | 0.26 |
| Donanemab, TRAILBLAZER-ALZ 2, low/medium tau, 76 weeks | 0.74 (0.386 to 1.101) | 0.61 (0.220 to 0.997) | 0.26 |

The CLARITY estimates use the trial team’s two-decimal point estimates and the FDA’s one-decimal confidence limits. The donanemab estimates use FDA Figure 41. Sample counts in the source figures describe participants in those analyses. To match the original evaluations, the code rescales each 78-week forecast to 79 weeks for CLARITY and 76 for TRAILBLAZER. The same-drug baseline predicted 0.40 and 0.36 points, respectively. [CLARITY trial team, slide 33](https://www.eisaimedicalinformation.com/-/media/Files/EisaiMedicalInformation/Neurology/Congress-Materials/CTAD-2022/Clarity-CTAD-2022_-Topline-Results_Final_1-17-23.pdf#page=33) · [FDA CLARITY subgroup table](https://www.fda.gov/drugs/drug-approvals-and-databases/drug-trials-snapshots-leqembi) · [FDA donanemab review, Figure 41](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2024/761248Orig1s000ClinPharmR.pdf#page=89)

Subtracting the male from the female treatment effect gives −0.53 CDR-SB points for lecanemab and +0.13 for donanemab. Using the endpoints of both marginal 95% intervals gives conservative ranges of −1.10 to +0.10 and −0.61 to +0.88. Before rounding, this interval construction has at least 90% coverage for each within-trial contrast whenever its source intervals achieve their nominal coverage. It accommodates unknown covariance between estimates. We selected this question retrospectively from multiple published subgroups. An independent analysis using a different statistical method also examined the uncertainty around these sex effects. [Calculated contrasts](contrasts.csv) · [Independent reanalysis](https://pubmed.ncbi.nlm.nih.gov/40918062/)

The decision that still needs participant data is whether an independently validated model can identify patients with a larger absolute chance of preserving daily function and a lower risk of symptomatic ARIA. A randomized head-to-head comparison would address the choice between antibodies. The two trials describe application-based access to their individual records. This analysis uses their published subgroup summaries. [CLARITY data-sharing statement](https://clinicaltrials.gov/study/NCT03887455) · [TRAILBLAZER data-sharing statement](https://clinicaltrials.gov/study/NCT04437511)

## Reproduce

The forecasts are the archived ParticleGAN 0.16.2 ALZ Unified v17 results used in the [program review](../README.md). The subgroup analysis reuses those fits. From the repository root, run both checks with Python 3.

```sh
python3 research/replication_priorities/audit.py --check
python3 research/replication_priorities/subgroups/score.py --check
```
