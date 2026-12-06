# Can family caregiver counseling delay residential placement?

In Minnesota, 20 of 54 parents whose adult children received enhanced caregiver counseling entered residential care, compared with 35 of 53 receiving the contact control. That is **290 fewer placements per 1,000 families** over observed follow-up (95% interval 101 to 452 fewer). Much of that difference came from assisted living or other residential settings. For nursing homes alone the counts were 11 versus 14, or 60 fewer per 1,000 (218 fewer to 100 more). The published analysis estimated that residential placement occurred 228 days later on average. [Minnesota trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3826164/) · [Counts and intervals](clinical_effects.csv)

The Minnesota trial adapted a New York program for spouses to adult children of people with Alzheimer’s disease or related dementia. The intervention offered six individual or family counseling sessions, support groups and ongoing access to advice. Minnesota caregivers completed a mean of 5.19 sessions. These measures can support families who want to continue care at home. Placement also depends on the family’s capacity, local services, and preferences. Neither trial’s placement count measures memory or activities of daily living. [Minnesota intervention and follow-up](https://pmc.ncbi.nlm.nih.gov/articles/PMC3826164/) · [New York intervention](https://pubmed.ncbi.nlm.nih.gov/17101889/)

In New York, 100/203 intervention and 111/203 usual-care participants entered a nursing home. Another 67 and 61, respectively, died before placement. Its adjusted time-to-placement analysis reported a hazard ratio of 0.717 and a model-estimated median delay of 557 days. Minnesota assessed families quarterly during year one and every six months thereafter for a planned minimum of two years. A separate three-country trial in 155 spouse-caregiver dyads, all with the patient taking donepezil, found no detectable placement difference over mean follow-up of 5.4 years. A benefit estimate from one setting needs local validation. [Competing-risk table](https://pmc.ncbi.nlm.nih.gov/articles/PMC2811964/) · [New York time-to-event analysis](https://pubmed.ncbi.nlm.nih.gov/17101889/) · [Three-country trial](https://pubmed.ncbi.nlm.nih.gov/19705519/)

## Can separate arm fits improve prediction?

The treatment endpoint was nursing home placement during each trial’s own follow-up. Each forecast below used source counts alone. Differences use active treatment minus control. Smaller absolute errors and Brier losses are better. The Brier loss gives equal weight to the two randomized arms.

| Forecast | Active risk | Control risk | Difference per 1,000 | Absolute difference error per 1,000 | Mean Brier loss |
|---|---:|---:|---:|---:|---:|
| Joint primary | 51.4% | 51.4% | +0.0 | 60.4 | 0.25739 |
| Separate primary | 48.9% | 52.2% | −33.2 | 27.2 | 0.25229 |
| Source arm proportions | 49.3% | 54.7% | −54.2 | 6.3 | 0.25997 |
| Joint challenger | 51.4% | 51.4% | +0.0 | 60.4 | 0.25739 |
| Separate challenger | 48.9% | 50.7% | −18.3 | 42.1 | 0.24856 |
| Jeffreys smoothing | 49.3% | 54.7% | −53.9 | 6.5 | 0.25992 |
| Pooled source risk | 52.0% | 52.0% | +0.0 | 60.4 | 0.26087 |
| **Observed in Minnesota NYUCI-AC** | **20.4%** | **26.4%** | **−60.4** | | |

The arm-specific primary model did not clear the frozen advantage rule. Its paired difference in external Brier loss versus the joint primary fit was −0.00510 (95% bound −0.00912 to −0.00034). Versus the empirical source proportions it was −0.00768 (95% bound −0.01112 to −0.00324). Bounds account for uncertainty in the two external binomial risks, conditional on the frozen predictions. [Full comparisons](comparisons.csv) · [Decision](decision.json)

The separate fit improved the Brier score versus both references, but the empirical treatment difference was closer to the Minnesota result. Both treatment arms had much lower observed placement proportions in Minnesota. Similar crude treatment differences across trials can coexist with large errors in predictions for both arms. Death and variable follow-up affect the interpretation of these crude proportions. All four arm-specific primary fits had the same source event-rate error at their 300-, 1,000- and 3,000-update measurements within each fit. [Learning curves](fits) · [Seed forecasts](seed_forecasts.csv) · [Source fit](forecasts.csv)

## Reproduce

The protocol was committed before training. The target trial was public when selected. Each variant uses 3,000 updates per fit, seeds 22 and 251 and 4,096 draws per arm and seed. Two separate fits have twice the aggregate update budget of one joint fit. All twelve fits use the same ALZ `unified_v17` configuration and ParticleGAN 0.16.2 wheel. The primary and challenger differ only in the two configured RHBI parameters. Generating additional draws adds no independent patients. Aggregated arm counts support a population-level comparison and contain no person-level treatment predictors. [Protocol](PROTOCOL.md) · [Source](source.csv) · [Target](target.csv) · [Formulation](../patient_outcomes/formulation.json) · [Released package](https://pypi.org/project/particlegan/0.16.2/)

From the repository root, the integrated replay loads all twelve new checkpoints, verifies the metadata and regenerates eight study files. To refit a single arm in a separate checkout, use `python -B research/arm_transport/train.py fit active primary 22` with single-threaded BLAS.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```
