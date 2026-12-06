# Can baseline function guide a home exercise offer in Alzheimer’s disease?

**None of the learned rules showed a reliable improvement over both uniform treatment choices in both halves of the trial.** Thirty people with mild to moderate Alzheimer’s disease were randomized to seated home exercise or usual care. The offer included three 30-minute sessions per week for twelve weeks with family support. All 15 exercise participants completed the trial’s minimum training exposure. [Randomized trial and public records](https://doi.org/10.1371/journal.pone.0121478)

The primary outcome was maintenance or improvement of the ADCS activities-of-daily-living score at week 12. Across the trial, 10/15 assigned home exercise and 5/15 assigned usual care had a documented response. Follow-up for this endpoint was missing for 0 and 0 participants, respectively. A missing outcome contributes zero to documented response. [Randomized counts and missingness](evaluation_counts.csv)

## What happened when the model chose treatment

We learned how to choose between the two arms using half of the randomized participants, then estimated outcomes for that rule in the other half. We repeated the analysis in the opposite direction. In test A, the development median for baseline ADCS-ADL was 57.5. In test B it was 65. Each rule used the same baseline split to select an action for everyone at or below the cut and an action for everyone above it. In the table, “all” means offer the active intervention to both groups and “none” means offer the comparator to both groups.

| Rule | Active offer in test A | Documented response in A (n=14) | Active offer in test B | Documented response in B (n=16) |
| --- | --- | ---: | --- | ---: |
| Uniform comparator | none | 28.6% | none | 34.8% |
| Uniform intervention | all | 57.1% | all | 72.9% |
| Training response rates by group | all | 57.1% | all | 72.9% |
| Unified v17 primary | all | 57.1% | all | 72.9% |
| Unified v17 challenger | all | 57.1% | all | 72.9% |

Response estimates use the randomized outcome of the selected arm in each baseline group, weighted by that group’s share of the test population. A participant contributes an observed outcome for their assigned arm only. Each half serves once as a test population. These are internal estimates from one trial. [Frozen action probabilities](frozen_rules.csv) · [All rules, treatment shares and comparisons](policy_values.csv)

| Primary model gain in documented responders per 100 | Test A (simultaneous 95% limits) | Test B (simultaneous 95% limits) |
| --- | ---: | ---: |
| Compared with uniform intervention | +0.0 (+0.0 to +0.0) | +0.0 (+0.0 to +0.0) |
| Compared with uniform comparator | +28.6 (−78.2 to +97.4) | +38.1 (−80.2 to +95.0) |

Identical choices have exactly zero difference. The smallest baseline-by-arm test cell contained 1 participant. The limits allow for sampling uncertainty in all eight arm-by-baseline cells across the two tests. The downloadable contrasts also allow all possible response outcomes for missing follow-up. [Counts](evaluation_counts.csv) · [Confidence limits and missing-outcome ranges](policy_values.csv)

Requiring a predicted advantage greater than five percentage points gave primary-model active offers of 100.0% in A and 81.2% in B. Across all four possible action patterns, choosing the best one after seeing outcomes would add 0.0 and 0.0 documented responders per 100 over the better uniform policy in A and B. Those retrospective maxima describe these samples. [Rule comparison and decision criterion](decision.json)

The active option had at least as many standardized documented responses as any of the four baseline-guided choices in both test populations. The cut varied from 57.5 to 65 ADCS-ADL points across development halves, and one evaluation stratum contained only two people. The evidence for offering exercise and the evidence for restricting it by baseline function have different precision. [Counts by assignment and baseline](evaluation_counts.csv)

## Additional patient outcome

The additional outcome was week-24 ADCS-ADL change from baseline. Positive differences favor the first option. The primary model’s estimated gain over uniform intervention was +0.0 ADCS-ADL points in test A and +0.0 in test B among available observations standardized to each test population. Comparing uniform intervention with uniform comparator on the same outcome gave +5.6 and +9.9 ADCS-ADL points.

4 of 30 participants lacked this additional outcome. Allowing every missing outcome to range over its permitted scale puts the primary-model differences from uniform intervention at +0.0 to +0.0 ADCS-ADL points in A and +0.0 to +0.0 in B. These ranges quantify missingness in the sample. [Additional outcome counts](secondary_counts.csv) · [All additional outcome comparisons](secondary_values.csv)

## What an independent trial could establish

The original trial reported a 4.89-point advantage in ADCS-ADL for exercise at 12 weeks (95% CI 2.30 to 7.48). In the separate FINALEX trial, one year of supervised home exercise was associated with a 7.1-point mean decline on the Functional Independence Measure, compared with 14.4 points with usual care. DAPA enrolled a broader dementia population in a different exercise program, reported four serious exercise-related events and found no benefit on daily activities. The programs, populations and outcome instruments differ. A replication of the seated program could measure both week-24 function and caregiver workload before using baseline ADL to restrict access. [Holthoff trial](https://doi.org/10.1371/journal.pone.0121478) · [FINALEX](https://jamanetwork.com/journals/jamainternalmedicine/fullarticle/1678811) · [DAPA](https://doi.org/10.1136/bmj.k1675)

For a new, equally randomized trial of the two fixed interventions, a comparator documented-response rate of 33.3% and a hypothetical 10-point absolute gain require 390 participants per arm for at least 80% power on our grid. A 15-point gain requires 190 per arm. These are illustrative scenarios for the overall treatment effect using a two-sided 5% Fisher exact test. They assume the stated rates, including follow-up losses. Testing the incremental value of offering treatment by baseline score would require a separate design and an independent population. [Planning assumptions and exact power](decision.json)

## Reproduction

In a Python 3.11 environment, run the following commands from the repository root. The published fits used CPU execution with PyTorch 2.14.1+cu130.

```bash
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```

The integrated replay reconstructs development counts from the checksummed public records, verifies the eight saved fits, and regenerates every treatment choice and comparison. To retrain one fit, run `python -B research/treatment_policy/learn.py fit 0 primary 22`. The two halves, primary and challenger settings, and seeds 22 and 251 all use ParticleGAN 0.16.2 with the shared ALZ Unified v17 formulation and 3,000 updates. [Protocol](PROTOCOL.md) · [Shared formulation](../patient_outcomes/formulation.json) · [Saved models](fits/)
