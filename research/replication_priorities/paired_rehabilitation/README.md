# Did aerobic exercise preserve both delayed recall and everyday function?

In ADEPT, **14/39** people assigned to supervised aerobic exercise and **13/37** assigned to stretching and toning maintained both caregiver-rated daily function and delayed story recall at 26 weeks. The documented difference was +0.8 percentage points (95% CI −20.0 to +21.3). Daily function alone was maintained in 22 and 17 people, respectively. Of those, 8 and 4 had worse delayed recall. The paired measurements give little indication of an added benefit for preserving both abilities. [ADEPT randomized trial](https://doi.org/10.1371/journal.pone.0170547) · [Original participant data](https://doi.org/10.7910/DVN/ER8ICT) · [Cross-tabulation of outcomes](patterns.csv)

A stable score includes an unchanged zero. Eight aerobic and 13 stretching participants began at zero delayed recall. Among those with a nonzero baseline, 10/31 versus 8/24 maintained both functions (−2.5 points, 95% CI −27.0 to +21.2). Requiring a strictly higher recall score alongside maintained daily function yielded 10/39 versus 7/37 (+6.7 points, −12.2 to +24.8). Five aerobic and three comparison participants had indeterminate primary joint status. Allocating their possible outcomes either way gives sample differences from −7.3 to +13.6 points. The trial’s primary memory outcome combined several tests. Our endpoint uses delayed logical memory alone and the percentage of applicable activities maintained on the Disability Assessment for Dementia (DAD). Stable scores do not demonstrate recovery of previously lost skills. [Endpoint definitions and counts](endpoints.csv) · [Differences and uncertainty](differences.csv) · [Original endpoints](https://doi.org/10.1371/journal.pone.0170547)

### When the treatment goal is an everyday task

GREAT tested a different approach in 475 people with mild-to-moderate Alzheimer’s, vascular or mixed dementia. Participants chose up to three everyday goals. Individual cognitive rehabilitation added ten home sessions over three months and four maintenance sessions to usual care. Participant-rated goal attainment improved by 2.57 points versus 0.86 with usual care at three months on a 0–10 scale (standardized effect 0.97, 95% CI 0.75–1.19). Carer ratings supported that result. Participants and carers knew which treatment they received. This evidence supports targeted practice for a chosen activity. General memory preservation requires a broader outcome. PrAISED, a separate year-long programme in early dementia or mild cognitive impairment, reported a DAD difference of −1.3 points (95% CI −5.2 to +2.6). [GREAT trial report](https://www.ncbi.nlm.nih.gov/books/NBK538650/) · [PrAISED randomized trial](https://www.bmj.com/content/382/bmj-2023-074787)

## Can the model forecast who will meet both goals?

We held out whole participants. Each forecast had only the treatment assignment and baseline Clinical Dementia Rating (0.5 or 1). One ParticleGAN learned the documented joint outcome directly. Another approach multiplied the two component forecasts, which assumes conditional independence. The baselines used Jeffreys-smoothed trial counts. Each half trained the forecast for the other half. Every randomized participant entered this check. Brier scores below average individual squared probability error, with lower values indicating greater accuracy.

| Forecast | Tested in half 0 | Tested in half 1 | All held-out participants |
| --- | ---: | ---: | ---: |
| Training half, arm rate | 0.2304 | 0.2687 | 0.2490 |
| Training half, arm and baseline group | 0.2483 | 0.2969 | 0.2720 |
| Product of observed component rates | 0.2312 | 0.3074 | 0.2683 |
| ParticleGAN fit to joint response | 0.2254 | 0.3016 | 0.2625 |
| Product of ParticleGAN component forecasts | 0.2880 | 0.2852 | 0.2866 |

Neither ParticleGAN approach beat all three frequency baselines in both halves. These checks test prediction within one small trial. Matching an observed response probability does not identify who would benefit more from one treatment than the other. [Held-out probabilities](predictions.csv) · [Predicted and observed arm differences](accuracy.csv) · [Study protocol](PROTOCOL.md)

## Reproduction

The extractor checks the original workbook digest and the first component’s earlier whole-person split. The clinical denominator includes all randomized participants except for the explicitly labeled baseline subgroup. A known failure on either component rules out a joint response even when the other assessment is missing. Sample ranges address missing statuses, and the reported 95% intervals address sampling uncertainty in the difference in documented response. [Workbook extractor](cohort.py) · [Cross-tabulations](patterns.csv)

Run from the repository root in the pinned treatment environment with openpyxl. The first two commands check the study. Pass `--source PATH` to the extractor for an offline copy. The loop checks all three targets from training data with the same ALZ Unified v17 formulation and ParticleGAN 0.16.2. The first component reuses the identical fitted folds from the original single-outcome study. [Training environment](../risk_readout/README.md) · [ALZ formulation](../inputs/formulation.json)

```sh
root=research/replication_priorities
study="$root/paired_rehabilitation"
first="$root/aerobic_rehabilitation"
python3 -B "$study/cohort.py"
python3 -B "$study/evaluate.py" --first-study "$first"
for fold in 0 1; do
  for data in "$first/fold$fold" "$study/fold$fold/second" "$study/fold$fold/both"; do
    for seed in 22 251; do
      python3 -B "$root/participant_decisions/train_profiles.py" primary "$seed" --data-dir "$data" --check-pypi || exit 1
    done
  done
done
```
