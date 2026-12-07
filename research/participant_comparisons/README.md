# Six-month visual recall after metacognitive training

The trial supports testing whether metacognitive training transfers to everyday memory. Among those assessed, 16/21 assigned to training and 10/22 assigned to active cognitive exercises reached the maximum figure-recall score. Group mean ranks were 25.48 and 18.68, reproducing Table 5. The file covers the 45 training completers. The paper reports 50 randomized people, 25 per arm. Counting all 50 preserves a small positive lower bound for this test in this sample. The ceiling limits discrimination. The study did not require Alzheimer biomarker confirmation or establish preservation of independence. An independent trial with a prospectively chosen everyday-memory outcome would change the treatment decision. [Trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC11121656/) · [Participant data](https://data.mendeley.com/datasets/s24bb5p42t/1)

Memory-strategy use increased by at least half a scale point in 11/21 assessed participants after metacognitive training and 5/22 after active exercises. A separate calendar-training trial found a short-term improvement in partner-rated memory activities, with durability uncertain. [Second participant outcome and independent evidence](goal_outcomes/README.md)

## Comparison across randomized arms

Doors and People immediate figure recall at six months (0–36). The treatment comparison uses two different people, one drawn from each arm. A positive net win fraction means more pairs favor Metacognitive training than Active cognitive exercises. The difference is expressed in percentage points. Two deaths tie. A living participant ranks above a deceased participant. The [protocol](PROTOCOL.md) specifies the score difference needed for a win and how missing scores enter the bounds.

| Comparison | Result |
| --- | --- |
| Participants randomized, intervention / comparator | 25 / 25 |
| Participants with a complete score or individually recorded death | 21 / 22 |
| Evaluable pairs, intervention wins / ties / comparator wins | 221 / 166 / 75 |
| Net wins among evaluable pairs | +31.6 points (participant bootstrap 95% interval +1.9 to +60.0) |
| All randomized pairs, fixed intervention wins / ties / comparator wins | 221 / 166 / 75 |
| Comparisons whose result depends on an unobserved outcome | 163 of 625 |
| Full randomized cohort, net win bounds | **+5.0 to +43.0 points** |

The bounds cover feasible completions of the measured trial cohort. Population sampling uncertainty remains. The bootstrap describes only the subset with individually known outcomes. Reusing people in cross-arm comparisons does not increase the participant count.

## Predictions in held-out participants

The actual net win fractions in folds 0 and 1 were +49.6 and +14.5 points. The table uses the same units. Each fold contributed half of the final error. The primary model missed the benchmark for prioritizing external confirmation. The lowest simple-baseline error was 26.28 points.

| Forecaster | Fold 0 prediction | Fold 1 prediction | Mean absolute error |
| --- | ---: | ---: | ---: |
| ParticleGAN primary | -2.5 | +32.5 | 35.04 |
| ParticleGAN challenger | +2.3 | +33.1 | 32.91 |
| Each arm’s empirical distribution | +14.5 | +49.6 | 35.04 |
| Pooled arms | +0.0 | +0.0 | 32.07 |
| Halfway between arm and pooled distributions | +7.3 | +24.8 | 26.28 |

Eight fits used ParticleGAN 0.16.2 and the shared [ALZ formulation](../replication_priorities/inputs/formulation.json). Each arm and setting used 4,096 model draws per seed and fold. Of 65,536 living-score draws, 19,897 fell outside the instrument limits and were clipped before rounding. Draws describe the fitted distributions. Training and validation used different people within the same small trial.

## Reproduce the comparison

Run in this directory with Python 3.11. The first command installs the shared training environment and the reader for the original dataset. Extraction verifies the source SHA-256 and reconstructs anonymous counts by arm and fold. Each fit verifies the installed package sources against the current PyPI wheel and checks the ALZ settings digest. The commands compare against the archived counts, draws and summary by default.

```sh
python -m pip install -r ../replication_priorities/risk_readout/requirements.txt requests pyreadstat==1.3.8 pandas
python -B extract.py
for fold in 0 1; do
  for setting in primary challenger; do
    for seed in 22 251; do
      python -B fit.py "$fold" "$setting" "$seed"
    done
  done
done
python -B score.py
```

[Trial definition](trial.json) · [Fold counts](cohort.csv) · [Results and errors](summary.json)
