# Does a week-13 decline in daily function identify who still needs help at six months?

In the independent ADEPT exercise trial, **17/21 people (81%) with a week-13 decline in caregiver-rated daily function were still below their own baseline at week 26**. Among those stable or better at week 13, 11/46 (24%) finished below baseline. The exact 95% intervals were 58–95% and 13–39%. Among all 71 people with a checkpoint, assigning either possible outcome to those missing a final assessment puts the two observed-group risks at 77–82% and 22–29%. Five of the 76 randomized people lacked a usable checkpoint. One of those five had a recorded final decline. [Target groups](target_groups.csv) · [ADEPT trial](https://doi.org/10.1371/journal.pone.0170547)

A week-13 decline identified 17 of 28 assessed later declines. Someone with a stable early score could still need follow-up. Both scores compare with the same baseline, so baseline measurement error can affect both. This analysis counted any drop in the percentage of applicable daily activities performed independently. Its clinical importance depends on which activities changed. Across all available final assessments, 12/34 in aerobic exercise and 17/34 in stretching and toning declined. The randomized trial evaluated exercise. Whether acting on an interim score preserves daily independence requires a separate comparison. [Arm counts](target_arms.csv) · [Function and memory outcomes](../paired_rehabilitation/README.md)

The source was a different 30-person home-exercise trial with ADCS-ADL at weeks 12 and 24. Of 26 with both assessments, 12/13 with an early decline and 5/13 without an early decline subsequently finished below baseline. In ADEPT, ParticleGAN assigned an 87% risk to the stable-or-better group. The simple smoothed source rate gave 39% and the target observed 24%. Both models ranked the early-decline group first. With 24 review places, the original numeric change would reach an expected 17.6 documented declines, the binary rule 17.4, and a lottery 9.5. Fractional counts average over ties. [Source trial](https://doi.org/10.1371/journal.pone.0121478) · [Published target workbook](https://dataverse.harvard.edu/api/access/datafile/2970096)

## How accurate were the frozen forecasts?

| Forecast | Risk with no early shortfall | Risk with early shortfall | Brier score | Expected documented shortfalls reached |
| --- | ---: | ---: | ---: | ---: |
| source prevalence | 65.4% | 65.4% | 0.2989 | 9.5 |
| carry forward | 0.0% | 100.0% | 0.2239 | 17.4 |
| source group rate | 39.3% | 89.3% | 0.1917 | 17.4 |
| ParticleGAN primary | 87.1% | 98.4% | 0.4572 | 17.4 |
| ParticleGAN challenger | 88.8% | 93.5% | 0.4669 | 17.4 |

Lower Brier scores indicate more accurate probabilities. We compared forecasts fitted in the source trial against individual outcomes in the separate target trial, pooling rehabilitation arms. The source prevalence also gives the uniform lottery when review places are limited. Missing-outcome bounds in the score table vary outcomes for everyone with a usable checkpoint. These bounds address missingness within the recorded cohort. The primary model failed the prespecified advancement rule. [Protocol](PROTOCOL.md) · [Frozen source forecasts](https://github.com/difflabai/alz-perturb-gan/blob/ec5bfe8adb8dc82bde8ef55867fe4fe61135e635/research/replication_priorities/functional_checkpoint/forecasts.csv) · [Scores and missingness bounds](scores.csv) · [Review yields](review.csv)

## Reproduction

Use the shared treatment environment with pandas, SciPy and openpyxl installed. The development file also requires pyreadstat. Run from the repository root. The first command downloads the original source file if the path is empty. The target command can also download the published workbook when run without `--source`. All input data files have fixed SHA-256 checks. [ParticleGAN environment](../risk_readout/README.md) · [ALZ formulation](../inputs/formulation.json)

```sh
root=research/replication_priorities
study="$root/functional_checkpoint"
python3 -B "$study/development.py" "/tmp/ad_s1.sav"
for setting in primary challenger; do
  for seed in 22 251; do
    python3 -B "$root/participant_decisions/train_profiles.py" "$setting" "$seed" --data-dir "$study" --check-pypi || exit 1
  done
done
python3 -B "$study/forecast.py"
python3 -B "$study/target.py"
```
