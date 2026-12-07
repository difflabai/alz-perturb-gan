# Can dementia severity identify who benefits from supervised aerobic exercise?

In ADEPT, 22 of 39 people offered supervised aerobic exercise and 17 of 37 offered stretching and toning maintained or improved their caregiver-rated daily function score over 26 weeks. The difference in documented response was +10.5 percentage points (95% CI −11.5 to +31.1). The sample is compatible with a meaningful benefit and with a disadvantage. It provides insufficient evidence to allocate exercise places by baseline dementia severity. [Trial](https://doi.org/10.1371/journal.pone.0170547) · [Participant workbook](https://doi.org/10.7910/DVN/ER8ICT) · [Reconstructed arm counts and intervals](outcomes.csv)

The participants had early probable Alzheimer’s disease. The programme targeted 150 minutes of aerobic exercise per week. On the Disability Assessment for Dementia (DAD), we divided the number of activities scored “yes” by the number applicable at that visit. Equal scores count as maintained function, including at the ceiling. The score does not establish whether someone could live independently. Among those assessed at both time points, 22/34 and 17/34 maintained or improved. Five aerobic and three comparison participants lacked a final score. Across all assignments of those eight missing outcomes, the observed sample difference ranges from +2.4 to +23.3 points. This range addresses missingness alone. The confidence interval above also reflects sampling uncertainty for documented response. [DAD scoring manual](https://dementiaresearch.org.au/wp-content/uploads/2016/06/DAD_Manual.pdf) · [Visit processing](cohort.py)

At baseline Clinical Dementia Rating (CDR) 0.5, the counts were 14/24 with aerobic exercise and 14/25 with stretching. At CDR 1, they were 8/15 and 3/12. Among assessed participants, mean DAD change was +0.3 versus −2.5 points at CDR 0.5 and +1.8 versus −8.4 at CDR 1. The trial's repeated-measures analysis found a functional signal and no clear memory or executive-function benefit. Investigators attributed 15 possibly or definitely related events to exercise or testing in the aerobic group and 10 in the comparison group, including one severe event in the latter. The larger DAPA trial compared a different aerobic and strength programme with usual care in 494 people with dementia and found no difference in daily activity outcomes. Replication of daily function and treatment burden would matter more to families than a change in fitness alone. [Paired DAD changes](secondary.csv) · [ADEPT](https://doi.org/10.1371/journal.pone.0170547) · [DAPA](https://doi.org/10.1136/bmj.k1675)

## Would targeting the extra places improve outcomes?

We assumed capacity for half the eligible participants. A uniform lottery gives everyone the same chance. Each learned rule estimated the difference in response between the randomized arms within each baseline group using half the participants. We then applied it to the other half and reversed the roles. Gains below are percentage points of documented response relative to the lottery, with conditional 95% intervals. A tied model implements the lottery exactly. [Frozen protocol](PROTOCOL.md) · [Evaluation counts](cells.csv) · [Offer probabilities, policy values and Brier scores](policies.csv)

| Rule | Train on fold 0, test on fold 1 | Train on fold 1, test on fold 0 |
| --- | ---: | ---: |
| Prespecified clinical rule | −4.2 (−28.9 to +23.9) | +13.3 (−17.6 to +30.3) |
| Training-arm frequencies | −4.2 (−28.9 to +23.9) | −13.3 (−30.3 to +17.6) |
| Primary ParticleGAN, positive draws | −4.2 (−28.9 to +23.9) | 0.0 (lottery) |
| Primary ParticleGAN, continuous score | −4.2 (−28.9 to +23.9) | −13.3 (−30.3 to +17.6) |
| Challenger, positive draws | −4.2 (−28.9 to +23.9) | 0.0 (lottery) |
| Challenger, continuous score | −4.2 (−28.9 to +23.9) | −13.3 (−30.3 to +17.6) |

Group 0 is CDR 0.5 and group 1 is CDR 1. The primary model prioritised CDR 1 in the first direction and tied the groups in the reverse direction. The simple frequency rule lost ground against a lottery in both held-out groups. No targeting rule met the requirement for positive lower limits in both directions. Each interval conditions on that fold’s trained rule and observed mix of patients. The two directions come from the same trial. A population-level treatment effect and a reliable way to choose individual recipients require different evidence.

## Reproduction

Run from the repository root with Python and openpyxl (tested with 3.1.5). The extractor verifies the published workbook’s SHA-256 digest. Use `--source PATH` for a downloaded copy. The results can be checked using the saved probabilities. To refit, use the pinned training dependencies. The trainer verifies the ALZ formulation digest and checks the installed ParticleGAN code against the latest PyPI wheel with `--check-pypi`. Both ALZ Unified v17 variants use 3,000 updates, seeds 22 and 251, and the same eightfold event enrichment followed by a correction to population odds. The development file for each fit contains only its training fold. [Training dependencies](../risk_readout/requirements.txt) · [ALZ formulation](../inputs/formulation.json)

```sh
root=research/replication_priorities
study="$root/aerobic_rehabilitation"
python3 -B "$study/cohort.py"
python3 -B "$study/evaluate.py"
for fold in 0 1; do
  for setting in primary challenger; do
    for seed in 22 251; do
      python3 -B "$root/participant_decisions/train_profiles.py" "$setting" "$seed" \
        --data-dir "$study/fold$fold" --check-pypi || exit 1
    done
  done
done
```
