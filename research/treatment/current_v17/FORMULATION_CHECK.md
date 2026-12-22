# Would the cell scores alone have picked galantamine?

**No. Galantamine ranked 13th for four places.** The same four drugs stayed on the list. Only resveratrol had a favorable result, on a secondary measure. Choosing by trial size kept galantamine. Our [separate search that combined several kinds of evidence](PREFERENCES.md) also picked it.

![Galantamine ranked 13 of 39 with ParticleGAN v17 and 12 with v21. Of the five main methods, only trial size picked it.](../../../docs/formulation-check.svg)

**What we’d do.** Keep the daily skills question open. [Longer follow-up favored galantamine](DAD.md), while the [six-month difference](MATCHED_EVIDENCE.md) was small and uncertain. Check how much people can do independently and how many stop because of side effects. This screen cannot establish prevention or recovery.

## What did the four picks show?

Resveratrol passed on a secondary measure and had a safety flag. Nicotinamide missed the test and more people left because of adverse events. Lornoxicam had a flag and no usable result. Latrepirdine was unresolved. [Check the trial records](rank_transfer/trials.csv) before interpreting the scores.

No pick on any of the five lists had two favorable results in this particular trial panel. The [matched six-month studies](MATCHED_EVIDENCE.md) address a separate follow-up question. The search includes compounds that are unavailable for routine use.

## Did matching the Alzheimer’s settings help?

We used [ParticleGAN 0.19.1](RELEASE.md) for both runs. **v17 and v21 are settings inside the same release.** ParticleGAN estimated the gene pattern in tissue. We asked Google’s [CellGemma](SECOND_GENE.md) how each drug might change it. We ranked drugs higher when the prediction pointed away from the disease pattern. This could also reward undoing a useful response to damage.

For the first two controls we used the observed tissue directly or after reducing it to fewer dimensions. Both still use CellGemma. The last row uses only the size of the selected trial. That rule favors medicines that are already well studied. It cannot find a drug without a trial.

| Starting point | Picks in order | Favorable | Missed test | Unclear | Flagged |
| --- | --- | ---: | ---: | ---: | ---: |
| ParticleGAN v17 | nicotinamide, lornoxicam, resveratrol, latrepirdine | 1 | 1 | 2 | 3 |
| ParticleGAN v21 | nicotinamide, lornoxicam, resveratrol, latrepirdine | 1 | 1 | 2 | 3 |
| Measured tissue | scyllo inositol, nicotinamide, lornoxicam, resveratrol | 1 | 2 | 1 | 4 |
| Compressed tissue | nicotinamide, lornoxicam, resveratrol, latrepirdine | 1 | 1 | 2 | 3 |
| Trial size | lanabecestat, elenbecestat, verubecestat, galantamine | 1 | 3 | 0 | 1 |

We used [one result per medicine](preferences/parents.csv) from its largest eligible trial, with the updated checks. A miss means the selected result did not clear our test. **Flagged** means we found a concern to check, including more people leaving because of adverse events. A flag can overlap a favorable result. We assigned these flags ourselves. They say nothing about a regulator’s review status.

**Changing the question and the score separately.** Changing the question alone kept galantamine 13th. Changing the scoring profile alone put it 11th. Using only the first predicted gene put it third. Subtracting the response in reference tissue put it 33rd. The large spread makes the choice of how to read a prediction more consequential than switching the ParticleGAN settings.

**Blood pressure medicines.** None of the 15 choices switched. Both versions favored losartan over lisinopril. The memory comparison in people remained uncertain. We kept the [original prediction and patient comparison](BLOOD_PRESSURE.md) in place.

## How strong is the comparison?

These trials were already known. We saved the [plan](https://github.com/difflabai/alz-perturb-gan/tree/02dbc1c09fcdab958177c6f2fb62c69b7ce65684/research/treatment/current_v17/FORMULATION_CHECK_PLAN.md) before training and the [predictions](https://github.com/difflabai/alz-perturb-gan/tree/9e67cfeb3d3e7bdca939dde52c1d53af89196cd3/research/treatment/current_v17/formulation_check) before joining outcomes. No result passed the [decision rule](FORMULATION_CHECK_PLAN.md) for a distinct advantage over both the measured data and the simpler choices.

| Input | Favorable originally | After checks | Favorable in two or more trials | Correct across families | Within a family |
| --- | ---: | ---: | ---: | ---: | ---: |
| ParticleGAN v17 | 1 | 1 | 0 | 40/49 | 1/1 |
| ParticleGAN v21 | 1 | 1 | 0 | 41/49 | 1/1 |
| Measured tissue | 1 | 1 | 0 | 41/49 | 1/1 |
| Compressed tissue | 1 | 1 | 0 | 41/49 | 1/1 |
| Trial size | 1 | 1 | 0 | 25/49 | 1/1 |
| Only the question changed | 1 | 1 | 0 | 40/49 | 1/1 |
| Only the scoring changed | 1 | 1 | 0 | 42/49 | 1/1 |

Each of the first three result columns counts drugs among 4 picks. The last two columns compare all pairs where one drug passed and one missed the selected test. They share drugs and trials. Trial size found galantamine but only ordered 25 of 49 pairs correctly across families. Measured tissue got 41 right, one more than v17. Only one pair within a family was informative.

[All rankings](formulation_check/ranks.csv) · [All shortlists](formulation_check/summary.csv) · [Family checks](formulation_check/drop_family.csv) · [Blood pressure choices](formulation_check/choices.csv)

## Did the tissue estimates improve?

We refit six models using neurons from the older donor group. In the two 1,000-gene lists, 0 and 2 genes changed membership but the entries at 655 and 685 positions changed. A closer match to the average difference between donors does not tell us whether a person will keep everyday skills. All 47 new questions, including blanks, gave the same recorded predictions on repeat. These questions used drug names and structures at a nominal 1 µM. We subtracted the blank, used the first two prediction positions and balanced increases and decreases. A prompt concentration is no evidence of exposure in people.

| Tissue | Setting | 750 steps | 1,500 | 3,000 | Measured average |
| --- | --- | ---: | ---: | ---: | ---: |
| Brain | v17 | 0.646 | 0.629 | 0.603 | 0.544 |
| Brain | v21 | 0.592 | 0.581 | 0.648 | 0.544 |

Lower means closer to the difference observed in the held-out donors. We averaged predictions from two starts before measuring distance, then averaged distances over held groups. Only compare errors for the same tissue. **The training donors’ average was closer than either model at 3,000 steps.** Extra runs do not add people.

[Donors and distances](formulation_check/held.csv) · [Training curves](formulation_check/curve.csv) · [Question changes](formulation_check/prompts.csv) · [Repeat checks](formulation_check/diagnostics.csv)

## Repeat the checks

Use the [release environment](RELEASE.md) from this directory. Replay the saved predictions offline.

```sh
python -B formulation_infer.py --saved
python -B formulation_rank.py --check
python -B formulation_eval.py --check
python -B -m unittest test_formulation_check
```

To verify the saved fits and rerun CellGemma use the original brain data and shared donor cache as `$SOURCE` and `$CACHE`, a local copy of [the same CellGemma weights](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) as `$GEMMA` and the released 0.19.1 wheel as `$WHEEL`. Retain the original training partitions. Access to the model and source data is separate from the public aggregate results.

```sh
python -B formulation_profiles.py "$SOURCE" "$CACHE" --wheel "$WHEEL" --check
python -B formulation_infer.py "$GEMMA" --wheel "$WHEEL" --prepare --check
python -B formulation_infer.py "$GEMMA" --wheel "$WHEEL" --check
```
