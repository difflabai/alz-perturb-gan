# Can we anticipate a decline on patch treatment?

**Keep measuring both cognition and everyday function.** In an open-label study of people with mild to moderate Alzheimer’s disease in South Korea, 81 of 198 participants had stable or better scores on one measure while the other worsened. More baseline features did little to identify who would maintain both. We would drop this prediction rule from consideration for targeting additional assessments.

[Protocol for this reanalysis](PROTOCOL.md) · [Study](https://doi.org/10.1371/journal.pone.0182123) · [Public workbook](https://doi.org/10.1371/journal.pone.0182123.s001) · [Private clarification draft](clarification.md)

**One cohort.** [PR 90](https://github.com/difflabai/alz-perturb-gan/pull/90) already reported that 82 of the 198 participants maintained both scores. [PR 91](https://github.com/difflabai/alz-perturb-gan/pull/91) included a separate randomized comparison. The Korean records also contributed to [exercise transfer](https://github.com/difflabai/alz-perturb-gan/pull/101), [caregiver follow-up](https://github.com/difflabai/alz-perturb-gan/pull/158) and [daily task forecasts](https://github.com/difflabai/alz-perturb-gan/pull/162). Here we check source labels and compare predictions across all 20 held identifier blocks. Count the Korean participants once.

![81 people held one score while the other fell. None of the models reached the within-block ranking target.](joint.png)

## What the scores tell us

The trial planned four weeks at 4.6 mg/24 h of transdermal rivastigmine followed by maintenance at 9.5 mg/24 h, with slower titration allowed. The file does not establish achieved exposure, adherence or which values came from a week 24 visit. The authors used last observation carried forward and reported 176 participants in the per-protocol analysis. We could not identify that subset reliably in the workbook. All 198 rows here are in the authors’ more inclusive efficacy analysis.

| Released outcomes | Daily function held or improved | Daily function worsened |
| --- | ---: | ---: |
| Cognition held or improved | 82 | 39 |
| Cognition worsened | 42 | 35 |

A lower ADAS-Cog score means better cognition and a higher ADCS-ADL score means better daily function in these analyses. There were 19 ties on cognition and 18 on daily function, including two people tied on both. **60 of 198 improved strictly on both.** Small differences can reflect measurement error or practice. Mean changes were −0.49 points (SD 5.78) on cognition and +0.56 (SD 9.28) on daily function. [Counts and changes by MRI group](outcomes.csv)

- Of 300 enrollees, the authors excluded 102 from the efficacy analysis. Counting the absent 102 first as all worsening on at least one measure, then as all maintaining both, puts the fraction maintaining both between **27.3% and 61.3%**. Those are best and worst cases conditional on the 198 released values, including any imputations. They are not confidence bounds for observed week 24.
- Sixty-four people in the file had a recorded event. Of the 82 maintaining both scores, 58 had no event recorded. The paper describes 44 discontinuations among people with adverse events across the study, 36 attributed to skin irritation. It lists events as the reason for 26 of the exclusions from efficacy. These counts refer to different sets. Empty event fields cannot establish tolerability. [Event cross-check](event_audit.csv)
- This study has no untreated arm. In a separate randomized comparison, the 10 cm² patch had a 1.6-point cognitive advantage versus placebo at 24 weeks and fewer reports of nausea than capsules. A second analysis of the same trial reported an advantage in total daily function versus placebo. Those are group effects. They do not show that the 82 people here maintained their scores because of the patch. [Randomized trial](https://pubmed.ncbi.nlm.nih.gov/17380489/) · [Daily function analysis](https://pubmed.ncbi.nlm.nih.gov/21282280/)

## Can baseline features predict both outcomes?

We left out one of 20 identifier prefixes at a time. Their count matches the reported number of centers. Whether each prefix actually denotes a center is unknown. The 18 baseline variables were complete. All seven health history flags were binary. Sex and MRI group were each two-level fields. No event, treatment or follow-up field entered training. Each score below comes from one prediction per person using the other 19 blocks.

| Baseline rule | Pooled AUROC | Within-block AUROC | Brier error ↓ |
| --- | ---: | ---: | ---: |
| Training proportion | 0.320 | 0.500 | 0.248 |
| MRI group | 0.342 | 0.511 | 0.249 |
| Initial cognition and function | **0.602** | 0.600 | **0.237** |
| Above two, age, education, KMMSE and CDR-SB | 0.565 | 0.588 | 0.244 |
| All 18, logistic ridge | 0.564 | 0.596 | 0.249 |
| All 18, random forest | 0.569 | 0.600 | 0.240 |

The training proportion is constant within each test block. When a block with unusually many successes is held out the training rate falls. This can depress the pooled AUROC, so the within-block estimate matters. It compares 720 success–failure pairs in the same block, with half credit for ties. Resampling uses whole blocks, never these pairs as independent observations.

The full logistic model predicted 42.2% preservation on average versus 41.4% recorded. Its within-block AUROC was 0.596 (95% interval 0.497–0.689). At the prespecified 0.5 cutoff it would flag 138 people, of whom 52 held both scores, and miss 30 of the 116 who worsened on either. It missed the 0.70 pooled and 0.65 within-block criteria. The Brier difference versus two scores was +0.0118 (95% interval −0.0030 to +0.0298). Intervals use 10,000 block resamples of fixed predictions. They omit uncertainty from refitting. No advantage over the simpler rule was established.

Training the full model on 6, 13 and 19 blocks reduced Brier error from 0.266 to 0.252 to 0.249. The two-score model scored 0.240, 0.235 and 0.237. Continuous change estimates reinforce the same decision. Relative to predicting zero change, two scores reduced RMSE from 5.78 to 5.54 for cognition and 9.27 to 9.02 for activity. All 18 scored 5.56 and 9.39. Initial values also enter the change calculation, so regression to the mean may explain some apparent predictability. [Learning curves and flags](joint.csv) · [Paired comparisons](paired.csv) · [Continuous outcomes](changes.csv)

## Before merging study tables

Table 1 and the raw workbook agree. Three labels in Table 2 appear displaced. For example, the change in the group with minimal white matter changes appears to be +1.01 on ADCS-ADL, whereas the row labeled ADCS-ADL shows −0.13. The latter agrees with the workbook’s CDR-SB. All seven baseline-to-endpoint differences and direction indicators match for every participant. All published Table 3 counts for MMSE under 20 reproduce. The [row audit](row_audit.csv) maps means and standard deviations in both groups. Treat the mapping as provisional pending confirmation. No reanalysis of the paper’s primary significance test is implied.

A useful next test would compare participants randomized to a patch and a comparator. It would need dose histories, visit and dropout indicators, adverse effects and both outcomes, with site-level validation. A prognostic score trained here cannot choose who should receive which drug. We did not infer patient outcomes from unmatched molecular models.

## Reproduce

Use the parent [environment](../requirements.txt) and run from this directory. Keep the workbook outside the repository. The default commands check the committed tables and image. Append `--write` to the individual scripts to regenerate them. The tests use synthetic examples and aggregates only.

```sh
curl -fLsS 'https://journals.plos.org/plosone/article/file?id=10.1371/journal.pone.0182123.s001&type=supplementary' -o /tmp/rivastigmine.xlsx
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B endpoints.py /tmp/rivastigmine.xlsx
python -B prognosis.py /tmp/rivastigmine.xlsx
python -B plot.py
python -B -m unittest test_patch
```
