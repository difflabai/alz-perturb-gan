# Can a cognitive check identify who is losing everyday abilities on rivastigmine patches?

**Keep a direct caregiver assessment in the follow-up.** Among 62 people with probable Alzheimer’s dementia and moderate MRI white-matter changes, 21 lost at least three points on the daily-function scale. A three-point drop on the Korean Mini-Mental State Examination (MMSE) would have flagged only four of those 21. Nine people whose MMSE stayed level or improved lost 5–25 points of daily function. These are paired observations during treatment. The study had no comparison group for estimating how these patients would have done without the patch. [Korean study and participant workbook](https://doi.org/10.1371/journal.pone.0182123)

With 16 expedited caregiver interviews, the prespecified ParticleGAN model found six of the 21 losses. Logistic regression found ten and still missed eleven. A separate randomized dose trial tested a dose change in people already judged to be declining both cognitively and functionally. The higher-strength patch slowed average loss of instrumental activities over 48 weeks, while causing more nausea and vomiting. Eligibility for that comparison required a clinical functional assessment. [Frozen predictions](https://github.com/difflabai/alz-perturb-gan/commit/5c40a03bbdc43155d87ad81772d86bf6cfb00452) · [OPTIMA dose trial](https://pubmed.ncbi.nlm.nih.gov/22796905/)

![Cognitive and functional changes among 62 participants, and documented losses reached by each rule at three interview capacities](function_review.png)

## What did cognition miss?

The South Korean study enrolled 300 people at 20 centers. Both MRI groups received rivastigmine patches, starting at 4.6 mg/24 h with a target of 9.5 mg/24 h. The public efficacy workbook has 136 people with minimal white-matter hyperintensities and 62 with moderate changes. The latter group was held out. Ages ranged from 53 to 89 in the training group. Most of the intended 24 weeks consisted of maintenance treatment, and actual individual delivered exposure was unavailable. The endpoint can be the last assessment carried forward. Our cutoffs of three daily-function points and sixteen interviews are research choices. [Methods and study flow](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0182123) · [Frozen procedure](PROTOCOL.md)

| Cognitive change in held group | People | Any ADCS-ADL loss | Loss ≥3 points | Loss ≥5 points |
| --- | ---: | ---: | ---: | ---: |
| MMSE fell by at least 3 | 9 | 5 | 4 | 4 |
| MMSE fell by 1–2 | 14 | 8 | 8 | 6 |
| MMSE stayed level or improved | 39 | 16 | 9 | 9 |
| Total | 62 | 29 | 21 | 19 |

The nine people with stable or improved MMSE and a three-point or larger functional loss had a median ADCS-ADL decline of nine points. Their caregiver-burden score increased in five, stayed the same in one and fell in three. The workbook records total daily-function scores, so it cannot identify which household activities became difficult. In the training group, 20 of the 96 people with stable or improved MMSE also lost at least three points of function. The MRI comparison uses different people within a single study. [Paired observations](measured_followup.csv) · [Exploratory caregiver-burden check](stable_cognition_losses.csv)

## What did inference add?

We used age, baseline daily function, baseline MMSE and current MMSE change. This is a same-visit decision about whom to interview first. Both the screening information and aggregate published results were available. Individual held functional outcomes were opened after the patient-specific forecasts were committed. The training group contained 33 people with functional loss and 103 others. ParticleGAN learned separate distributions of these four features for the two groups. The primary rule gave observed and generated features equal weight within each group. A second rule used generated features alone. Both retained the observed training prevalence. [Prediction code and model archives](https://github.com/difflabai/alz-perturb-gan/tree/5c40a03bbdc43155d87ad81772d86bf6cfb00452/research/rivastigmine_review)

| Rule for 16 expedited interviews | People with loss reached, of 21 | Missed | Brier score |
| --- | ---: | ---: | ---: |
| Logistic regression, all four inputs | 10 | 11 | 0.2136 |
| Largest MMSE decline first | 8.5 | 12.5 | 0.2206 |
| Lowest endpoint MMSE first | 7 | 14 | 0.2293 |
| ParticleGAN, generated features alone | 8 | 13 | 0.2140 |
| ParticleGAN, equal mix with observed features | 6 | 15 | 0.2342 |
| Observed-feature density alone | 6 | 15 | 0.2374 |
| Uniform allocation, training risk | 5.42 | 15.58 | 0.2332 |

Fractional counts average over tied ranks. The largest-MMSE-decline rule could find eight or nine people depending on tie resolution. The primary model found four fewer than logistic regression (paired person-bootstrap 95% interval −7 to +1). It missed both advancement criteria. At 750, 1,500 and 3,000 updates it found five, seven and six of the 21. Fresh draws found six for the mixed model and nine for generated features alone. With 31 interviews the mixed model reached twelve, and logistic regression fourteen. These results support evaluating simpler prioritization when capacity is constrained. They leave a direct functional history necessary for the patients outside the early group. [Full scores and tie bounds](scores.csv) · [Paired comparisons](paired_bootstrap.csv) · [Individual interview allocations](allocations.csv)

## Which dose decision has randomized evidence?

In OPTIMA, 567 of 1,584 enrolled people entered the randomized comparison after cognitive and functional decline on the standard patch. The trial used investigator judgment of functional decline and an MMSE drop of at least three from baseline **or** two since the previous visit. The Korean workbook supplies a total ADCS-ADL change and one cognitive change from baseline. It cannot reconstruct investigator eligibility or individual response to a different dose. [Original dose comparison](https://pubmed.ncbi.nlm.nih.gov/22796905/) · [Trial methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC4353453/)

| OPTIMA, over 48 weeks after randomization | 9.5 mg/24 h patch | 13.3 mg/24 h patch |
| --- | ---: | ---: |
| Mean change in instrumental daily activities (higher is better) | −6.2 (271 people) | −4.4 (265) |
| Mean change in ADAS-Cog (higher is worse) | +4.9 (268) | +4.1 (264) |
| Nausea in registry adverse-event table | 13/283 | 33/280 |
| Vomiting | 12/283 | 27/280 |
| Weight decrease recorded as an adverse event | 8/283 | 19/280 |

Both dose groups declined on average. From the registered means and standard deviations, the unadjusted difference favored the higher patch by 1.8 instrumental daily-activity points (approximate 95% interval 0.36–3.24). The cognitive difference was −0.8 ADAS-Cog points (−2.12 to +0.52). The primary paper found no statistically significant week-48 cognitive difference. A post hoc analysis found 21/265 on the higher patch and 10/271 on the standard patch had both a four-point cognitive improvement and maintained instrumental function at week 48. In the safety population, the higher strength added about seven reports of nausea and five of vomiting per 100 patients. These are group-level benefit and harm estimates for people meeting the trial's decline criteria. [Registered outcomes and safety](https://clinicaltrials.gov/study/NCT00506415?tab=results) · [Reconstructed contrasts](randomized_dose.csv) · [Post hoc response analysis](https://doi.org/10.1186/s13195-014-0088-8)

## What can be verified in the source?

- **Scale labels.** The Korean workbook's named ADCS-ADL field and Table 1 agree on baseline means of 59.32 and 59.24. Table 2 prints the corresponding baseline and change values in the row labeled CGA-NPI. The next two rows likewise associate another scale's figures with the printed label. We used the named workbook fields and checked every change against endpoint minus baseline. [Cross-check](scale_check.csv)
- **Attrition.** Of 300 enrollees, 102 were absent from the workbook. The authors report 45 withdrawals, 26 adverse-event exclusions, 22 losses to follow-up and nine transfers. The moderate-MRI group contributed 62/94 to the workbook and 54 to the per-protocol analysis. The abstract prints 46 where the main text, Tables 1–2 and the workbook show 62. Even taking the 62 endpoint values as observed, the three-point loss count across all 94 could range from 21 to 53 depending on the 32 absent outcomes. The workbook does not identify which observations were carried forward. [Study flow and efficacy tables](https://doi.org/10.1371/journal.pone.0182123)
- **Tolerability.** In the held group 13 of 62 had an itching flag, seven a rash flag, two a nausea flag and one a vomiting flag. Counts can overlap. In the training group the workbook flags 19 people for itching versus 21 in Table 4. Two additional people have itching in the written adverse-event fields, reconciling the published count. The other selected counts match. The efficacy subset omits people excluded because of adverse events. The randomized safety denominators above are a better source for comparing dose strengths. [Workbook flags, event descriptions and Table 4](safety_text_check.csv) · [Product labeling, Study 2](https://dailymed.nlm.nih.gov/dailymed/lookup.cfm?setid=4ab335d1-19ee-4cd9-9776-8086645d19e4)

## Reproduction

From the repository root, use Python 3.11. The fitter verifies the current PyPI wheel and installed package source, then uses the ALZ Unified v17 settings and seeds 22 and 251. Eight fits reflect two outcome classes, two settings and two seeds. Generated samples add no participants. A second download and refit reproduced every saved array. Prediction also restores the generators and replays independent draws. [ALZ formulation](../replication_priorities/inputs/formulation.json) · [ParticleGAN 0.16.2](https://pypi.org/project/particlegan/0.16.2/)

```sh
python -m pip install -r research/rivastigmine_review/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/rivastigmine_review/fit.py /tmp/rivastigmine --jobs 4
python -B research/rivastigmine_review/predict.py /tmp/rivastigmine
python -B research/rivastigmine_review/score.py /tmp/rivastigmine
python -B research/rivastigmine_review/check.py /tmp/rivastigmine
python -B research/rivastigmine_review/figure.py /tmp/function-review.png
```
