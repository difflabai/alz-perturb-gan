# Did five more drug comparisons reveal a way to preserve daily function?

**Both new picks fell short.** ParticleGAN and CellGemma picked MK-7622 and lanabecestat. Measured and compressed tissue picked the same two drugs. Three other comparisons remain unresolved. The most useful results were about the strength of an existing patch, a difference our model cannot see.

[We also checked why people left](COMPLETION.md). Twelve comparisons with at least two extra exits for adverse events per 100 had no flag from our earlier review.

![Five-drug comparison. MK-7622 and lanabecestat ranked first and second. Neither trial found a clear benefit. Three comparisons were unresolved.](../../../docs/comparators.svg)

[All trial results](comparators/results.csv) · [Serious events and deaths](comparators/harms.csv) · [Who was studied](comparators/population.csv)

## Why we would set both picks aside

| Drug | Daily function compared with placebo | What limits the answer? |
| --- | --- | --- |
| [MK-7622](https://clinicaltrials.gov/study/NCT01852110?tab=results) added to existing treatment | At 24 weeks, 0.06 points better (95% interval −2.42 to 2.54). 119 versus 119 analyzed. | The study stopped after the first stage. [More stopped because of adverse events](https://pmc.ncbi.nlm.nih.gov/articles/PMC6021552/) (16% versus 6%). |
| [Lanabecestat](https://clinicaltrials.gov/study/NCT02783573?tab=results) in mild dementia | At 78 weeks, 2.95 points worse (95% interval −6.49 to 0.58). 369 versus 357 contributed to the model. | Only 28 of 590 and 26 of 562 finished the first period. The [studies stopped early](https://pmc.ncbi.nlm.nih.gov/articles/PMC6902191/). Psychiatric events and weight loss raise concerns. |

Both tests were secondary. For MK-7622, even a baseline assessment alone could count toward analysis. For lanabecestat, a single post-baseline visit was sufficient. The model estimates do not mean all those people completed follow-up. A wide interval is compatible with harm or benefit.

**Three results stay open.** [Donepezil added to Cerebrolysin](https://clinicaltrials.gov/study/NCT00911807?tab=results) had no posted daily-function result. [Pioglitazone](https://pubmed.ncbi.nlm.nih.gov/34146512/) was studied at a low sustained-release dose in high-risk adults without cognitive impairment. Its [48-month row](https://clinicaltrials.gov/study/NCT01931566?tab=results) reports 1,430 and 1,406 analyzed, but only 39 and 40 finished the study and it stopped early. We could not confirm a four-year comparison. In [the atabecestat study](https://clinicaltrials.gov/study/NCT02569398?tab=results), participants and informants gave opposite directions. No rater had priority. The study [stopped over liver safety](https://pubmed.ncbi.nlm.nih.gov/33464300/).

## What a single score per drug misses

* **Two studies favored higher-strength rivastigmine on daily activities.** Both groups still declined in each study. The adjusted differences were below our screening threshold of one fifth of the initial variation among people. The scales, doses, severity and follow-up differ. The trials do not show recovery of lost function.
* [OPTIMA](https://pubmed.ncbi.nlm.nih.gov/22796905/) enrolled people who had declined on the smaller patch. In the blinded 48 weeks, the higher strength preserved [2.2 more points](https://assets.hpra.ie/products/Human/27852/LicenseSPC_PA1390-192-002_16052018145056.pdf#page=10) of instrumental function (95% interval 0.8 to 3.6). Cognition did not clearly improve at that visit. The [nonserious event table](https://clinicaltrials.gov/study/NCT00506415?tab=results) lists nausea in 33 of 280 on the higher strength and 13 of 283 on the lower.
* In [ACTION](https://pmc.ncbi.nlm.nih.gov/articles/PMC4233957/), in severe disease, a different strength comparison gave a 1.2-point difference at 24 weeks (95% interval 0.2 to 2.3). [Serious events](https://clinicaltrials.gov/study/NCT00948766?tab=results) occurred in 82 of 355 versus 74 of 359. Both patch studies carried forward the last observation. The separate [patch versus capsule comparison](https://www.novctrd.com/ctrdweb/trialresult/trialresults/pdf?trialResultId=11845#page=7) had no clear difference. A [donepezil dose trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3068609/) showed the same 1.2-point decline in each group with more nausea and vomiting on the higher dose.

## Did looking at drug targets help?

We recovered 14 of 21 records, including three in an [earlier trial review](../direct_trials/records.csv). None was in the original daily outcome score. Of seven drugs with mapped targets, four missed and three were unresolved. The target rule chose gantenerumab, aducanumab and pioglitazone. The last is unresolved. No method had a verified signal to find. The five small molecules and seven mapped drugs overlap. The two lists must not be added together.

* [Gantenerumab](https://pmc.ncbi.nlm.nih.gov/articles/PMC5723032/) at 105 mg gave no clear functional benefit at week 104. The registry reports a standardized effect size. The questionnaire scores worsened by 4.89 versus 3.59. Imaging showed edema or fluid in 18 of 271 versus 2 of 266.
* In [ENGAGE](https://clinicaltrials.gov/study/NCT02477800?tab=results) and [EMERGE](https://clinicaltrials.gov/study/NCT02484547?tab=results), the planned low-dose aducanumab comparisons each estimated 0.7 points less decline at 78 weeks. Both intervals include zero. Only the larger trial counted in the ranking. Nonserious reports of swelling or fluid on brain scans affected 140 of 549 versus 16 of 540 and 138 of 544 versus 12 of 547. These comparisons do not evaluate higher doses.
* Separating the newly covered parents left four small molecules. MK-7622 missed and the other three lacked usable tests. We kept the two immunoglobulin products separate. Only six versus seven patients contributed to the selected [Octagam comparison](https://clinicaltrials.gov/study/NCT00812565?tab=results). The [other trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC5409846/) pooled two placebo volumes, so the matching control could not be isolated.

**What to check next.** Before extending the model to dose or formulation, require independent daily-function and tolerability measurements for each exposure. The earlier [resveratrol signal](SECOND_GENE.md) remains a secondary finding and needs replication. None of these results supports changing treatment.

## How to read the comparison

Our [original filter](EVERYDAY_PLAN.md) required one readily identifiable placebo. We reviewed every other qualifying trial it rejected at that step. We saved the [study rules](https://github.com/difflabai/alz-perturb-gan/commit/3f9c2339de208c4a51f641e0226d2341a0823d7f) and [one comparison or exclusion per record](comparators_review.csv) before scoring. Then we [froze the choices](https://github.com/difflabai/alz-perturb-gan/commit/e51cabe453262710e1a885311e977761a0a5290b) before collecting the new trial results. This is retrospective. Some results and previous reviews were already known. Publication, missing visits and incomplete reporting can all change the apparent performance.

We used the same [ParticleGAN 0.19.0 training](LABELS.md), measured tissue and compressed control. For small molecules we read Google's [CellGemma](SECOND_GENE_PLAN.md) predictions of increases and decreases in gene activity. We reused matching prompts and ran each of 4 new molecules twice on four inputs. All new vectors matched. The common concentration of 1 µM permits comparison only. The model cannot infer drug levels in a particular tissue, patient dose, treatment order or tolerability. The separate target method uses the size of the RNA change at a drug target. A target can be shared by several treatments and its RNA alone cannot establish the effect of a drug.

We count a signal when a prespecified comparison favors the drug at a two-sided P below 0.05, or with a 95% interval excluding no difference if a P value is absent. We keep reported adjustments. Many tests are secondary, with no correction for multiple comparisons. An unclear result earns no credit and stays separate from a miss. Missing safety information stays missing. We prefer the adjusted treatment test. Our extra intervals use the raw group numbers. [All grading rules](COMPARATORS_PLAN.md) · [Source and arm choices](comparators_choices.csv) · [How we located the right arms](comparators/protocols.csv).

For different comparisons of the same drug we used the largest enrolled study per ingredient. Ranking by trial size uses total enrollment across the study. We used the same number of picks for every method. We report the chance of as many known signals in a uniform sample without replacement and resample related target groups 5,000 times with the picks fixed. The resulting ranges are sensitive to the few groups available. No list had the five signals and five misses required to support a new ranking rule.

[Locked ranks](comparators/list.csv) · [Direct predictions](comparators/pairs.csv) · [Direct grades](comparators/pair_grades.csv) · [Target coverage](comparators/targets.csv) · [Panel sizes](comparators/coverage.csv) · [List results](comparators/summary.csv) · [Paired comparisons](comparators/paired.csv) · [Decision](comparators/decisions.json) · [Trial snapshot](comparators/reports.csv)

## Verify the saved results

Use the [project environment](README.md) in this directory. These checks use the saved responses and require no accelerator.

```sh
export PYTHONPATH=..:../trial_effects
python -B comparators_infer.py --check
python -B comparators_rank.py --check
python -B comparators_read.py --check
python -B comparators_eval.py --check
python -B comparators_chart.py --check
python -B -m unittest test_comparators test_comparator_results
```

To reconstruct the trial assignments, use the [15 December protocol directory](everyday/source.json) described in the [daily study](EVERYDAY.md) as `PROTOCOLS` and the additional results cache as `CACHE`. For a fresh download use `comparators_collect.py "$CACHE" --download` in a separate checkout and an empty external directory. A later snapshot can change results and needs a new review. The archived reports use the registry snapshot dated 18 December 2026.

```sh
python -B comparators_panel.py "$PROTOCOLS" --check
python -B comparators_collect.py "$CACHE" --check
python -B comparators_read.py "$CACHE" --check
```

To repeat inference on the pinned model, use `python -B comparators_infer.py "$GEMMA" --check` with the [same model files and environment](SECOND_GENE.md). [Prompt and replay checks](comparators/diagnostics.csv) · [Input hashes](comparators/inputs.json)
