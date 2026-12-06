# Does telmisartan preserve cognition?

The large randomized studies give little reason to prioritize telmisartan for broad dementia prevention. In PRoFESS, investigators judged 408 of 8,624 telmisartan recipients and 409 of 8,646 placebo recipients to have dementia at the penultimate visit. The difference was 0.005 people per 1,000 evaluated (95% interval −6.34 to +6.35). These participants had a recent ischemic stroke. The assessment describes dementia at a visit and does not establish incident Alzheimer’s disease. [PRoFESS cognitive study](https://pmc.ncbi.nlm.nih.gov/articles/PMC2772657/) · [Recalculated comparisons](cognition.csv)

| Assessment | Comparator | Telmisartan | Comparator events | Difference per 1,000 (95% interval) |
| --- | --- | ---: | ---: | ---: |
| ONTARGET cognitive impairment | Ramipril | 584/7,797 | 652/7,865 | −8.00 (−16.45 to +0.45) |
| TRANSCEND cognitive impairment | Placebo | 239/2,694 | 245/2,689 | −2.40 (−17.72 to +12.92) |
| PRoFESS investigator judgment of dementia | Placebo | 408/8,624 | 409/8,646 | 0.005 (−6.34 to +6.35) |

ONTARGET and TRANSCEND used a composite that included an investigator diagnosis or low MMSE score. Across the median 56-month follow-up, the published odds ratios were 0.90 (0.80–1.01) versus ramipril and 0.97 (0.81–1.17) versus placebo. The crude differences above use the evaluated denominators. [Cognitive assessments in both trials](https://pubmed.ncbi.nlm.nih.gov/20980201/)

### What remains plausible in diagnosed Alzheimer’s disease?

A six-month randomized study of 48 people with hypertension and probable Alzheimer’s reported mean week-24 MMSE scores of 22.0 with telmisartan and 19.5 with amlodipine, and ADAS-Cog scores of 15 and 18. Blood pressure decreased similarly. A separate 20-person trial reported regional cerebral blood-flow differences. SARTAN-AD, an active-comparator trial against perindopril, stopped for poor recruitment after 23 participants and has no posted results. HEART enrolled 61 African American adults with a family history of Alzheimer’s and reported biomarker and imaging outcomes. The narrower question in people who already need blood-pressure treatment merits an independent comparison with maintained daily function as an endpoint. The short, small cognitive studies supply insufficient evidence for switching treatment to preserve cognition. [48-person trial](https://pubmed.ncbi.nlm.nih.gov/23290159/) · [20-person trial](https://pubmed.ncbi.nlm.nih.gov/21929736/) · [SARTAN-AD](https://clinicaltrials.gov/study/NCT02085265) · [HEART](https://clinicaltrials.gov/study/NCT02471833?tab=results)

Telmisartan’s 5 µM signal in the earlier neuronal screen came from Sanfilippo cortical cultures. Neuronal count, astrocyte count and culture impedance moved toward healthy means, but the weakest result changed direction under an alternative reference plate. The assay did not measure brain exposure or daily function in Alzheimer’s. [Screen and reference-plate sensitivity](../../paper_watch/drug_screen/injury_screen/README.md)

### What the model predicted

In PRoFESS only three telmisartan and six placebo recipients had a serious adverse event coded exactly “Dementia”. That difference was −0.30 per 1,000 (−1.03 to +0.37). The primary model forecast 0.57 treated events per 1,000 and the safety table recorded 0.30. Across 16 held-out neurological and psychiatric terms its mean absolute error was 0.38 per 1,000, compared with 0.50 for ridge and 0.52 for assuming equal risk. The model beat the equal-risk forecast in both antiplatelet strata. Using each raw placebo rate without a half-count correction gave errors of 0.389 for the model and 0.527 for equal risks per 1,000. A safety-code forecast cannot replace the much more complete scheduled assessment above. [External event forecasts](scored.csv) · [All comparators](comparison.csv) · [Stratum sensitivity](sensitivity.csv)

### Forecast design and safety

The source data include 211 eligible serious-event terms across 20 training organ systems. The model learned how the telmisartan-versus-ramipril log odds ratio in ONTARGET related to the telmisartan-versus-placebo log odds ratio in TRANSCEND. It excluded this study’s target organ systems and four named harms during fitting. The two ALZ Unified v17 configurations gave the same ensemble forecasts on these inputs. ONTARGET compared two active drugs. TRANSCEND enrolled participants who could not tolerate ACE inhibitors. Differences between their event rates can reflect population as well as comparator. We froze every method’s odds-ratio estimates before scoring them against PRoFESS, a separate post-stroke trial with median follow-up of 2.4 years. These public results were available during design. To evaluate absolute risk, all methods received the same external placebo rate with a half-count correction. A contributing patient may have several event codes. Method rankings are descriptive across terms. [Protocol and comparators](PROTOCOL.md) · [Frozen forecasts](forecasts.csv) · [Source counts](source.csv) · [External counts by antiplatelet stratum](external.csv)

Serious hypotension in PRoFESS occurred in 45 of 10,013 telmisartan recipients and 17 of 10,047 placebo recipients, a difference of +2.80 per 1,000 (95% CI +1.28 to +4.44). Serious hyperkalaemia occurred in 13 and four, respectively, a difference of +0.90 per 1,000 (+0.07 to +1.85). The intervals are unadjusted for multiple endpoints and refer to the trial’s safety population. [Harms and disjoint randomized strata](clinical.csv) · [PRoFESS results](https://clinicaltrials.gov/study/NCT00153062?tab=results)

### Reproduce the analysis

From the repository root, install the reference environment and verify the release. The study replays the fitted weights locally and scores the public counts. To retrain, run `model.py prepare`, then `model.py fit VARIANT SEED` for each primary or challenger setting and seeds 22 and 251 before replaying. To refresh the count tables into a separate directory, run `python research/telmisartan/registry.py OUTPUT_DIRECTORY`. The export selects the randomized arms by exact title and retains separate denominators for every term.

```sh
python -m pip install -r research/patient_outcomes/requirements.txt scipy==1.16.0
python research/verify_formulation.py --check-pypi
python research/telmisartan/model.py freeze
python research/telmisartan/score.py
python research/telmisartan/sensitivity.py
python research/telmisartan/cognition.py
```
