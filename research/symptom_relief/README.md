# Does suvorexant improve sleep maintenance in people with Alzheimer’s dementia?

For people with probable mild-to-moderate AD dementia and confirmed insomnia, the four-week trial supports a short-term sleep benefit. Polysomnography showed **28.2 more minutes asleep** than with placebo (95% CI 11.1–45.2) and **15.7 fewer minutes awake after sleep onset** (3.3–28.1). The trial began at 10 mg nightly with the option to increase to 20 mg. Participants had a trial partner and an average of less than six hours’ sleep on the qualifying recordings. These results address insomnia. Whether the benefit persists or improves everyday independence remains open. [Randomized AD trial, Tables 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC7984350/)

## How often did people gain sleep without a fall?

Among people with a week-four recording, 83/135 assigned suvorexant and 62/139 controls gained at least 50 minutes of sleep from baseline. The observed difference was 16.9 more responders per 100 (95% CI 5.1–28.0). Three of 142 treated with suvorexant and none of 143 controls had a reported fall. One fall resulted in an ankle fracture. Somnolence occurred in six versus two. The morning cognitive and psychomotor tests showed no clear difference, and the study did not measure long-term cognitive decline. [Primary trial, Tables 2, 4 and 5](https://doi.org/10.1002/alz.12035)

The paper does not link falls to each individual’s sleep response. Counting all 285 participants, allowing every possible overlap and assigning all missing sleep recordings in either direction gives **10.2 to 20.0 more per 100** with both a 50-minute gain and no reported fall in this sample. Including conservative sampling uncertainty widens the interval to −9.3 to +38.3 per 100. The trial establishes increased sleep time more firmly than the frequency of that combined benefit in future patients. [Counts and bounds](count_results.csv)

## What did earlier insomnia trials predict?

Two independent general-insomnia studies found 26 and 24 fewer minutes awake after sleep onset at month one with their lower-dose regimens. Using the rounded trial estimates and an inverse-variance fixed-effect average gave 25.1 minutes (95% CI 19.1–31.1). Participants in those studies received 15 or 20 mg according to age. In the AD trial, the observed benefit was 9.4 minutes smaller, with a cross-study 95% interval for the difference of −23.2 to +4.3 minutes. The data permit similar effects as well as a smaller effect in the AD setting. [Sponsor monograph, Table 8](https://www.merck.ca/en/wp-content/uploads/sites/20/2021/04/BELSOMRA-PM_E.pdf#page=27) · [Source inputs](source_trials.csv)

The frozen ParticleGAN forecast was 21.0 minutes and included the 15.7-minute result in its central 80% interval. Using half of the earlier effect forecast 12.6 minutes and gave lower absolute error and distributional loss. The model assigned 55.8% of its forecast distribution to an estimate of at least 20 minutes. The actual estimate fell below this analysis benchmark and its confidence interval crossed it. [Forecast scores](scores.csv) · [Threshold results](thresholds.csv)

## Reproduction

The disease-held-out ParticleGAN 0.16.2 models used the ALZ Unified v17 formulation, two variants and seeds 22 and 251. They learned the standardized difference between earlier and later treatment effects from eight trial pairs in the other two diseases. This experiment reuses those frozen distributions. It supplies only the earlier symptom contrast and the precision of each estimate to forecast the later study. Recruitment, severity and treatment are interpreted from the original reports. The model has no features that identify an individual responder. [Protocol](PROTOCOL.md) · [Training data, weights and distributions](../confirmation_drift/README.md) · [Formulation](../patient_outcomes/formulation.json)

All trials were published before this retrospective analysis. The forecast file was committed before the target estimate was entered into the analysis directory. The first three effect columns in the count results report the marginal event difference and its Newcombe interval among assessed participants. The remaining columns address the full randomized or treated arms and incorporate any specified exclusions. The sample bounds allow every feasible assignment of missing responses and, when applicable, unknown overlap with recorded exclusions. The conservative 95% envelope combines those bounds with simultaneous exact binomial intervals for the arms. Repeated endpoints from the same people are dependent.

From the repository root in the treatment research environment, run the following commands.

```sh
python -B research/symptom_relief/analyze.py freeze
python -B research/symptom_relief/analyze.py score
python -B research/symptom_relief/counts.py
python -B research/verify_formulation.py --check-pypi
python -B research/replay_treatment.py
```
