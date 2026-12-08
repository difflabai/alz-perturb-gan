# Can training records tell us who needs a memory check?

**Keep direct follow-up on the memory a person practised.** In 15 people with Alzheimer’s disease, prioritizing the lowest spontaneous recall scores during training found five of seven later low performers with five assessment slots. ParticleGAN tied that rule. A simple linear forecast was closer to the actual scores, with a mean error of 11.2 percentage points versus 24.4 for ParticleGAN. In a separate app study, all 20 people with MCI due to Alzheimer’s disease recognized more practised than unpractised items. ParticleGAN assigned everyone zero probability of falling below 75% on the practised items. Five people actually did. [Frozen protocol](PROTOCOL.md) · [Held-out results](scores.csv)

![Directly measured personal-event recall and app recognition against held-out forecasts. The shaded area marks the low-score scenario.](memory.png)

## What the forecasts would do to follow-up

Each study contributed five held-out groups. A clinic with one slot per group of three or four people could assess five people in total. The table counts later low performers reached. Fractional counts are expected values when equally ranked people share a slot. Mean absolute error is in percentage points. Brier scores measure error in the predicted probability of a low score, with lower values better.

| Study and rule | Mean absolute error | Brier score | Reached with 5 slots | Reached with 10 slots |
| --- | ---: | ---: | ---: | ---: |
| Personal event, lowest training recall first | — | — | 5/7 | 6/7 |
| Personal event, linear regression | 11.2 | .110 | 5/7 | 6/7 |
| Personal event, three nearest training participants | 15.8 | .089 | 5/7 | 6.5/7 |
| Personal event, training-fold mean | 33.4 | .264 | 2.33/7 | 4.67/7 |
| Personal event, ParticleGAN | 24.4 | .204 | 5/7 | 6/7 |
| App, fewest minutes first | — | — | 0/5 | 0/5 |
| App, linear regression | 9.4 | .174 | 2/5 | 5/5 |
| App, three nearest training participants | 10.4 | .206 | 1/5 | 4/5 |
| App, training-fold mean | 10.0 | .202 | 1.25/5 | 2.5/5 |
| App, ParticleGAN | 10.0 | .250 | 2.33/5 | 4.67/5 |

For the personal event, “low” means spontaneous recall of at most 33% of target details averaged over the available follow-ups. Applying that same cutoff in training would flag seven people, six of whom scored low later. Among the eight above the training cutoff, one later had low recall. This descriptive result supports testing a simple priority rule while continuing to measure everyone in a replication. If the five slots were pooled across all participants, the raw training score reached five of the seven and ParticleGAN reached four.

For the app, the five people below 75% recognition had practised for a median of 147 minutes, compared with 47 for the other 15. Time spent on an adaptive schedule also reflects how someone used it. That association cannot tell us what would happen if someone were assigned more practice. With five pooled slots ParticleGAN reached one of the five low performers and linear regression reached three. The app’s generated outcomes had a median standard deviation of only 2% of the observed training-fold standard deviation across its ten primary seed/fold combinations. In those same combinations, just one of 40 held-out predictor observations fell inside the model’s central 95% interval for minutes spent (20 people assessed under each of two seeds). The individual low-score probabilities were all zero at each of the three checkpoints. The small difference in ranking at five slots therefore provides little basis for triage. [Forecasts](predictions.csv) · [Support diagnostics](support.csv)

Both primary and challenger settings produced the same final score metrics. At 750, 1,500 and 3,000 updates the primary two-seed ensemble reached five event-study low performers at five slots. The two individual final seeds reached 2.67 and 5. In the app study, changing the proportion of generated pairs used for inference from 5% to 1% reduced expected capture from 2.33 to one person. With either 0.25 or 0.34 as the event threshold, observed low counts and five-slot capture stayed at seven and five. App thresholds of 65% and 85% yielded three and twelve low performers, with expected capture of 1.33 and four. [All settings and thresholds](scores.csv)

## What people actually remembered

In the home study, 15 people with Alzheimer’s disease practised recalling three details of a recent personal event in four sessions over two weeks. The same people were asked about a second event that they had experienced but had not trained on. Their mean spontaneous recall was 42.6% in training and 46.6% across the maintenance probes at one week, one month and three months. It was 17.3% on the untrained event averaged across its published probes. That last figure pools phases and comes from the rounded participant rows. The authors print 18% in the group row. Event assignment was quasi-experimental, prompts differed, and the advantage narrowed by three months. Participants’ quality-of-life scores showed no detectable improvement. The pooled maintenance score cannot establish what any one person retained at three months. [Participant data](event.csv) · [Small and Cochrane, Table 4 and Figure 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC7174872/)

In the app study, 20 people with MCI due to Alzheimer’s disease spent four weeks practising a subset of names and facts. Celebrity items were assigned randomly within person and geography facts were counterbalanced. On the first four-choice test, studied and unstudied items averaged **80.7% and 54.0%** correct. All 20 people had a positive difference. The mean paired difference from the rounded rows was **26.7 percentage points** (participant-level paired t interval 21.0 to 32.4). The authors’ printed change column differs from subtraction of the rounded scores by up to one percentage point. The first test was completed a mean 3.38 days after practice ended across the full study. Individual scores for the second test about a week later were unavailable in Table 2. Two sets of items per person provide 20 paired comparisons. [Participant data](app.csv) · [App study, Methods and Table 2](https://doi.org/10.2196/51943)

The practical target is the memory or activity the person wants to retain. In the separate randomized GREAT trial, individualized rehabilitation improved participant-rated attainment of chosen goals by 1.58 points on a 0–10 scale at three months compared with usual care (95% CI 1.27–1.90). That trial included early Alzheimer’s, vascular and mixed dementia. Its outcome was specific to the selected goals. Neither memory dataset here measures preserved everyday independence or establishes the value of a booster for someone with a low score. [GREAT randomized trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/)

## Reproduction

The split, cutoffs, settings, readout and appointment budgets were committed before fitting. The sources and some study-level findings were public during design. Each person was held out once from all fitting and standardization. The app table orders participants by the published studied–unstudied difference. Taking every fifth row therefore distributes that ordering across folds. These simulated appointment groups do not represent clinic queues. We include the corresponding whole-cohort rankings as a sensitivity. Neither study provides independent external validation of its rule. [Protocol](PROTOCOL.md) · [All participant forecasts](predictions.csv) · [Model scores](scores.csv) · [Generated coverage](support.csv)

From this directory use the [pinned ALZ model environment](../../requirements.txt) with pandas, SciPy, lxml and Matplotlib. The source reader downloads and checksums both primary articles. The batch command checks the latest PyPI wheel and the imported source before starting both model settings, both seeds and all folds. Use `--write` to regenerate the corresponding archives or tables. The default commands below verify the archived results. The last command writes a separate copy of the figure.

```bash
python source.py /tmp/alz-memory-sources
python run_fits.py --jobs 4
python observed.py
python forecast.py
python score.py
python diagnostics.py
python verify.py
python figure.py /tmp/alz-memory-follow-up.png
```
