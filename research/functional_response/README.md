# Preserving quality of life in dementia care homes

WHELD tested staff training in person-centred care, tailored social activity and medication review in 69 UK nursing homes. In the published cluster-adjusted analysis, nine-month proxy-rated quality of life improved by **2.54 DEMQOL-Proxy points** relative to usual care (95% CI 0.81 to 4.28). The trial enrolled residents with dementia of several causes. The available measurements support a care-home decision about quality of life and agitation. They do not establish Alzheimer’s-specific slowing of functional decline. [WHELD randomized trial](https://doi.org/10.1371/journal.pmed.1002500)

We counted residents whose recorded proxy score stayed the same or improved. This threshold describes maintenance and gives the same weight to a tie and a large improvement. The two groups had similar proportions among residents with paired scores. [Released participant data](https://doi.org/10.5061/dryad.75373) · [Endpoint and analysis](PROTOCOL.md)

| Nine-month observation | WHELD | Usual care |
| --- | ---: | ---: |
| Randomized residents | 404 | 443 |
| Proxy score maintained or improved among residents with paired scores | 161/259 (62.2%) | 189/312 (60.6%) |
| Functional stage worsened among residents with both broad FAST stages | 78/257 (30.4%) | 85/296 (28.7%) |
| Coded death without a follow-up assessment | 98 | 82 |

The release contains 571 paired proxy scores. It contains 553 paired broad functional stages, matching the size and arm counts of the published follow-up sample. Restricting to residents with both stages and paired proxy scores gives maintenance in 159/252 (63.1%) versus 176/294 (59.9%). The file lacks an explicit nursing-home identifier. The publication supplies the cluster-adjusted uncertainty for its mean outcome. The responder proportions here describe the released residents. [Original trial flow and analysis](https://journals.plos.org/plosmedicine/article?id=10.1371/journal.pmed.1002500) · [Record audit](outcomes.json)

Death can preclude assessment. For a separate composite, count a documented death without follow-up as failure and retain scores recorded before a subsequent death. That leaves 47 WHELD and 49 usual-care residents with unknown response. Allowing every possible outcome for those residents gives a WHELD-minus-usual-care difference from **−13.9 to +8.8 percentage points**. These are bounds within the released sample. The mean trial benefit and this uncertainty about the proportion maintaining quality of life answer different questions. [Death coding and bounds](outcomes.json)

## Predicting response in the intervention arms

We fit each rule on participants who had both a baseline and a follow-up measurement in the comparator arm. We then used baseline measurements to forecast response in each intervention arm. Each participant contributed once to the Brier score, the average squared difference between predicted probability and observed response. Lower scores are better. [Protocol](PROTOCOL.md) · [Baseline groups and fitted probabilities](rules.csv)

| Intervention | Method | Participants scored | Observed response | Predicted response | Brier score |
| --- | --- | ---: | ---: | ---: | ---: |
| WHELD | Overall comparator frequency | 259 | 62.2% | 60.6% | 0.235 |
| WHELD | Comparator frequency by baseline group | 259 | 62.2% | 58.1% | 0.192 |
| WHELD | Unified v17 primary | 259 | 62.2% | 54.9% | 0.225 |
| WHELD | Unified v17 challenger | 259 | 62.2% | 56.6% | 0.226 |

The response frequency in the matching baseline group had the lowest Brier score. The overall usual-care frequency came closest to the average WHELD outcome. The model offers no demonstrated advantage for choosing which residents receive the program. [Held-out scores](scores.csv)

## Reproduce the analysis

From the repository root, install the pinned study environment and replay the saved models and aggregate results. The replay downloads checksummed public records into a local cache.

```bash
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```

To repeat the training for one saved fit, run `python -B research/functional_response/model.py fit primary 22`. Both variants use ParticleGAN 0.16.2, the shared ALZ Unified v17 formulation, seeds 22 and 251, and 3,000 updates. The saved fits record the comparator data digest, learning curve and forecast. Individual trial outcomes stay in the local source cache. [Shared formulation](../patient_outcomes/formulation.json) · [Saved fits](fits/)
