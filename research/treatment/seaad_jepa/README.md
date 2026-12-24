# Should we use JEPA to choose Alzheimer’s drug experiments?

**No, based on this benchmark.** A frozen JEPA critic increased held-out gene-profile error by **10.49% versus PCA** and **45.55% versus raw counts** in the three-fold study. Its error exceeded PCA's for every one of 37 people after averaging seeds. A single average of training donors that ignored pathology stage beat every generator.

![Profile error was lowest for a pooled average, followed by a raw-count critic. JEPA briefly beat PCA early in training.](results/benchmark.svg)

We completed 70 new fits, sampled 225 checkpoints and independently checked the scores. The historical model actually used PCA. In a matched rerun on the four previous calibration donors, JEPA raised error by 45.26% versus PCA. It reproduced the CLEC5A direction in four of five runs. Variation in gene contrasts increased in both studies.

**We stopped the proposed CLEC5A simulation.** We have no measured response to an edit or a medicine in these cells. To help decide which medicines deserve further work, a new method would need to predict a measured functional effect at a plausible exposure and beat simpler evidence on held-out compounds. Memory, everyday independence and harms are the outcomes that ultimately matter.

[Research handoff](HANDOFF.md) · [Full benchmark and decision](BENCHMARK.md) · [Why a second encoder matters](GEOMETRY.md) · [Reproduce or audit the scores](REPLAY.md)

[Follow-up review of available medicines](../available_medicines/README.md) covers measured outcomes and harms in Alzheimer’s disease, COPD and osteoporosis.

## Does the encoder retain information about individual cells?

[We split each nucleus’s recorded molecules into two sets](ENCODER.md). JEPA matched the two halves correctly 84.13% of the time. It beat the neural controls but trailed PCA at 87.68%. PCA also led without the scaling used by the critic.

![JEPA trails PCA by 3.55 percentage points and beats both shuffled targets and reconstruction on the within-cell matching check.](results/pairing.svg)

## Did the measured CLEC5A signal survive?

[We counted CLEC5A in a second human dataset](MARKER.md). In 325 Alzheimer donors, the average share of microglial nuclei with a detection was 12.76%. It was 7.50% in 260 control donors. The difference held up after matching on sex and sequencing depth. Positive readings were about the same size in both groups. The SEA-AD stage averages peaked in the Low group.

![The Low SEA-AD group had the highest detection. PsychAD showed 5.26 percentage points more detection with Alzheimer’s, with a 95% interval of 3.89 to 6.66.](results/marker.svg)

The measurement can help test a population model. It gives us no reason to assume that reducing CLEC5A protects memory. [See the drug studies with patient outcomes](../README.md).

## Can a stage label help on its own?

Across the 37 held-out development donors, a single average beat four stage-specific averages. Splitting by stage increased the profile error by 10.1%. All three training folds chose to ignore stage when allowed to mix the two. [Check the 20,000 label shuffles and the simple predictors](CONTROLS.md).

## What this experiment covered

* [Study plan](PROTOCOL.md) and [registered thresholds](results/decision.json). JEPA beat the reconstruction control, passing one of ten conditions.
* [Architecture and compute](ARCHITECTURE.md). We trained a small encoder from scratch on SEA-AD and froze it during generation. Joint training, a pretrained brain encoder and a spatial model remain untested.
* [Measured controls](CONTROLS.md), [the PsychAD analysis](MARKER.md) and [additional checks](CHECKS.md). These studies describe microglia and related perivascular macrophages. They cannot tell us whether reducing a marker helps a person.

Public summaries can be checked with Python 3.11 using `python3 verify.py` and `python3 figures.py --check` in this directory. Model weights, cell profiles, donor records and simulation samples stay outside the repository.
