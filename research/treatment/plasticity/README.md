# Can a prediction distinguish two neural stimulants from other drugs?

**A chemistry model recognized part of the response. The linked model did not clear the test.** ChemBERTa’s forecast for the tested mixture agreed with measured RNA more than 2,976 of 3,000 alternative pairs. But five replacements for forskolin matched or beat it. Keep that distinction when sharing the result. Only one mixture was measured. None of the 3,000 substitutes has a result in this experiment.

For patients, the more important finding concerns a **different** drug. In [PICASSO AD](PICASSO.md), adding zatolmilast to stable background treatment gave little separation on memory or everyday activity. The culture result cannot overturn the trial.

[Review plan](PROTOCOL.md) · [Predictions frozen before measurement](https://github.com/difflabai/alz-perturb-gan/commit/f2c4f92) · [Substitution question fixed after the first result](https://github.com/difflabai/alz-perturb-gan/commit/28558fb) · [Replay](REPLAY.md)

## What the lab measured

[The human neural culture study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9481914/) combined forskolin and rolipram. They promote cAMP signaling through different mechanisms. One promotes production and the other limits breakdown. The study compared mixed midbrain neurons and astrocytes after 30 minutes of 50 µM forskolin and 0.1 µM rolipram or vehicle. RNA was collected five hours after washout. We analyzed three cultures per condition in [GSE193191](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE193191), excluding three earlier controls. The replicate letters do not establish six independent donors. No single-drug arm, Alzheimer’s deficit, memory test or assay of repair was present.

The supplemental file labeled counts contains fractional values. Totals in the six libraries ranged from 15.61 to 15.95 million. We used the registered log₂(1 + per-million expression) transformation with all rows before mapping 24,963 of 27,914 symbols by exact HGNC names. Of 940 shared neural landmarks 936 were available. Each letter’s response had [cosine 0.32 to 0.62 with the other two](stability.csv). The assay had a measurable response.

## What each forecast captured

The neural progenitor fits used 102, 210 and 380 training drugs with the families of all queries removed. Their **10 µM, 24 h** single-agent data differ markedly from the challenge in timing, dose and cell type. Nothing estimates a pharmacologic interaction. For the main comparison subtract the mean fitted response, center and scale each compound vector, then add them with equal weight. A larger cosine indicates more agreement across genes.

| Input at full training | Cosine | After removing shared activity genes | Allocations matching or exceeding the true one, of 20 |
|---|---:|---:|---:|
| Linked ParticleGAN, CellGemma and chemistry | 0.019 | 0.030 | 4 |
| Linked with measured cell state | 0.018 | 0.029 | 4 |
| Fingerprint | 0.035 | 0.030 | 5 |
| ChemBERTa alone | 0.121 | 0.110 | 1 |
| Measured rolipram in progenitors | 0.016 | 0.001 | 9 |
| Measured (−)-rolipram in progenitors | 0.089 | 0.099 | 1 |
| Activity genes, biology-informed control | 0.240 | — | 1 |

[All predictions](cosines.csv) · [Gate checks](requirements.csv) · [Gene contributions](genes.csv.gz) · [Sample exchanges](allocations.csv.gz)

The primary linked signal had 49.4% directional agreement. It stayed positive when omitting one culture letter but did not exceed its own rolipram component. The [control program](activity.csv) contained six genes. FOS, EGR1 and JUN were on the landmark panel. FOS and EGR1 rose by 2.27 and 1.17 log units while JUN fell by 0.48. ARC, NPAS4 and BDNF also rose outside the panel. We knew the article’s activity finding. We use the control only as a benchmark.

## Does the model need both compounds?

We added this [specificity test](SPECIFICITY.md) after noticing the ChemBERTa result. We kept the response fits fixed. We made **predictions only** on [78 additional drugs](background.csv) with held-out chemistry and compared each hypothetical pair against the one measured response. The table gives the number of substitutions that agreed at least as well as the real mixture. Fewer is better.

| Substitution | Background choices | Linked ParticleGAN | ChemBERTa | ChemBERTa without the three activity genes |
|---|---:|---:|---:|---:|
| Replace both, distinct chemical families | 3,000 | 714 | 24 | 17 |
| Replace forskolin, retain rolipram | 78 | 27 | 5 | 5 |
| Replace rolipram, retain forskolin | 78 | 19 | 1 | 1 |

There are 75 background families. The choices share drugs, RNA and samples. These ranks are descriptive. ChemBERTa cleared 30 of 48 overlapping checks, versus zero for the linked model. **No method cleared all checks.** The chemistry result also had a limitation in the original training context. Its centered prediction for rolipram agreed poorly with the actual progenitor measurement (cosine 0.011). A model can resemble the mixture for reasons that will not persist for a single drug. [All substitution checks](specificity.csv.gz) · [Summary](specificity_summary.csv) · [Progenitor measurements](observed_check.csv)

## What is worth sharing

Ask a neural assay group with archived single-drug and combination measurements whether both ingredients are needed to recover the activity and firing response. A useful replication would separate donors, hold time and exposure constant, and test an independent measure of synaptic function. Report all three predictions alongside the known activity program. Until then, do not rank the replacement compounds as therapies.
