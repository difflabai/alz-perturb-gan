# Did JEPA improve ParticleGAN?

**The frozen JEPA critic increased error by 10.49% compared with PCA.** We trained 70 ParticleGAN models on human brain cells, including 20 with JEPA. A simple average of the training donors predicted gene activity in held-out donors best.

![Error was 0.17892 for the overall average, 0.19264 with raw counts, 0.19701 for stage averages, 0.25378 with PCA, 0.28039 with JEPA and 0.30049 with reconstruction.](../../../docs/jepa.svg)

This test asks how well a model reproduces gene activity in people it did not train on. The data contain no response to an experimental gene edit or drug. The model passed only one of ten checks, so we stopped before simulating a change to CLEC5A.

## What did we actually train?

The [original Alzheimer’s study](https://difflab.ai/news/alz-particlegan/) generated populations of cells. A second network, called a critic, learned to tell generated populations from real ones. We changed which measurements the critic saw. We kept the generator working in gene counts.

We borrowed an idea from [VC-JEPA](https://github.com/WeiminWu2000/VC-JEPA) and trained a smaller encoder from scratch on SEA-AD brain data. We masked 40% of each cell’s inputs. The network learned both to reconstruct the missing values and to predict a representation of the full observed cell. We froze that encoder while training ParticleGAN. We used none of the pretrained blood weights.

| Critic input | Original design | Three folds | New fits |
|---|---:|---:|---:|
| Frozen JEPA | 5 | 15 | **20** |
| Principal components (PCA) | 5 | 15 | 20 |
| Raw counts | — | 15 | 15 |
| Masked reconstruction | — | 15 | 15 |
| **Total** | **10** | **60** | **70** |

The original training panel contained 14,762 cells from 33 donors and 2,000 genes. The historical comparison used ParticleGAN 0.9.7 for 20,000 updates per fit. The wider comparison used 0.20.0 with the unified_v17 model for 3,000 per fit. Across **380,000 training updates**, we used five random seeds for each method and split. We also evaluated five archived models, separately from the 70 new fits.

[Training records and checkpoint hashes](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/results/training.csv) · [Architecture and compute](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/ARCHITECTURE.md) · [Reproduction instructions](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/REPLAY.md)

## What went wrong?

In the wider comparison we split 37 development donors into three groups. Each group took a turn as the test set while the other two supplied training data. We measured errors in gene expression outside the encoder and weighted the four pathology stages equally. The original critic already used principal component analysis (PCA). We included a raw-count critic in the wider test too.

* **JEPA lost to PCA for all 37 people** after averaging seeds. The 95% interval for the relative increase in error was 9.36% to 11.72%, with the trained models held fixed. Error was 45.55% higher than with raw counts. The raw critic had a wider input layer.
* **Variation increased.** Estimates of the difference between high pathology and no Alzheimer’s varied 2.66 times as much across seeds as with PCA. The historical rerun also favored PCA. The four historical evaluation donors were part of the wider study. The separate sealed cohort stayed closed.
* **The choice of evaluator mattered.** When the encoder that guided training judged its own generator, the populations looked close to real training cells. With the very same generated cells, a separately trained JEPA encoder preferred the PCA generator. That helps explain why a good training score can be misleading.

JEPA did beat a network trained only to reconstruct hidden values, reducing its error by 6.69%. That gain fell short of the benchmark requirements.

The overall average cannot tell us how disease stages differ. Its success on whole profiles tells us how much the more complex models still have to improve. [Full benchmark](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/BENCHMARK.md) · [Independent encoder check](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/GEOMETRY.md) · [Predefined criteria](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/PROTOCOL.md)

## What survives for CLEC5A?

Four of five fresh JEPA runs and four of five fresh PCA runs reproduced higher CLEC5A with high pathology in the original design. All five archived models had agreed. In [another human cohort](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/MARKER.md), the average share of microglial nuclei with detectable CLEC5A was 12.76% in the Alzheimer’s group and 7.50% among controls. We do not know whether reducing it would preserve memory.

## What could change the treatment decision?

Our [earlier drug search](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/current_v17/MATCHED_EVIDENCE.md) picked galantamine. In a separate [52-week UK trial](https://pubmed.ncbi.nlm.nih.gov/12875613/), both groups lost daily skills. Galantamine averaged **0.21 points less loss than donepezil** on the 60-point Bristol scale. Our approximate 95% interval, −1.80 to +2.22, spans no difference. Only 149 of 188 people in the sponsor’s breakdown completed the trial. [Check the four different denominators](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/direct/UK.md).

Keep standard oral donepezil as a low-cost research reference. The useful follow-up is whether people can keep taking either medicine and retain more daily skills when patient costs are comparable. The trial did not establish that one is better. [Direct comparisons and prices](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/direct/README.md) · [Prevention](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/PRESSURE.md) · [Resveratrol safety](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/tolerability/RESVERATROL.md)

Before giving a model a role in choosing medicines, we would require it to predict measured function at tolerable exposure for drugs held out of training and beat a simple evidence-based comparison. That question remains open.

[Read the three-disease handoff](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/HANDOFF.md) · [Review of available medicines](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/README.md)
