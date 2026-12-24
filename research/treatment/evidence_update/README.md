# Did JEPA improve ParticleGAN?

**A simple average predicted gene activity best.** We trained 70 ParticleGAN models on brain cell data. The 20 that used JEPA tested a new way of judging simulated cells. In the comparison across 37 people, JEPA increased error by 10.49% relative to our usual method, PCA.

![Error was 0.17892 for the overall average, 0.19264 with raw counts, 0.19701 for stage averages, 0.25378 with PCA, 0.28039 with JEPA and 0.30049 with reconstruction.](../../../docs/jepa.svg)

The model passed only one of ten checks. We stopped before simulating a change to the gene CLEC5A. To compare medicines, we looked at [daily skills measured in a clinical trial](#how-we-checked-the-trial).

## How we checked the trial

We wanted to know which medicine helped people stay independent longer. Our earlier search picked galantamine from studies against placebo. We then looked for a trial that compared it directly with donepezil, a low-cost alternative.

1. **Look for a direct comparison.** In a [one-year UK trial](https://pubmed.ncbi.nlm.nih.gov/12875613/) people were assigned to one of the two medicines at random. Both groups received active treatment. This comparison cannot say how either group would have done without treatment.
2. **Check the arithmetic.** On the [Bristol scale](https://www.ncbi.nlm.nih.gov/books/NBK556560/table/appg.tab3/?report=objectonly), a higher score means more difficulty. The average increase was 2.67 points with donepezil and 2.46 with galantamine. Subtracting gives 0.21 points in favor of galantamine. Our approximate 95% interval runs from a 1.80-point advantage for donepezil to a 2.22-point advantage for galantamine. Either could be better.
3. **Find out who was missing.** The sponsor counted 149 people who finished out of 188 assigned. The abstract and other reports use different totals. We [traced all four counts](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/direct/UK.md) and checked how much extra decline among people who left could change the answer.

[See the numbers](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/direct/function.tsv) · [Repeat the calculation](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/direct/METHODS.md)

## How we tested the models

We wanted to know whether computer-generated brain cells could help us choose medicines to study. First we asked an easier question. Could a model predict gene activity in cells from someone it had never seen?

**ParticleGAN** creates groups of simulated cells. **JEPA** learns a short description of a cell by predicting what its activity looks like when some measurements are hidden. We tried using that description to judge how realistic the simulated cells looked. Twenty of our 70 training runs used it.

We set aside different people for testing. In the comparison across 37 people, a single average of the training group gave the best prediction. With JEPA, the average error was **10.49% higher** than with the older method of summarizing gene activity, called PCA. We dropped the planned gene simulation. The patient results above came from the trial.

## What did we actually train?

In the [original Alzheimer’s study](https://difflab.ai/news/alz-particlegan/), a second network called a critic learned to tell generated cells from real ones. We changed which measurements the critic saw. The generator still produced gene counts.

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

**Keep oral donepezil as the low-cost research comparison.** The [other direct trials](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/direct/TRIALS.md) do not give a consistent advantage to galantamine. A separate US study recorded cost as one reason people stopped treatment. We need better follow-up before deciding whether price explains the difference.

First seek the missing daily skills measurements and reconcile the withdrawal counts. Then compare both medicines at the same cost to patients for a year. Track daily skills, side effects and who keeps taking treatment. A repeatable advantage in daily skills with tolerable harms could change the research choice.

[Direct comparisons and costs](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/direct/README.md) · [Prevention](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/PRESSURE.md) · [Resveratrol safety](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/extension/tolerability/RESVERATROL.md)

Before giving a model a role in choosing medicines, we would require it to predict measured function at tolerable exposure for drugs held out of training and beat a simple evidence-based comparison. That question remains open.

[Read the three-disease handoff](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/seaad_jepa/HANDOFF.md) · [Review of available medicines](https://github.com/difflabai/alz-perturb-gan/blob/main/research/treatment/available_medicines/README.md)
