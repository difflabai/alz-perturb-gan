# Can a better microglia model help choose medicines for Alzheimer’s?

**The first check is whether a frozen cell encoder improves predictions for people left out of training.** The paired GAN experiment is running. There is no drug-response prediction in this experiment. Our clinical aim remains preserving memory and everyday independence at a tolerable cost in harms.

## Does the encoder retain information about individual cells?

[We split each nucleus’s recorded molecules into two sets](ENCODER.md). JEPA matched the two halves correctly 84.13% of the time. It beat the neural controls but trailed PCA at 87.68%. PCA also led without the scaling used by the critic.

![JEPA trails PCA by 3.55 percentage points and beats both shuffled targets and reconstruction on the within-cell matching check.](results/pairing.svg)

## A signal we can check now

[We counted CLEC5A in a second human dataset](MARKER.md). In 325 Alzheimer donors, the average share of microglial nuclei with a detection was 12.76%. It was 7.50% in 260 control donors. The difference held up after matching on sex and sequencing depth. Positive readings were about the same size in both groups. The SEA-AD stage averages peaked in the Low group.

![The Low SEA-AD group had the highest detection. PsychAD showed 5.26 percentage points more detection with Alzheimer’s, with a 95% interval of 3.89 to 6.66.](results/marker.svg)

The measurement can help test a population model. It gives us no reason to assume that reducing CLEC5A protects memory. [See the drug studies with patient outcomes](../README.md).

## Can a stage label help on its own?

Across the 37 held-out development donors, a single average beat four stage-specific averages. Splitting by stage increased the profile error by 10.1%. All three training folds chose to ignore stage when allowed to mix the two. [Check the 20,000 label shuffles and the simple predictors](CONTROLS.md).

## How we will decide

* The historical critic already used PCA. Compare a fresh PCA fit and a frozen JEPA fit in the original count generator, with five seeds and 20,000 updates. Replay the archived model separately.
* On 37 development donors use three held-out folds, five seeds, and four critic inputs including raw counts and masked reconstruction. Compare with simple measured means and a predictor that ignores stage.
* Use donor error across 2,000 genes to decide. Require at least 5% improvement over PCA in both designs, stable contrasts, no material stage loss and a win over the relevant controls. The [decision rule](PROTOCOL.md) spells out the thresholds. A failed gate ends the proposed CLEC5A simulation.

[Study plan](PROTOCOL.md) · [Design and scale measurements](ARCHITECTURE.md) · [Marker analysis](MARKER.md) · [Inputs and reproduction](REPLAY.md) · [Additional checks](CHECKS.md)
