# An Alzheimer’s signal repeated in a second brain study

**For future drug screens, compare people of similar ages and keep the measured average as the benchmark.** Sampling older people and balancing the sexes cut ParticleGAN’s error by **12%** in a separate study. The simple average from comparable donors did better still. This gives us a way to test RNA predictions. It does not tell us that a drug protects memory or daily function.

[What fixed the model](LABELS.md) · [All results](shared/summary.csv) · [All older-donor comparisons](shared/older_summary.csv) · [Drug decisions](../README.md)

## The comparison that changed the answer

In [PsychAD](PROTOCOL.md), **76%** of people with Alzheimer’s were at least 80, compared with **37%** of controls. In the [Seattle study](https://brain-map.org/consortia/sea-ad/about-sea-ad), most people in both groups were at least 80. A model can mistake age differences for disease.

We kept the same **48 people in Seattle** for every row below. All were at least 80, including 18 cases and 30 controls. We gave each sex half the weight within each group. We changed only how the training donors in PsychAD contributed to the prediction. “Matched” uses people 80 or older and weights the sexes equally in each group. The model uses the same recipe, initialization and training budget in both rows.

![Error predicting the difference between groups in Seattle. Smaller is better. ParticleGAN improved from 1.48 to 1.30 with matching. The average of matched donors reached 1.25.](shared/older.svg)

| Where the prediction came from | Error in the group difference ↓ | Error across people ↓ | Direction ↑ |
| --- | ---: | ---: | ---: |
| ParticleGAN, all training donors | 1.482 | 3.641 | 0.327 |
| ParticleGAN, matched | 1.298 | 3.500 | 0.439 |
| Measured average, all training donors | 1.464 | 3.453 | 0.344 |
| Measured average, 80 or older | 1.287 | 3.464 | 0.486 |
| Measured average, matched | **1.247** | **3.440** | **0.531** |
| Assume no difference | 1.448 | 3.442 | — |

**What we’d keep.** Comparing the two ParticleGAN fits on the same older people reduced both errors. In Seattle the group error fell by 0.184 (paired 95% interval 0.044 to 0.277) and the distribution error by 0.141 (0.127 to 0.156). Both errors also fell on average for older people left out of training in PsychAD. This passed the [rule for changing how we sample donors](AGE_PLAN.md). Direction agreement on the older PsychAD group actually fell from 0.56 to 0.48. Matching did not improve every measure.

**What we’d keep testing.** The matched averages beat matched ParticleGAN on both measures in Seattle and PsychAD. In Seattle the matched average also beat the unrestricted average on group error, but the improvement in distribution error was small and uncertain (−0.0006 to 0.0256). Keep both measured comparisons in the next screen. Do not promote a drug or claim that age explains the disease difference.

[Paired changes](shared/older_reductions.csv) · [Which tests passed](shared/older_decisions.csv) · [Who counted](shared/older_groups.csv) · [Training differences](shared/older_training.csv) · [Every older-donor score](shared/older_scores.csv)

## How much of the original difference repeated?

We trained on one brain study and checked a different collection from Seattle. Both supplied excitatory neurons from layers 2 and 3 of the same region of the prefrontal cortex. For the primary check we used 21 donors with a consensus Alzheimer’s diagnosis and dementia and 32 controls without dementia. We tested the same predictions again on two overlapping subsets. Here the training donors included **all ages** in every row.

Direction compares the change from controls to cases. A value of 1 means the same direction, 0 means no alignment and −1 means the opposite. These are cosines, not percentages of people classified correctly.

| People in Seattle | Count | Measured training average, with 95% interval | ParticleGAN v21, with 95% interval |
| --- | ---: | ---: | ---: |
| Clinical groups | 53 | 0.355 (0.104 to 0.630) | 0.331 (0.082 to 0.612) |
| Also require high vs low or absent Alzheimer’s changes in tissue | 33 | 0.342 (0.028 to 0.649) | 0.316 (0.004 to 0.633) |
| Age 80 or older, sexes weighted equally | 48 | 0.344 (0.098 to 0.608) | 0.327 (0.081 to 0.596) |

**Some of the direction repeated.** That earned a follow-up under the [rule we set beforehand](SEATTLE_PLAN.md). It did not give us an accurate prediction of the size of the difference. In the 53-person comparison the group error was 1.494 for the measured average, 1.519 for ParticleGAN and 1.501 when we assumed no difference. None of the four new methods beat all five comparisons. The most useful next question is whether changing the reference helps pick compounds that improve a measured neuron outcome without loss of cell health. [Earlier test of tau and cell energy](../wider_tests/README.md)

## How we made the measurements comparable

* **The first attempt stopped.** Seattle lacked 15, 14 and 14 genes across our original 256-gene panels. Each fell short of 95% coverage. We checked both gene names and Ensembl identifiers. The two Seattle files use the same gene list. We kept [the missing entries](shared/absent.csv) and left those original external scores blank.
* **We trained again.** Before seeing any Seattle difference, we [fixed a new test](SHARED_PLAN.md) using 28,112 genes with the same unique name and identifier in both studies. We normalized within that set and chose 256 genes in each training split. All 256 were present in Seattle. We fit the eight coordinates only on training people in PsychAD. We [saved 48 fits](https://github.com/difflabai/alz-perturb-gan/tree/cbc7af9a0a4321f30a69c042ac1ea5e71dcfc46d/research/treatment/current_v17/shared) before scoring and kept both seeds. The matching test changed which training people the model sampled. It kept that same projection.
* **Count people once.** From [the Seattle atlas](https://cellxgene.cziscience.com/collections/1ca90a2d-2943-483d-b678-b809bf464c30), we verified all 341,960 cell records against the primary file. The duplicate view adds no cells. After assay and reference exclusions, 79 donors met the 20-nucleus minimum. Each contributed 64 nuclei to one profile before the clinical exclusions. We used the sum of the raw counts in the chosen genes. In a spot check, metadata totals did not always equal the sums in the raw feature matrix. The two views agreed on cell IDs and reported totals. [Selection and source checks](seattle/receipt.json)
* **Interpret uncertainty narrowly.** All 540 PsychAD donors were left out of training once. The age check used 222 cases and 91 controls there. We averaged seeds then splits, with 2,000 paired resamples of whole people in each comparison. Each Seattle donor got the same resampling weight across the three projections. The first error is the distance between the predicted and measured group differences. The second is the energy score for the predicted distribution of people. These scales depend on the training projection. We held the models fixed. The intervals omit variation from retraining and testing multiple hypotheses. They cannot eliminate age differences within the oldest group, differences in tissue processing, coexisting disease or selection into a brain bank. The anonymous studies cannot be linked at participant level.

[Shared genes](shared/genes.csv) · [Training hashes](shared/inputs.json) · [Internal test](shared/internal.csv) · [Seattle forecasts and scores](shared/scores.csv) · [Comparisons](shared/reductions.csv) · [Decisions](shared/decisions.csv)

## Reproduce

Start with the [CPU environment, PsychAD inputs and splits](RELEASE.md) and [explicit-label replay](LABELS.md). Use Python 3.11. For the public Seattle files we also used pyarrow 22.0.0 and fsspec 2026.9.0 with HTTP support. Set `SRC` to the PsychAD data folder and `SEA` to an empty private folder outside the checkout. The first three commands need only published files. The primary metadata request reads the required parts of the larger public file. Keep the source files and donor matrices outside the repository.

```sh
python -B -m unittest test_seattle test_shared
python -B age_fit.py --lock --check
python -B shared_fit.py --lock --check
python -B seattle_data.py "$SEA" --fetch
python -B seattle_data.py "$SEA" --primary
python -B seattle_data.py "$SEA" --check
python -B shared_data.py "$SRC" "$SEA" "$CACHE" "$SEA/shared" --check
python -B shared_score.py "$SRC" "$SEA" "$SEA/shared" "$CACHE" --check
```

To replay training as well, run the following after preparing the private inputs. The original `seattle_score.py` deliberately stops at the failed coverage check.

```sh
for fold in fold0 fold1 fold2
do
  for seed in 22 251
  do
    python -B age_fit.py --train "$SRC" "$CACHE" --seed "$seed" --fold "$fold" --check
  done
done
python -B shared_fit.py --train "$SEA/shared" --lock --check
```
