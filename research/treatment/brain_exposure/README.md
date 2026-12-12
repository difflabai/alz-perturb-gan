# Five high-exposure ranks survived a human check. The estimates were often wrong.

**Use the result for an independent ranking study only.** A structure model trained on 111 animal brain measurements put five of five held-out drugs above a preset human spinal-fluid threshold. Each reference selected three. The estimates were within a factor of three for just **22 of 32** human drugs. The [rule for allocating a neuronal experiment](PROTOCOL.md) required at least 80%, a larger error reduction and positive lower bounds against every comparator. It failed.

## What was tested

We [committed all predictions and picks](https://github.com/difflabai/alz-perturb-gan/commit/0b5b4c1d11741a2714ae8fa79c5703d6aa21d4dd) before extracting the final ratio column of [Fridén et al. Table S5](https://doi.org/10.1021/jm901036q.s001). The human outcome divides unbound cerebrospinal fluid concentration by unbound plasma concentration. The [animal training data](https://doi.org/10.3389/fddsv.2024.1360732.s002) use unbound brain concentration in the numerator. These quantities can differ. They cannot say whether a given oral dose reaches the required concentration in a neuron, whether that exposure is safe, or whether a person retains memory or daily function.

| Rule | Mean absolute error in log10 units | Within threefold | Rank correlation | Ratio ≥0.30 among first five |
| --- | ---: | ---: | ---: | ---: |
| Assume equal free concentrations | 0.508 | 17/32 | Tied | 3 |
| Animal median | 0.425 | 21/32 | Tied | 3 |
| Three nearest structures | 0.460 | 18/32 | 0.248 | 3 |
| Kernel ridge | **0.332** | **22/32** | **0.490** | **5** |

The top five were amitriptyline, thioridazine, tramadol, codeine and bupropion. These are exposure benchmarks, without any selection for Alzheimer’s benefit. Seventeen of the 32 met the threshold, making the probability of five out of five for a uniform draw 3.1%. This descriptive figure does not test superiority to other prediction rules. The two constant baselines follow an arbitrary shared tie break. The nearest-structure list shared only amitriptyline with the model. The model missed the rifampicin ratio by more than a factor of ten.

The absolute error improvement over the best baseline was 0.093 log units (95% interval −0.028 to +0.203, resampling 27 chemical clusters). The first four names had partially visible data during setup. Removing all four left 5/5, with 18/28 within threefold. Excluding close training neighbors left 5/5 and 22/32 within threefold. Retaining the eligible duplicate structure from the [two name conflicts](FREEZE.md) changed error from 0.3317 to 0.3320. With 28, 56, 83 and 111 training compounds the mean errors were 0.375, 0.347, 0.331 and 0.332. More data with the same measurement limitations have no demonstrated decision advantage here.

[All comparisons](comparison.csv) · [Each error flag](by_drug.csv) · [Learning curves](learning.csv) · [Identity checks](FREEZE.md)

## Implications for the neuron work

No human test drug shared a parent connectivity with our 46 [screen and dose entries](candidates.csv). The animal fit already included the connectivity of memantine and digoxin. Their projections are in-sample. The model cannot replace the [human saracatinib concentrations](../README.md) or distinguish a tolerable exposure from a harmful one.

Dichlorophene was the only overlap between the 18 mapped [amyloid hits](../../../paper_watch/drug_screen/amyloid/README.md) and 13 [tau and ATP hits](../../../paper_watch/drug_screen/README.md). Aβ42 was 75% of control at 2 µM with a surviving-cell count of 106%, and 79% at 1 µM without a second survival count. In the [later tau experiment](../../../paper_watch/drug_screen/results/confirmation_subset.csv) one tau Z score was +0.47 and one ATP Z score was −1.37. Both fail the original cutoffs. Keep the [earlier decision to drop it](../../../paper_watch/treatment_harms/REPEAT_HITS.md). Combining two initial screens without their later checks would have nominated a failed control.

## Replay

Obtain [Data Sheet 2](https://ndownloader.figshare.com/files/45445615) as `kp2.PDF` and [the clinical supplement](https://pstorage-acs-6854636.s3.amazonaws.com/4516843/jm901036q_si_001.pdf) as `kphuman.pdf`. Use [the environment](../requirements.txt) with Poppler pdftotext 26.01.0. The scripts check both file hashes. The saved [PubChem identities](pubchem.csv) avoid a network dependency. The optional lookup function in [registry.py](registry.py) gives the source for each query.

```sh
python -B predict.py /path/to/files
python -B evaluate.py /path/to/files
```

Both commands verify the stored outputs. Use `--write` only to regenerate the corresponding tables. The clinical scoring command verifies frozen predictions first.
