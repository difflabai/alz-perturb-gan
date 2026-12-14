# Does a repeatable dose prediction identify a useful p38 inhibitor?

**No additional reason to advance either drug at low brain exposure.** We could often match an RNA prediction to the drug and concentration that produced it. The predictions failed to identify the better of two responses in the earlier rat screen and failed a separate check in human cells. Keep the [measured results](../README.md) as the reason to investigate the mechanism. There is no evidence here for preserved memory, function or safety.

## What was predicted

We used [Google CellGemma E4B and its Tahoe decoder](https://huggingface.co/google/cellgemma-e4b) on three [cortical neuron profiles](../../../current_v17/FULL_RNA.md) from a 540-donor analysis. We subtracted two blanks and tested responses against each matching fold’s Alzheimer’s contrast. The contrasts included measured averages, an empirical estimate and both conditional and separate [ParticleGAN 0.18.0 ALZ Unified v17](../../../formulation.json) estimates. The three profiles have overlapping training data. The three sampling seeds provide no new biological replication.

The [fixed plan](PROTOCOL.md) uses eight active prompts plus two blanks in each of nine batches. At **2 nM**, the low neflamapimod comparison is close to a small CSF sample mean. The same number for losmapimod is hypothetical. [Plasma, estimated brain and cell culture concentrations](../README.md) cannot be interchanged.

| Test | Original responses, 8,192 token cap | Equal length diagnostic |
|---|---:|---:|
| Exact drug and concentration among eight | 48/72 | 62/72 |
| Correct concentration within losmapimod | 35/36 | 36/36 |
| Correct concentration within neflamapimod | 21/36 | 26/36 |
| Active settings above blank noise in ≥6 of 9 batches | 6/8 | 8/8 |
| Disease directions agreeing with the rat order at 1 µM | 0/4 | 0/4 |
| High concentration comparisons passing the human protein test | 0/560 | 0/560 |

At 2 nM and 34 nM, neflamapimod exceeded the blank distance in only 3/9 and 5/9 batches respectively. All three folds distinguished both drugs’ highest and lowest settings above chance. The full distance between those extremes exceeded the blank difference in 8/9 losmapimod and 9/9 neflamapimod batches. Retrieval uses one omitted seed at a time. It measures model consistency.

**Why check length?** Of 90 outputs, 54 reached the cap, including 49/72 active ones. After inspecting the results, we [recomputed the decoder inputs](length_control.py) with just the first 250 recognized signed genes of each response and blank. The shortest original had 252. The improvement in identification did not carry over to the biological comparisons. This sensitivity analysis never replaces the original predictions.

## Independent outcomes

In the [rat culture screen](../../README.md), losmapimod passed in three later runs and neflamapimod in two. All four projections ranked neflamapimod higher at 1 µM, including both generated directions. Two drugs and a one-run difference are weak evidence for a true ordering. [Full rankings and omissions](rat_order.csv)

We then compared RNA with the measured phosphoprotein response to **losmapimod** in [3D human cultures](https://doi.org/10.1016/j.neuron.2024.10.029). Positive cosine indicates agreement in direction. The losmapimod prediction at the nominal study level of 20 µM did better than the corresponding neflamapimod prediction on this readout, yet both values were negative. There is no measured neflamapimod proteome in this comparison.

| Predictor vs drug minus vehicle in Aβ42-H | Median centering | Quantile normalization |
|---|---:|---:|
| Losmapimod 20 µM | −0.0194 | −0.0209 |
| Neflamapimod 20 µM | −0.0400 | −0.0513 |
| Direct cortical direction toward control | +0.0941 | +0.0799 |
| Losmapimod 2 nM | +0.0137 | +0.0034 |

The 5AA and 6AA protein lists gave the same results on the 1,587 common genes. The interaction comparing the drug effect in Aβ42-H to its effect in nonpathogenic cells was negative for the 20 µM prediction under both normalizations. There is only one treated nonpathogenic control. The 560 checks are overlapping combinations of two peptide filters, two normalizations, ten channel choices, keeping or dropping two target proteins and seven prediction choices. They are sensitivity checks of a single study. They cannot establish treatment failure.

Agreement between 2 nM predicted RNA and the high-concentration protein response was positive in 464/560 checks. The 2 nM prediction also had to point toward control. It did so in **0/18** direct and **7/18** conditional projections across profiles and omissions. No low-dose human protein result was measured here. To change the decision we would need evidence of active exposure, viable human neurons and preserved function at that level.

[Prediction settings](panel.csv) · [Coverage](draw_quality.csv) · [Retrieval](retrieval.csv) · [Dose span](dose_noise.csv) · [All protein comparisons](protein_cosines.csv) · [Decision](decision.csv) · [Equal length](short_protein.csv)

## Replay

From this directory use the [project environment](../../../requirements.txt), the pinned model snapshot in [generate.py](../../../generate.py) and the [Table S8 archive](../README.md#replay) in `$PROTEIN`. Inputs and prompts are checked by hash. The default commands verify the stored results. To generate fresh responses in a separate checkout, move its draws aside and run `python -B p38_inference.py --generate --write --device cuda:0` on a suitable GPU. Hardware can change samples.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B p38_inference.py
python -B comparison.py "$PROTEIN"
python -B length_control.py "$PROTEIN"
python -B -m unittest -v test_p38 test_length_control
```
