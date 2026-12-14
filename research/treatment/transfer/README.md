# Did the models need an Alzheimer’s profile?

**The apparent success did not depend on a disease-specific profile.** The linked score used donepezil and rivastigmine as references. Its four choices were galantamine, simufilam, rilapladib and piromelatine. Two met their [fixed comparison](../trial_effects/TRIALS.md). Simufilam missed. Piromelatine was unresolved. Replacing ParticleGAN with measured RNA retained the same four picks. Reverting to our original mistaken direction for rilapladib would leave one verified hit.

CellGemma similarity on its own found all three known favorable comparisons among its four picks. It retrieved semagacestat, memantine, galantamine and rilapladib using the **same order** with the reference and the separate ParticleGAN state. Only ten of 13 outcomes were resolved. The fingerprint ranked rilapladib high as well. Matching action also retrieved it, but only through a tie among drugs with no match. Rilapladib has a [signal on one cognitive measure](../trial_effects/README.md) in a vascular subgroup and no demonstrated daily function benefit.

Both references, galantamine and memantine occurred in the earlier tau and viability training set. After excluding the two candidate overlaps there was one known positive in eleven. The full linked rule retrieved it, alongside one unresolved comparison. The assay training contained no patient outcomes. The pretraining sources of the language models may also overlap.

## Same patient outcomes, same budget

[Lists committed before results download](https://github.com/difflabai/alz-perturb-gan/blob/40fa58d/research/rounds/2026-12-12-pretrained/picks.json) · [Protocol](PROTOCOL.md) · [Pairwise scores](pair_scores.csv) · [Drug ranks](ranks.csv)

| Method | Verified hits | Unknown | Hits averaging ties | Average precision |
|---|---:|---:|---:|---:|
| Linked networks | 2 | 1 | 2.00 | 0.806 |
| Use the measured disease profile instead | 2 | 1 | 2.00 | 0.806 |
| ChemBERTa and the tau networks | 1 | 1 | 1.00 | 0.347 |
| CellGemma with separate ParticleGAN | 3 | 0 | 3.00 | 0.639 |
| CellGemma with reference cells | 3 | 0 | 3.00 | 0.639 |
| CellGemma before cell input | 1 | 1 | 1.00 | 0.421 |
| Morgan fingerprint | 2 | 0 | 2.00 | 0.489 |
| Shared target and action | 2 | 1 | 1.50 | 0.533 |
| Generated RNA reversal with separate ParticleGAN | 1 | 0 | 1.00 | 0.610 |

Hit counts use four choices and a fixed order for ties. The fourth column instead divides credit equally at a tie. Average precision uses only resolved outcomes. [The full comparison](comparison.csv) includes the other baselines and the range of paired hit differences under all assignments of unresolved outcomes. The same unknown always receives the same value for both methods. Rows labeled strict sensitivity apply the initial cognitive direction or omit the Bayesian verdict from known results, where relevant. [The linked ranking did not qualify for expansion](decision.csv). This assessment reuses the trial outcomes. It cannot be counted as a new clinical sample.

## What is being transferred?

The [forward pass](forward.py) reads the last CellGemma prompt state, before any output sampling, given the molecular structure, name, constant model concentration and gene ranks. It also captures a control before the cell input. Each vector is compared with its no-compound counterpart. [The chemistry code](chemical.py) adds a pretrained ChemBERTa representation and hidden layers of three neuronal tau and viability networks. We combine ranks within each reference and take the better of the two reference scores. The weights were fixed. No model was updated using clinical outcomes. Similarity to a treatment cannot establish direction, tolerable exposure or net benefit.

The released tokenizer for ChemBERTa failed to preserve the complete molecular notation for 10 of 15 molecules including references. Across all projects this affected 22 of 37 inputs. The [explicit parser](chemical.py) kept whole atom symbols and stereochemical annotations, with zero unknown tokens here. We checked that the original tau predictions are reproduced by the reused network layers.

[Inputs](trial_inputs.csv) · [Chemical checks](chemistry.csv) · [Target and action controls](mechanisms.csv) · [Token hashes](contexts.csv) · [Model details](environment.json) · [Reproduce](../trial_effects/REPLAY.md)
