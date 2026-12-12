# Can we choose an sEH inhibitor from RNA predictions?

**The [EC5026 mouse learning curve](share.md) merits replication. The RNA comparison gives no basis for selecting a different inhibitor.** In the primary 320-token test against independently measured human neuron RNA from one person's cell line, only AR9281 ranked above its matched weak comparator. EC5026 came third, one place behind its comparator. No model met the [advance rule](PROTOCOL.md). Keep human central target engagement, tolerability and neuronal function open. The [animal analysis](MOUSE.md) and the [human records study](../claims/README.md) answer separate questions.

In [270 longer outputs](EXTENDED.md) the measured allele comparison again ordered 10 of 16 inhibitor-versus-weak pairs correctly. EC5026 fell from third to fifth. One bone-cell comparison gave **15 of 16**, but this fell to 12 of 16 when all rules used the same genes. TPPU deserves a check against measured activity. No model choice was stable across the required profiles.

The [human exposure calculation](WINDOW.md) puts the model’s 100 nM challenge in perspective. Even the higher of two structure-based estimates gives only 4.22 nM of free parent drug at the peak. Human central measurements would decide this question.

## Test against a measured effect

We [committed the predictions](https://github.com/difflabai/alz-perturb-gan/commit/22d3da9) before reading the [Fig. 4i response values](https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-026-02472-0/MediaObjects/41593_2026_2472_MOESM6_ESM.zip). The [study](https://doi.org/10.1038/s41593-026-02472-0) compares EPHX2 A/A with G/G in neurons derived from a person with Alzheimer’s disease. It reports lower EPHX2 protein for A/A. The corresponding RNA entry is **+0.751 log₂**. RNA and measured protein can differ. Neither the allele nor its RNA signature is interchangeable with acute enzyme inhibition.

All 16,224 symbols entered the analysis, including genes without significant changes. Over 14,974 shared genes, mean cosine with the allele response was +0.0087 for the four reference inhibitors versus +0.0071 for the four weak controls. Rank concordance was 10 of 16 between-group comparisons (AUC 0.625), tying both the chemistry and trained tau/ATP baselines. Half of all matched swaps did at least as well. Leaving out AR9281 or its comparator reduced AUC to 0.50. All reference drugs had positive scores in each profile. The weak controls did nearly as well. [Scores](allele_matches.csv) · [Ordering](allele_ranks.csv) · [Swaps](allele_ordering.csv) · [Omissions](allele_omit.csv)

The variant's RNA changes had a cosine of −0.013 to −0.005 with the control-minus-AD cortical difference across 15,217 shared symbols, close to zero in all three folds. Over just 111–116 shared high-variance genes per fold, the empirical and generated projections gave positive values. These comparisons use different gene sets. The results cannot establish broad reversal of the cortical difference, let alone preservation of memory. [Direction by fold](allele_disease.csv)

## Could structure and a disease reference find the known inhibitors?

We masked each drug name, gave CellGemma only the chemical structure for identity, and fixed nominal exposure at 0.1 µM. The four weak controls come from 222 possible parents with human sEH binding IC50 at least 10,000 nM. Tanimoto similarities within pairs were only 0.28 to 0.50. This is a small test of separation. A weak sEH result does not exclude other biological activity. One TPPU reading of 1,900 nM disagrees with other readings of 3.5–12.8 nM. [Panel](panel.csv) · [Binding data](binding.csv) · [Trained tau/ATP outputs](tau.csv)

Each cell gives **wins over the matched weak comparator out of four** and the AUC over all 16 comparisons. For disease and maturation, positive scores mean movement opposite the reference relative to two blank predictions. The allele score above instead measures agreement with the change.

| Human source | Direct | Empirical projection | ParticleGAN 0.18.0 Unified v17 | Repeat identity |
| --- | ---: | ---: | ---: | ---: |
| Cortical neurons | 2 · 0.69 | 2 · 0.63 | 3 · 0.75 | 72/72 |
| COPD airway basal cells | 1 · 0.50 | 2 · 0.50 | 2 · 0.44 | 79/96 |
| Osteoclast profiles | 2 · 0.56 | 3 · 0.75 | 3 · 0.56 | 31/48 |

The neuronal v17 ordering won only two pairs consistently across all profiles. The mean reference score was negative in every neuronal profile. Both simple chemistry and the trained tau/ATP networks won two of four pairs. All eight tau margins were negative. Each retrieval compares one generation with the other seeds for that same profile. These repeat counts give no additional biological samples. Each disease had a different number of profiles and a different training cohort. [Ranking](ordering.csv) · [Individual scores](ranks.csv) · [One-drug exclusions](omit.csv) · [Repeat matches](retrieval.csv)

EPHX2 ranked between 8,921 and 11,737 in the input profiles. Neither the top 1,000 input genes nor the mean-shifted prompts included it. Four generated texts mentioned it, all for airway blanks or a weak comparator. All 270 generations hit the 320-token ceiling. The primary comparison is therefore limited to prefixes. [Coverage](expression.csv) · [Lengths](draw_stats.csv)

## What if each disease group has its own generator?

We kept all 216 short CellGemma responses fixed and replaced the disease direction with the one from [separate ParticleGAN fits](../current_v17/SEPARATE.md). We also checked that the direct and empirical scores, retrieved identities and token counts matched the original run. This is a secondary analysis of the same molecules and profiles.

| Cell type | Pair wins out of four | AUC | EC5026 rank out of eight | Lowest EC5026 score across profiles |
| --- | ---: | ---: | ---: | ---: |
| Neuron | 2 | 0.625 | 1 | −0.011 |
| Basal airway | 2 | 0.688 | 7 | −0.160 |
| Osteoclast model | 3 | 0.750 | 2 | +0.015 |

EC5026 rose from [second](ranks.csv) to [first](independent_ranks.csv) in the neuronal disease comparison but still had a negative score in one profile. In the independent allele comparison its rank stayed [third](allele_ranks.csv) because no disease reference enters that score. Across the three separate neuronal contrasts the measured allele response gave cosines of +0.010 to +0.058 on 111–116 genes. On the much larger shared gene set, direct cosines stayed slightly negative. This sensitivity and the held-participant errors make the revised ordering unreliable.

[Reference hashes](independent_inputs.csv) · [Measured allele and disease](independent_disease.csv) · [All projected scores](independent_projections.csv) · [Ordering](independent_ordering.csv) · [Ranks](independent_ranks.csv) · [Omissions](independent_omit.csv)

## Treatment consequences

* **Alzheimer’s.** Replicate change over repeated trials with baseline performance, prespecified attrition handling and measured central engagement. In humans, establish the relation between active exposure, enzyme activity and neuronal function before inferring cognitive benefit. [Exposures and functional results](MOUSE.md)
* **COPD.** [GSK2256294 vascular data](https://pubmed.ncbi.nlm.nih.gov/27884766/) are from overweight smokers. The basal predictions ranked it last by v17. Neither observation answers the question of barrier integrity and clearance in smoking-related COPD. Give [the ACY-1083 comparison](https://github.com/difflabai/copd-perturb-gan/pull/120) priority for these readouts.
* **Osteoporosis.** EPHX2 RNA is present in the [human bone profiles](https://github.com/difflabai/osteoporosis-perturb-gan/blob/2a4e7b5/research/treatment/ffar4/README.md). [Mouse osteoclast](https://pubmed.ncbi.nlm.nih.gov/41763174/) and [systemic data](https://pubmed.ncbi.nlm.nih.gov/41265499/) motivate separating direct effects from systemic effects. We lack a measurement of human erosion per surviving cell and concurrent formation for these inhibitors. Prioritize the measured human comparisons.

## Replay

Use the [pinned environment](../requirements.txt), [source locations and license](DATA.md) and the Figure 4 archive linked above in `$DATA`. Point `$LUNG` and `$BONE` to the corresponding repository roots. The saved prompts, generation configuration and input hashes are checked locally. A fresh generation needs authorized model access and an empty output directory in a separate checkout. Add `--generate --device cuda:0 --write` to the inference command there.

```sh
cd research/treatment/ephx2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B collect.py "$DATA"
python -B catalog.py "$DATA"
python -B inference.py "$LUNG" "$BONE"
python -B ranking.py
python -B genotype.py "$DATA"
python -B independent_scores.py "$LUNG" "$BONE" "$DATA"
python -B -m unittest test_allele test_ranking test_mouse
```
