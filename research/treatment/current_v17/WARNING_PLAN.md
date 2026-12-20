# Can a cell image warn us when a promising reading may be misleading?

20 December 2026. Retrospective comparison of laboratory warnings. This is a different decision from picking a treatment. A drug may change a marker by leaving fewer cells, slowing growth or changing cell energy use. We want to know when to ask for a count and an independent function test before trusting a signal. A low score never certifies safety. The original assays, responses, thresholds, earlier models, class counts and approximate image coverage are known. Freeze this design before fitting or comparing new predictions. No patient, dose or clinical recommendation follows from it.

## One row per tested parent

Use the [wider screen](../wider_tests/PLAN.md) with its existing warning rule and chemical groups. Include **every** test parent, regardless of product listing, profile availability or prior success. Recalculate the outcome from the recorded measurements and verify the old flag. The studies are separate. No label from another disease enters training. The same compound or lab may appear in several studies.

| Source | Observation to flag | Flags / parents |
|---|---|---:|
| Airway | Four-day growth Z below −1.96 in either donor at 5 µM | 35 / 691 |
| Bone | MTS metabolic reading below 70% of control at either time, 3 µM reference | 13 / 79 |
| Neuron | ATP Z below −1 at either reading at 5 µM | 172 / 1,516 |

These are different outcomes. A low metabolic reading need not mean cell death. This bone question uses held-out families **within** the epigenetic assay. Its other study lacks matching measurements. This does not preserve a between-study test of bone formation. The airway observations still come from two donors. Cells, features, records and model runs do not add biological donors. Check activity, formulation, usable exposure and toxicity separately in any follow-up. A repair claim would require recovery of function after a documented deficit against the untreated course.

## Keep direct evidence separate from predictions

* Reuse the 2,048-bit radius-two chemistry fingerprints, [978 measured landmark RNA directions](../wider_tests/REPLAY.md) within a factor of two and [CellGemma E4B outputs](CONTEXT.md) with measured, projected and ParticleGAN 0.19.0 Unified v21 tissue profiles. Use the last prompt position. Remove the corresponding blank for the reference. For the other three subtract their blank and then the reference drug vector, as in the previous test.
* Extend the [JUMP](https://broadinstitute.github.io/jump_hub/howto/notebooks/11_retrieve_profiles.html) image lookup to the full rosters. Use the COMPOUND v1.0 release and [same-plate solvent subtraction](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/morphology/INPUTS.md), all 737 features, at least two usable wells and no control compounds. Require a unique exact full recorded InChIKey. Keep a separate count of unique connectivity-only links. Never use these extra links for scoring. Neither the material, amount nor stereochemistry can be verified from a database match alone.
* Recheck [A549 images](../image_counts/REPLAY.md) at 48 hours. Require a unique stock satisfying the same recorded full structure, all four-file registry checks, standard dilution series and quality rules. Use only medians with two or more observed wells on separate plates per level. Keep 3.33 and 10 µM separate. These are measurements in another cell line, usually at a different level.
* Do not require complete cases. Leave missing image or RNA features neutral after transformation. Show the cost of requiring all three independent measurements, the reach of their union and how many new parents the images add beyond RNA. Record what is missing for each compound. Frozen archive processing, experimental batches and shared vehicles can induce dependence. This asks about transfer across chemistry **in these screens**, with other experiments on the query available. It does not test new plates, hospitals or people.

## Use ParticleGAN to propose combinations

Freeze five outer groups before using labels. Put whole chemical families into the least populated group in descending order of size, ties by the earlier frozen random family order and then group index. A family connects any parents with identical connectivity, Tanimoto at least 0.5 or the same substantial scaffold, including transitive links. Keep this assignment even when a measurement is missing. Within each split, use the first quarter, half or all remaining families in that frozen order (round up). Learn only from these. Produce training scores for the second stage by leaving out one of the four remaining groups in turn. Refit each input score using all eligible training groups for the outer predictions. No label from the outer group enters a transform, choice or fit.

Use these 16 scores with higher meaning more concern.

1. Chemical three-neighbour warning fraction, fractional ties.
2. Chemical kernel ridge prediction.
3. Length of the mean change in JUMP.
4. Agreement between repeated JUMP images.
5. JUMP kernel ridge prediction.
6. Measured RNA kernel ridge prediction.
7. Negative A549 cell count relative to vehicle at 3.33 µM.
8. The same at 10 µM.
9. For each of four CellGemma inputs (reference, measured, projected, generated), take vector length and kernel ridge prediction for eight more scores.

Use the chemical Tanimoto or vector cosine kernel, intercept from training mean and unit ridge penalty for each fit. Transform to [-1,1] with the training mid-distribution for each input (less plus half the ties divided by the number observed, doubled and centred). Use the training rows' out-of-group scores for that distribution, never the outer scores. Use zero for missing or empty. Also compare the mean of all scores, the mean of the six measured image/RNA scores, chemistry alone, a ridge fit on all 16 (unit penalty), and a ranker informed only by availability. Show a model using only chemistry and simulated inputs, a model excluding the two generated scores and one excluding all eight CellGemma scores. Preserve simple individual controls.

* Rank 64 uniform [-1,1] weight vectors, fixed random seed 20122026, using training-only predictions. Reward correct ordering of a warned versus unflagged compound of another family **within** an inner group. Ties count half. Use all eligible pairs with equal weight. Keep the top 24 in stable order, independent of the generator.
* Fit the released [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0) with the [tested v21 linear proposal settings](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/measurement_plan/PROPOSALS.md), 1,200 steps, seeds 22 and 251. Clip each of 24 final proposed 16-dimensional preferences to [-1,1]. Choose the best by the same training criterion. Keep each seed and use the mean of their unit-length winning preferences as the primary combination. Do not replace a failed fit or tune on held-out performance. With no training pairs every search uses the equal-weight fallback and records the shortage.
* Compare the best original vector, average of the 24 examples and equal-budget alternatives after those same 64 draws. These add 24 uniform proposals or 24 bootstrap selections from the examples with independent Gaussian noise (SD 0.1, then clip), for each of the two seeds. Select and combine as above. Include an independent random order and a fixed label shuffle control. Verify that a known signal beats chance and that changing the outer labels cannot change the predictions.

## Decide before comparing

Save the ordered predictions, split assignments, weights, source hashes and five choices per held group before evaluation. This is a retrospective diagnostic, with the original flags available for training only in the assigned folds. Use all training families for the primary analysis. Report the smaller fits even if uninformative.

Primary measure is the fraction of warned versus unflagged pairs ordered correctly **within a held group and across families**. Report distinct compounds, families and warnings, not a sample size based on pairs. Compare the fixed predictions with 10,000 paired whole-family bootstrap draws, seed 20122026, central 95% interval, skipping and reporting draws with no eligible pairs. Compare primary against chance, every single score and all fitted baselines. Also report warnings in five choices per group (25 total, ties by full key), warnings missed, names, earlier product flags and repeat observations where available. Count original favorable results separately, to show why a prediction alone must never exclude a treatment. No replacing a missing reading with a predicted pass or a zero laboratory result.

Require at least 60% overall, a lower bound above 50%, both seeds above chance and the combination to have positive lower paired margins over all nonrandom comparators before claiming added value from the proposal model. It must find at least as many warnings in 25 choices as each comparator. Check a second study before use outside these screens. Report a signal from any individual measured feature as exploratory. The uncertainty here conditions on the chosen fits, screens and records. Shared batches, repeated comparisons and choosing among many views can overstate precision. No cross-disease pooling or switching to a favorable subset.

## Amendment before fitting · four groups and 20 choices

The first **structure-only** assignment left 345 neuron compounds in one chemical family by themselves in one group. They would have produced no eligible cross-family pairs. Use **four** outer groups throughout instead of five, leaving three inner groups. The new groups have 35–197 neuron families, 8–14 bone families and 81–96 airway families. Keep five choices per group, **20 total**. Draw each training fraction by the same frozen order, rounding up **within each remaining group**. This prevents an empty inner group in the bone learning curve. No change to family membership, class thresholds or model choices. This amendment predates using the outcomes with the new image or model data.

As checks on an unusually large family, also report the result weighting each family equally within class and fold, and leaving out the single largest family from scoring. For prediction controls use one fixed permutation of training labels within each inner group before fitting the all-input ridge comparator and one independent uniform score per parent. Use the same scoring rule. A direct relationship between an input measurement and the endpoint would justify checking it in another study even if the generator adds nothing.
