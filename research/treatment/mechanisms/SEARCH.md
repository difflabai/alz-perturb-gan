# Can ParticleGAN learn which forecasts to follow?

**12 December 2026.** A decision-rule search, frozen separately from the [original family test](PROTOCOL.md) and [context comparison](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/mechanisms/CONTEXT.md). The patient goals and tissue limitations in the project-specific family protocols still apply. We have seen designs, counts and earlier experiments on other compounds. We have not read the reserved RNA and growth responses or generated the held rankings for this experiment. We will commit exact choices in all three studies before reading any reserved outcomes.

## Decision

For a new chemical family, should we use a learned combination of network signals to allocate ten measurements? A disease profile can be a poor target even when the generator can propose good decision rules. Separate these uses. The first supplies cell profiles to CellGemma. In the second, **the generator outputs 16 decision weights**. No generated compound, participant, outcome or new drug administration is involved.

The score to beat is the yield of other methods at the same ten measurements. Use the original compound eligibility, exposure, threshold, stable ties and RNA endpoint in each study. This is a secondary search on those same outcomes. Eligibility ignores marketing and trial status. Drug-specific human experience anywhere, measured function, safety, exposure and feasibility govern follow-up. No RNA result warrants a recommendation to use a treatment.

## Prevent the scoring rule from seeing the test

Use the existing 1,054 / 410 / 384 training drugs for A549 / THP1 / NPC. Keep chemical families together. Order training families by SHA-256 of the string `policy|` followed by the family ID, split into six contiguous groups as evenly as possible, larger groups first. Pool the first three for fitting the RNA heads. Use the fourth only to evaluate the initial rules, fifth to screen proposals and sixth to select finalists. No retraining between these three. These are stages of development. Only the original external family split can test the final rule. Do not interpret the screen or final selection as evidence of generalization.

| Cell system | Fit RNA heads | Initial | Screen | Select | External test |
| --- | ---: | ---: | ---: | ---: | ---: |
| A549 | 510 | 175 | 187 | 182 | 256 |
| THP1 | 206 | 68 | 68 | 68 | 109 |
| NPC | 184 | 60 | 75 | 65 | 78 |

Refit the 12 [original RNA forecasts](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/mechanisms/forecast.py) with only the first block's responses. The activity threshold during development is the larger of 0.05 and the 90th percentile of opposition measured in that block. Use full precision throughout. For the final test, lock the selected preferences, refit the RNA forecasts on all training families and use the parent test’s full threshold. All models for a given test see the same candidates and the same training drugs.

## Sixteen continuous preferences

The first eleven inputs use the opposition score for each nonconstant RNA predictor, subtracting the score of the training mean profile and applying tanh to ten times this difference. In order, use three neighbors, fingerprint, character counts, ChemBERTa, three assay networks averaged at the kernel level, the CellGemma prefix, combined chemistry, linked with prefix, CellGemma with the ParticleGAN state, linked with measured state, and linked with the ParticleGAN state. This links trained response models to a separate decision layer. It does not assume the forecast with the largest magnitude is right.

Use four more inputs. All processing parameters are set without reserved responses.

1. Largest Tanimoto similarity to any training compound.
2. Fraction of the five closest training compounds above the training threshold. Break chemical ties by ascending key.
3. Population standard deviation of the first eleven inputs for this drug, as an indicator of disagreement.
4. Absolute difference between the linked ParticleGAN-state and measured-state inputs.

The last input is maximum fingerprint similarity to a previously selected drug, zero on the first choice. Positive values of this weight reward redundancy and negative ones reward diversity. Score by the inner product with the weights. Pick the highest scoring remaining compound and update the last input until ten are selected, with ties by ascending ChEMBL ID. Every compound gets at most one slot. No feature depends on a reserved measurement or fitted distribution of test compounds.

## Search budget and comparison

Adapt a controller search suggested by Mikkel. Start each seed with **64** independent uniform vectors in [−1,1]¹⁶. Evaluate them on the initial group. Rank by number of hits among the ten choices, then mean observed opposition of those ten, then ascending numeric proposal index. No extra credit for a hit in the training fit. A hit is strictly above the threshold. Use exactly those scoring rules in each development stage. An unavailable outcome in a development group stops the analysis.

* **Primary generator.** Take the best 20 initial vectors, fit the installed ParticleGAN 0.18.0 with Unified v17 and draw 24 new rules after 1,200 updates. The search is unconditional because there is one distribution of successful policies per model. The upstream disease models keep their existing labels, matched settings and budgets. Use the shared [ALZ formulation](../formulation.json) including latent dimension 16, 64 particles, batch 64 and the primary optimizer and prior settings. Use a 64-wide LeakyReLU (0.2) hidden layer on both sides with tanh generator output, orthogonal initialization, CPU, deterministic steps, replacement sampling and a separate random stream for proposals. No selection using critic losses.
* **Checks.** Also use the best 24 initial vectors as examples. Save both fits at 750, 1,200 and 3,000 steps. Compare the same 24 proposal slots at each point using the same sampler seed. These are sensitivity results. Only 20 examples at step 1,200 with seed 22 count for the primary. Repeat the whole search with seed 251. Do not select a seed, training size or step using the external test. All proposals from a given fit share training data.
* **Alternatives.** Give an independent uniform search 24 new draws. Give an ordinary Gaussian fit to the best 20 vectors 24 draws too. Sample a random Gaussian linear combination of the centered elite vectors divided by the square root of 19, add the elite mean, clip to [−1,1]. Also test the top four original candidates and use the mean of the best 20 as a fixed single alternative. Keep the original linked, measured-state, fingerprint, chemical ensemble and nearest-neighbor rankings. Include a supervised ridge regression of measured opposition on the 15 static inputs of the initial group, with features and target mean-subtracted there and unit penalty, and no similarity preference. Report its unaltered prediction ordering.
* Use the screen group to retain the best four of each new pool separately. Use the selection group to choose one of four finalists per method, including the four original policies from the initial group. Freeze each winner and the top ten chosen on the external set by each saved rule. A separate selection across primary generator, fresh uniform, Gaussian, original group, elite mean, ridge and original linked on the selection group describes which would have been deployed. Break exact method ties by ascending method label. Keep search effort, duplicates, collapse, dependence on initial rules and prediction errors visible. A method that only repeats an existing list did not add a new choice.

## What would justify more work?

Publish one new equal-budget round per project with the same family holdout as the parent. Report distinct verified hits, unresolved slots and overlap, alongside the parent comparators. Include a control replaying the primary preferences with the two ParticleGAN-state inputs replaced by their measured counterparts (single measured CellGemma kernel and linked with measured state) and the gap set to zero, recomputing dispersion. For the measured CellGemma single input use the same ridge readout as for the separate ParticleGAN state. A second control sets the two ParticleGAN-state inputs and the gap to zero and recomputes dispersion. This checks reliance on the state in the selected policy. It cannot demonstrate the performance of retraining without ParticleGAN.

Require at least **two** additional verified hits relative to the upper possible yield of each of fresh uniform, Gaussian, original group, ridge, elite mean, linked, measured linked, fingerprint, chemical ensemble and nearest neighbors in one project, and an advantage over fresh uniform and Gaussian for seed 251 in that project. Require at least as many hits with measured lower-concentration support and complete growth checks without warning as each of those alternatives. Report dependence on any single held family. Also report the two-seed result in all other projects. Never pool overlapping families, projects or seeds as independent replication. These checks are a reason to test in independent data, not to promote a drug. The parent clinical and safety checks take precedence over every ranking.
