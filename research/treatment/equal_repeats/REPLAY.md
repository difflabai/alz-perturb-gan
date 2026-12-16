# Check the repeat analysis for Alzheimer’s disease

We [filed the plan](https://github.com/difflabai/alz-perturb-gan/blob/cf7dca6815825a0300880fe46eaaaac88b2742f8/research/treatment/equal_repeats/PLAN.md) after earlier reports on these medicines. We [committed the model choices](https://github.com/difflabai/alz-perturb-gan/blob/01b4bf3e075e0302f6c0a606aba715bad8f76b75/research/treatment/equal_repeats/picks.csv) before calculating their results on this test. Earlier results, including the first and remaining plate checks, were known. This is an exploratory check using historical measurements.

## Run locally

Use Python 3.11 with [these versions](../repurpose/requirements.txt). Work from this directory. The first block uses the committed plate pairs and predictions. No GPU or download is needed. SHA256SUMS includes the published outputs. PICKS.sha256 verifies the earlier lock.

```sh
set -e
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
sha256sum -c --quiet PICKS.sha256
sha256sum -c --quiet SHA256SUMS
python -B plates.py
python -B confirm.py
python -B coverage_plan.py
python -B judge.py
python -B -m unittest test_repeats
```

Run `python -B fit.py` for the CPU model replay. Use the [original public samples](../individual_wells/REPLAY.md) for the optional raw reconstruction. Set LUNG, BONE, NEURON, LINCS and CACHE as described there, then run `python -B profiles.py "$CACHE"`. Original arrays, plate IDs and gene order are checked. The inputs cover 24 hours in NPC. No samples from other times are pooled. The scripts check the saved calculations by default. To regenerate an output in a separate checkout, pass `--write` to that script. An intentional change to locked forecasts requires a new study.

## Equal amounts of data

We accepted only verified materials and passing samples, keeping all eligible wells. Held levels are excluded in full. [profiles.py](profiles.py) rebuilds the 978-gene profile of each well, combines wells on the same plate with equal weights and verifies the original plate, first-versus-rest and all-plate projections. Each plate has the same weight. [Technical plate results](plates.csv.gz) include solvent controls and separate reference scores. [Pairs](plate_pairs.csv.gz) give the score for each two-plate gene average. A centered correlation of two combined profiles need not be between their individual correlations.

With n plates, k hits and m draws without replacement, the chance all m pass is the number of m-element subsets of k divided by the number of m-element subsets of n. Below m plates the answer is missing. Each drug has equal weight. When a comparison involves more than one level per drug, weight each level equally within drug. Do not count the pairs or technical plates as additional drugs or donors. In [counts.csv](counts.csv) hold the same 77 high-level drugs fixed across the one-, two-, three- and four-plate tests. In [rates.csv](rates.csv), “all” uses all eligible drugs with two or more plates for the statistics. “available” includes levels with a single plate.

* The main continuous score is the average of the lower direct score over all two-plate draws. The jth smallest reading contributes n − j times, counting from one. We check this against explicit pair enumeration. Each plate is scored separately. We report the proportion of pairs where both pass, the original first-versus-rest rule and the proportion whose combined gene profile passes. We also repeat the calculation against the ParticleGAN disease pattern. The two patterns use the same experiments.
* [Confirmation](confirmation.csv) asks how often a hit on one draw is followed by a hit on a different plate. Divide the weighted probability of two hits by the weighted probability of a first hit. The base and success columns are sums of within-drug probabilities, so need not be integers. A medicine with 2 positive plates out of 10 contributes 2/10 to the denominator and 1/45 to the numerator. This differs from counting any two positives somewhere in the archive. At the common level 54 of 169 drugs have at least one hit, 9 have at least two and 2 clear the earlier split.
* For distinct projects, draw two different project codes uniformly, then one plate uniformly in each. Compare with the unrestricted draws on those same drugs. A code is a recorded source group in this archive. We cannot assume that these are different laboratories. Solvent corrections use at least four controls on every selected plate. The matched solvent contrast requires complete control coverage for that level.
* For the [third plate](third_plate.csv.gz), restrict to at least three plates. For each initial pair calculate the share of the remaining plates above threshold. Weight it by whether the pair met the specified condition before summing over pairs, levels and drugs. “mix” tests the gene profile averaged over the initial pair. “both” requires both initial plates to pass on their own. “mix_neither” counts a positive average when neither initial score passed. The third plate is outside each pair. Estimates overlap and are descriptive.
* We resampled chemical families 5,000 times, preserving all plates, levels and drugs within the family. Intervals are the 2.5th and 97.5th percentiles among finite draws. The valid columns report the counts. A draw with no initial hit has no defined confirmation rate. The matched differences use the same draws. This does not account for shared plate effects across drugs, uncertainty in training, or new donors.

## Coverage and decisions

[Testing](testing.csv) selects levels using the [current estimates](../parent_levels/current.csv) and the individual samples instead of the earlier combined study summaries. A valid lower estimate must be positive. We use the highest eligible level then the highest at no more than half that amount. We keep the growth measurement nearest to each level within a factor of two, its concentration and all earlier cautions. Two technical plates can complete this coverage count. They cannot convert an earlier decision automatically.

[Coverage](coverage.csv) counts different questions separately. For each empty concentration we need two readings. For a single plate at a selected concentration we need one repeat. We leave the cost blank for missing identity or a missing or zero lower estimate. The [work list](agenda.csv) covers the earlier unknown differences between model lists. 66 of 85 incomplete results on those lists have a usable estimate. 66 need a new concentration. Together the 66 need at least 260 additional readings.

The exploratory positive check looks for any two plates above target at each level. A stronger check requires those plates to clear both gene patterns before and after solvent correction, a clear nearby growth reading, and the secondary gene test when available. The nerve cell panel has no additional disease reference in this analysis. We count eligible plate coverage, agreement on the same plates and across projects separately. The [other pairs](all_signals.csv) do not replace the original choices.

## Model inputs and decisions

[fit.py](fit.py) uses 16 [cross-fitted inputs](../repurpose/development.csv) for 164 compounds outside the test families. We reused chemistry, assay networks, the stored CellGemma outputs and earlier cell forecasts. [ParticleGAN 0.18.1](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.18.1) uses the [Alzheimer’s Unified v17 settings](../formulation.source.json), the [previous trainer](../repurpose/search.py) and two seeds. No new CellGemma inference. Of 64 uniform weights keep the best 24 on folds 0–2. Learn 24 proposals at 300, 750 and 1,200 steps and compare with equal-sized Gaussian and random searches. Select four per bank on fold 3 and one on fold 4. Break ties by expected double hits then proposal order. Use the mean vector as another control. Ridge regression uses all development compounds. [Training history](fit.csv) · [Candidate weights](proposals.csv.gz) · [Final weights](weights.csv) · [Scores](predictions.csv.gz).

The same 169 medicines from 151 chemical families enter each main list. We replayed the original 33 rankings and checked each against the [earlier lists](../shared_tests/lists.json). [judge.py](judge.py) checks top tens, reranking with family multiplicities in each of 5,000 draws. For every draw compare the weaker final run with the strongest control on that draw. The preselected final step was 1,200. Earlier steps and numerical diagnostics are excluded as controls. The fixed-weight replacements for completed primary fits remain controls. A positive lower bound and two completed runs are necessary to consider a switch. [Results](decisions.csv) · [Individual picks](choices.csv.gz) · [All contrasts](comparisons.csv.gz).

Both primary fits finished without precision changes. The diagnostic file has a header only.
