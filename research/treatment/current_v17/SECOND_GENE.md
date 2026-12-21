# Why did resveratrol move up 25 places?

**Resveratrol rose from 28th to 3rd of 39.** Reading a second gene brought it into the top four with or without ParticleGAN. It fell to 13th when we subtracted the response in reference tissue.

![Resveratrol moved from 28th to 3rd with ParticleGAN and came fourth with measured tissue. Galantamine fell from third to 12th. Each list had one possible benefit.](../../../docs/second-gene.svg)

[Every drug and its trial](second_gene/display.csv) · [Original test](EVERYDAY.md) · [Can we see it twice?](RECOVERY.md)

## What changed

We asked whether a drug could move gene activity back toward the pattern seen in reference tissue. Our first reading of Google’s [CellGemma](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/README.md) mostly picked up increases. We changed the calculation to give equal weight to predicted increases and decreases relative to the model’s usual response. We left the drugs, people, trials and number of picks alone. The chart shows ranks. Lower numbers are better. **Measured** uses the same new calculation with real tissue profiles in place of those learned by [ParticleGAN 0.19.0](LABELS.md). Both lists predict how tissue might respond to each drug.

**The drop in predicted gene activity moved resveratrol up.** The positive part on its own ranked it 29th. The negative part put it first. Combining them moved it to third with ParticleGAN, third with compressed tissue and fourth with directly measured tissue. In two halves of the calculation it placed third and second. But after subtracting the predicted drug response on reference tissue it fell to **13th** with ParticleGAN. A general response shared by different tissues could explain the result. We knew the trial finding before this test.

**What matters for patients** is whether daily skills decline more slowly with tolerable harms. In the [119-person trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/), daily activity scores fell 6.3 points with resveratrol versus 9.2 on placebo at 52 weeks. This secondary result cleared our size screen, about 0.27 times the starting variation between people. The nominal P value was 0.03. A smaller analysis restricted by spinal fluid amyloid gave 0.055. The investigators also reported weight loss and a greater decrease in brain volume. Our [unadjusted safety check](https://clinicaltrials.gov/study/NCT01504854?tab=results) flagged a difference of about two more people per 100 with serious events, too little evidence to infer a cause.

A [smaller trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC8571425/) tested a different regimen and gave P = 0.06 for daily function. We would look for an independent test of the same formulation with daily function planned as a main outcome, accounting for weight, harms and people who left early. This result does not support taking a supplement.

**Nicotinamide** ranked first but missed the trial test. We lack a usable comparison for lornoxicam and latrepirdine, and flagged serious events with lornoxicam. **Galantamine** fell from third to 12th. Its [daily activity result](RECOVERY.md) came from a different study lasting two years. A change in the ranking cannot erase that observation.

## Did ParticleGAN earn another test?

**No.** In 39 drugs we could verify 2 passes, 23 misses and 14 unknowns. We needed at least five passes and five misses to judge a better way of choosing drugs. We also required two more passes than each competing list even if missing results went against us, better ordering of the known results and a gain that persisted when we resampled groups of similar targets.

| Daily activities | Signals among picks |
| --- | ---: |
| ParticleGAN, first gene | 1 / 4 |
| ParticleGAN, both directions | 1 / 4 |
| Measured tissue, both directions | 1 / 4 |

A signal means a favorable result in the [one selected trial test](EVERYDAY_PLAN.md). A miss applies to that test alone. Missing means the available record did not let us make that comparison. **One of the new ParticleGAN picks also cleared our effect size check.** Two safety flags and three missing death comparisons. These safety flags come from raw counts. The [safety and population checks](EVERYDAY.md) still apply. A high rank cannot establish a usable dose, tolerable harms, clinical benefit or repair.

All four ParticleGAN picks changed, but the count of passes stayed at one. The new ParticleGAN and measured lists shared three picks. One unresolved result could give ParticleGAN one more pass at most. The paired resampling interval on observed hits was 0 to 0 because the two lists shared their only hit. The compressed profile picked the same four as ParticleGAN. On the separate list of 15 drugs with other primary measures, both versions of ParticleGAN and the new measured approach each picked one pass in four.

This is a retrospective check. We knew the earlier outcomes when we [set the rules](https://github.com/difflabai/alz-perturb-gan/commit/911ede7c8a94fa0ffbd4ff947b9ac8cf0027af2e). We [saved the rankings](https://github.com/difflabai/alz-perturb-gan/commit/b472bb8ab2ffc3fb40e782011ca6185a125331b5) before grading the new lists. The repeated analysis adds no people or independent trials.

## How much of the model did we read?

We evaluated **176 different prompts**, including comparisons with no drug. We read the entire first-gene probability distribution on the covered single-token genes. We then chose eight starting genes spaced by probability, keeping repeats. After each one we read the probability of a minus sign and each covered gene that could follow. We averaged those joint probabilities before normalizing each direction. We subtracted the blank and compared this response with the reverse of the tissue difference. [Exact calculation and limits](SECOND_GENE_PLAN.md)

* The median probability captured on the first positive path was **87.9%**. The probability of a minus sign at the next step exceeded half in **1,408 of 1,408** paths.
* The median probability captured on the second, negative path was **99.7%** and the lowest was **89.9%** across prompts. No averages fell below 10%. We kept the same rule throughout. Low coverage makes that half of the ranking particularly uncertain.
* All eight repeat runs matched exactly. The first-gene outputs from the earlier daily study also matched exactly. On the older primary panel, the minimum cosine similarity to the previous cached calculation was 0.9963, where one means the same direction. The older primary panel’s first-position ranking with ParticleGAN was unchanged when we repeated it without caching.

The two positions only approximate the response. The [full prompt checks](second_gene/diagnostics.csv) include every probability retained and the sensitivity to splitting the eight paths. Repeating a path adds no patients.

## Check the results

[All methods](second_gene/summary.csv) · [Paired comparisons and missing results](second_gene/paired.csv) · [Rank changes](second_gene/changes.csv) · [Coverage](second_gene/mass.csv) · [Shortlists](second_gene/picks.csv) · [Locked scores](second_gene/ranks.csv) · [All graded rows](second_gene/graded.csv.gz)

From this directory with the [project environment](README.md), the saved outputs can be checked without a GPU.

```sh
python second_gene.py --check
python second_gene_rank.py --check
python second_gene_checks.py --check
python second_gene_eval.py --check
python second_gene_chart.py --check
python -m unittest test_second_gene test_second_grade
```

For fresh inference use `python second_gene.py "$GEMMA"` with the local model revision in the [run receipts](second_gene/receipts.json). Add `--inspect` to check prompt identities without running the model. The common model prompt cannot tell us which dose to use.
