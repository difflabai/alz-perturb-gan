# Can other cells tell us which measurements to make for Alzheimer’s disease?

**We can’t tell yet.** Only six medicines had enough matching data in neural progenitor cells and other cell types. None of the six met the gene target at both levels.

**10 of our 34 planned comparisons** had readings near both levels in at least three other cell lines. Across 70 matches, **none met the gene target twice**. We still need the measurements in NPC. A result in another cell type cannot rule a medicine in or out.

[See which medicines have matching data](missing.csv) · [See every decision](../bounds/current.csv) · [Return to the drug search](https://difflabai.github.io/alz-perturb-gan/)

## What happened when we hid known answers?

We took medicines with two reliable gene readings and a single estimate of the highest free drug level in blood. We hid both readings in NPC and checked the same medicine at similar levels in other cells. Each cell line contributed one result. We used the middle score across lines.

| What we could compare | Medicines |
| --- | ---: |
| Known pair with one blood estimate | 9 |
| At least one other cell line near both levels | 8 |
| Three or more other cell lines near both levels | 6 |
| Of these, met the gene target twice in NPC | 0 |
| Of these, correctly flagged by other cells | 0 |

The six measured results all missed the gene target. Predicting a miss for every medicine would look perfect on this yes-or-no test. We cannot tell whether this method would recognize a positive result. After excluding results from the same research projects, 5 medicines still had enough comparisons. This check found no new reason to rely on the shortcut.

## Where could more data help?

We had a single blood estimate for 154 unresolved medicines. For 68, we found two levels within that estimate in other cells. These levels can differ from the levels we picked for follow-up. We kept separate results for each cell line.

Of 924 drug and cell line pairs, 16 met the gene target twice. Only one also met the separate growth target at both levels. **Mycophenolate mofetil cleared the gene and growth checks in just one of 23 lines. The HEK293 result tells us little about neurons. That medicine also appears among the ten with measurements near the planned levels, where it missed the gene target.**

The two older releases contained nine records in range for seven unresolved medicines. None added a pair within a release. The independent sci-Plex 3 study lacked neural progenitor cells. Removing the 10 µM ceiling on our archive did not add a single pair to these gaps. The question is whether an accessible drug can preserve the function of mature neurons at levels that reach the brain. More data from unrelated cells cannot answer it.

## How did the models do?

For 6 medicines from 6 chemical families, the average error in the weaker of two gene responses was 0.03269 using other cells and 0.03992 using a typical result from unrelated drugs. The 95% interval for the difference ran from −0.02052 to 0.00631. The interval includes zero. A lower error is better. The [registered rule](PROTOCOL.md) also required enough positive cases to test whether a model could spot them.

For 6 of these medicines we had [earlier predictions](../levels/README.md) for both levels. We kept those predictions fixed. The ParticleGAN model combined other cells with chemical features, our assay networks and CellGemma. We also repeated the check using the disease pattern from ParticleGAN 0.18.1. Neither approach found a reliable positive pair.

| Same 6 medicines | Average error |
| --- | ---: |
| Middle score from other cells | 0.03269 |
| ParticleGAN | 0.03291 |
| Single method chosen during training | 0.03130 |
| Regression | 0.03389 |

These are retrospective lab comparisons. They cannot establish safety or clinical benefit. The published drug decisions are unchanged.

[Fixed matches](https://github.com/difflabai/alz-perturb-gan/commit/7ff2e84dc6123937a4613505527e1ed50f31343f) · [Measured and estimated scores](comparison.csv) · [All comparisons](performance.csv) · [How to reproduce this](REPLAY.md)
