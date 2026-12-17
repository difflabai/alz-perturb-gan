# Did the same drug look promising for more than one reason?

**No new treatment lead for Alzheimer’s.** Four of 169 drugs matched the Alzheimer’s pattern on both readings. Two slowed growth and two lacked growth data. Only belinostat had a repeat test at a lower level. The match disappeared. All four were above our blood estimate.

Belinostat was the only one of the four with repeat readings at a lower level. Its match disappeared. The other three are still missing this test. The high level exceeded the blood estimate for each of the four.

![4 repeat changes in 169 medicines. 4 were closer to the intended pattern. 2 growth warnings, 0 clear and 2 unknown. Only 1 of 4 had a lower test.](../../../docs/three-patterns.svg)

[All 169 medicines](drugs.csv) · [Compare the models](methods.csv) · [Back to the drug search](https://difflabai.github.io/alz-perturb-gan/#three-patterns)

## Which high-level matches held up?

We checked the same drug sample against patterns from lung, bone and brain studies. We wanted a strong shift away from the **Alzheimer’s pattern** that was also stronger than the shift away from either alternative. We required both the first reading and the average of the remaining readings to pass. The readings came from neural progenitor cells.

| Drug | Growth | Lab level vs blood estimate | Matched at lower level? | Passed earlier rule? |
| --- | --- | --- | --- | --- |
| Belinostat | Low | Above | No | Yes |
| Clomipramine | Missing | Above | Missing | No |
| Mycophenolate mofetil | Low | Above | Missing | Yes |
| Scopolamine | Missing | Above | Missing | No |

Growth comes from a separate test near the same level. Low means below 80% of control. A clear growth check cannot establish safety. The blood estimate is the lower estimate of the peak free concentration. It does not measure what reached the cells. The high lab level was 10 µM. We used the next lower level with repeat readings for each drug where available.

None of the 30 medicines with a lower test matched there. No high-level match had enough solvent measurements for an adjustment across every plate. We cannot count that missing check as a failure.

## Why the totals differ from the earlier chart

The [earlier test](../shared_tests/README.md) used all available genes for Alzheimer’s and a single cutoff. We used the 872 genes shared by all three projects and recalculated thresholds for each pattern and reading. Belinostat and mycophenolate mofetil passed both rules and raised growth warnings. Clomipramine and scopolamine only matched in the 872-gene comparison. Growth data were missing for both.

The same 46 drugs had repeat data in all three studies. Of those, **2 matched here**. The full screen covers 498 different medicines across the three studies. A medicine may appear in several studies. Other patterns can reflect real shared biology. A closer match cannot establish a disease-specific effect.

## Did ParticleGAN improve the next ten picks?

**Neither new ParticleGAN list found a match. Averaging responses in other cells found one, belinostat. It slowed cell growth.** We gave 51 rankings the same 169 drugs and ten places each. The comparison rule was fixed before opening these results. The data had been analyzed for other questions.

| How we picked ten | Matches in ten |
| --- | ---: |
| Other cell average | 1 |
| Original ParticleGAN runs | 0 and 0 |
| Average of good examples, new objective | 0 and 0 |
| New ParticleGAN runs | 0 and 0 |
| Same weights with measured inputs instead | 0 and 0 |

Exchanging the generated cell inputs for measured ones left **all ten choices unchanged in both new runs**. The generated pattern missed one measured match, scopolamine. These are different checks. One changes the model inputs. The other changes the reference used to score a drug.

Immature cells cannot show whether mature neurons work better. We would need tests at plausible free levels in the brain and ultimately evidence on memory and independence.

[All matches](matches.csv) · [First and remaining readings](listed.csv.gz) · [Earlier decisions](../parent_levels/current.csv) · [All ten-place lists](picks.csv) · [Paired differences and intervals](comparisons.csv) · [How to reproduce the test](REPLAY.md)
