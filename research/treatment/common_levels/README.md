# What can we compare next for Alzheimer’s?

**Earlier lab counts.** [See the updated blood measurements and lab decisions](../exposure_gaps/README.md).

**34 medicines could get a fairer test at lower levels.** We have growth readings there. Every gene reading for those medicines was above our estimate of the free drug level in blood. All 34 still need two lower measurements.

[What the results in people tell us](../clinical_overlap/README.md) · [Find a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [34 follow-ups with the exact missing levels](measurements.csv) · [All 193 decisions](current.csv) · [Methods and sources](REPLAY.md)

**141 of the 183 open cases lack two well-separated levels even if we ignore the blood limit.** That is why searching for more blood studies alone cannot solve this. [An independent neuron study](../extended/README.md) helped check a different question, whether a falling amyloid reading could be explained by loss of cells.

Our original gene readings came from immature neural cells. We still need to know whether the drug reaches the brain, whether mature neurons survive and function better, and ultimately whether people preserve memory and independence.

## Where would new data help?

We still lack a comparison for **183 of 193 medicines**. For 152, even the lowest drug level tested was higher than the blood estimates we found.  [Every gap](review.csv) · [Blood studies](../clinical_levels/README.md)

| What we already have for Alzheimer’s | Medicines |
|---|---:|
| Growth only at the proposed levels | 34 |
| Growth and one useful gene reading | 0 |
| More evidence needed to plan a comparison this way | 149 |
| **Still open** | **183** |

That leaves **68 new gene readings** for the 34 follow-ups, before repeats. Use the **Growth data for follow-up** filter in the lookup. These are gaps we can address. We do not know which drugs will work.

## Can we share the work across diseases?

**Yes.** We found **64 medicines** with 98 possible comparisons across the three projects. Two bone comparisons need one new reading each. The other 96 need two each. We checked every combination of the available levels. If we choose from five, all 96 can use existing growth data. 33 of this project’s 34 two-reading comparisons fit even the smallest set.

![Two levels cover 92 of 96 possible comparisons, five cover all 96. Five reach closer to the blood peak in 81 comparisons versus 36 with two.](coverage.svg)

| Levels to choose from | Possible comparisons | Higher test at least ¼ of the estimated peak |
|---:|---:|---:|
| 2 | 92 | 36 |
| 3 | 94 | 63 |
| 4 | 95 | 65 |
| 5 | 96 | 81 |
| 6 | 96 | 88 |
| 7 | 96 | 92 |

Closer to the peak describes coverage only. A peak may be brief and the drug level in tissue may differ. Of the 96, only 19 had a second blood estimate to check. With five choices, **riluzole** needs a lower pair for both COPD and Alzheimer’s and **melphalan** loses its COPD plan. That leaves 95. [Compare all choices](grid.csv).

For 25 medicines, several projects can use the same levels. Across all 98 comparisons that means **126 distinct drug and level combinations**. Each cell type still needs its own reading, **194 in total** before repeats. These are laboratory concentrations. They give no dose for a person.

## What can we already compare at identical levels?

Among the **96 medicines on all three lists**, just these seven have two matching levels within the lowest relevant blood estimates. This is a separate count from the 96 follow-ups above. Each cell type keeps its own gene target. We show the first check that fell short.

| Medicine | Same levels (µM) | COPD | Osteoporosis | Alzheimer’s |
|---|---:|---|---|---|
| Belinostat | 3.33 and 1.11 | Growth | Genes | Genes |
| Azacitidine | 1.11 and 0.37 | Genes | Genes | Genes |
| Olaparib | 1.11 and 0.37 | Genes | Genes | Genes |
| Pazopanib | 1.11 and 0.37 | Genes | Genes | Genes |
| Decitabine | 0.37 and 0.12 | Genes | Genes | Genes |
| Idelalisib | 0.37 and 0.12 | Genes | Genes | Genes |
| Vorinostat | 0.37 and 0.12 | Genes | Genes | Genes |

**No new pass.** All 21 results held when we used the ParticleGAN 0.18.1 version of the gene patterns. [Measurements and pairwise overlaps](shared.csv) · [Why we kept other cell types separate](../paired_cells/README.md) · [How ParticleGAN compared with simpler models](../levels/README.md)

We also looked for earlier or later readings and checked how much drug might actually be available to cells. Neither check supplied a reliable new comparison. [What we tried and what still needs measuring](REPLAY.md)
