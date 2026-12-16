# Which Alzheimer’s experiments can we compare now?

**We found two lab levels to test for 9 more medicines.** We still need gene measurements. All 183 previously open comparisons remain open.

| What we found | Medicines |
| --- | ---: |
| Earlier plans with growth data in a second screen at both levels and no nearby warning | 6 |
| Earlier plans missing one or both levels elsewhere, with no nearby warning | 24 |
| Earlier plans we would put on hold | 4 |
| New pairs of levels with growth data | 9 |

**Hold everolimus, mitoxantrone, mycophenolate mofetil and sunitinib.** At least one test near a proposed level gave less than 80% of the untreated signal. Slower growth makes a change in gene activity harder to interpret. This does not tell us whether a drug harms patients.

We matched 65 of 193 medicines to three other screens using their chemical structures. The 39 possible follow-ups left after this check need 78 new gene measurements before repeats. For 2 of the 9 new pairs, the higher level still fits if we halve the original estimate of the free drug peak. None of these comparisons can establish that a medicine helps patients.

[New pairs](proposed.csv) · [Their measurements](proposed_readings.csv) · [Warnings on old pairs](warnings.csv) · [Every medicine](coverage.csv)

### What changes for Alzheimer’s?

**Tivozanib** stood out under a [generous binding assumption](../media_limits/README.md) with the ParticleGAN profile. We found CTRP growth measurements at 0.00041 and 0.0016 µM, both below the 0.00191 µM estimated free peak. We still need gene activity at these much lower levels in the right cells. The previous higher measurements do not fill that gap.

**Pazopanib** has outside growth measurements near both levels of a hypothetical pair. That pair would require a different exposure assumption. No other screen here measures free drug in the brain, whether mature neurons keep working or whether people retain memory.

**Amoxapine** initially looked testable at 0.01 and 0.1 µM. One reference gives a free peak of 0.457 µM and another gives 0.0215 µM. We set that pair aside. Riluzole needs lower levels with the second estimate. None of the nine new pairs appeared in either ParticleGAN top ten in this disease.

### Can we trust one study to fill another study’s gaps?

**Only as a way to plan the next measurement.** Across the three diseases, 205 of 593 distinct medicines had data in another growth study. We counted a shared drug and level just once per comparison. The tests used different timings and readouts. The NCI studies also used a second measure that accounts for the number of cells at the start.

| Compared with preferred PRISM | Matched levels | Warning in PRISM only | Warning in other test only | Agreement | Always predict no warning for PRISM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Older NCI | 485 | 16 | 53 | 85.7% | 77.6% |
| Newer NCI | 305 | 10 | 39 | 83.9% | 77.7% |
| CTRP | 395 | 18 | 18 | 90.9% | 85.2% |
| Earlier PRISM run | 398 | 2 | 69 | 82.1% | 89.8% |

These columns compare the signal relative to untreated cells at the nearest measured level within a factor of two. Agreement gives each medicine equal weight. Only 398 of 401 repeated levels had data in both PRISM runs. Assuming no warning beat the earlier run at predicting the preferred run. The exact-dose NCI comparisons involved a different mix of levels and gave just 66% agreement for each panel. That is why we keep the source visible and do not substitute a predicted result.

We found 26 additional test pairs across the projects and flagged 10 of the original 99. The remaining 115 plans concern 78 medicines and need 229 cell-specific readings before repeats. Three older plans change with the blood study used. [Project comparisons](benchmark.csv) · [Original plan](PLAN.md) · [Additional checks](AMENDMENT.md) · [Sources and reproduction](REPLAY.md)
