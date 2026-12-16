# Could more test results show ParticleGAN chose better medicines for Alzheimer’s disease?

**At ten picks, the original test cannot show the requested gain.** Each ParticleGAN run chose the same ten drugs as at least one comparison method. Those two lists will always score the same on the same drugs. Both runs kept every pick when we replaced the generated cell profiles with measured ones. Even if we remove this comparison, each run differed from the simple average by just one medicine.

We asked for at least **two extra hits** from each run over the strongest comparison. If only one choice differs, even a perfect result for that choice adds at most one. No amount of additional data about those same picks changes that limit.

## How well did the full ranking work?

We can answer a narrower question for **all 172 medicines**. Each has a gene reading at 10 µM after 24 hours. 18 met our target. This is the original single measurement, before repeat tests, blood levels and growth checks. We checked the existing rankings. No new training or patient outcomes.

| Medicines picked | ParticleGAN | Repeat | Best of 27 comparisons |
|---:|---:|---:|---:|
| 5 | 1 | 2 | 3 |
| 10 | 1 | 2 | 5 |
| 20 | 2 | 4 | 6 |
| 30 | 3 | 4 | 7 |
| 50 | 4 | 5 | 9 |
| 100 | 6 | 10 | 15 |

The counts are hits among the picks. The best method can change by row. **We checked every list size from 1 to 172.** No list size even allowed a two-hit lead for both runs. There was no size at which both runs beat the best comparison. These overlapping lists do not give us 172 independent tests.

| What we measured across the full list | First | Repeat | Best comparison |
|---|---:|---:|---|
| Average precision, rewarding hits near the top | 0.109 | 0.198 | 0.354 · PC3 |
| Fraction of hit–miss pairs in the right order | 0.393 | 0.508 | 0.703 · PC3 |

For finding hits early, **one other cell line** did better here. The strongest method was selected after seeing the results. Its score can be optimistic. We should carry it forward as a comparison in a separate test.

**Did the generated cells matter?** We kept the final weights and replaced only the three inputs that use generated cells. The change in average precision from using generated cells was 0.00059 (0.00000 to 0.00214) and -0.00069 (-0.00470 to 0.00060) in the two runs. The signs differ. These are descriptive 95% ranges from resampling 153 chemical families together, 5,000 times. We also compared the weaker run with the best method chosen again each time. Fitting uncertainty and new donors are outside these ranges.

We tried a second restricted question. Only **16** of 172 had a lower-level result as well. Selecting ten among these, the runs found 0 and 0 drugs that cleared the gene target twice. No drug among the 16 passed twice. This panel cannot distinguish any two rules by that score. This is a different task from choosing ten before checking for missing data.

[Full sweep](curve.csv) · [Individual changes](members.csv.gz) · [Results by list size](budgets.csv.gz) · [All methods](ranks.csv) · [Paired uncertainty](deltas.csv) · [Original rules](../repurpose/PROTOCOL.md)

## What about levels people might reach?

For the blood-range question we do have missing results. We kept all 33 lists as originally chosen. Shared medicines cancel. Imagine one list has two unknown choices to itself and the other has one. If every known result missed, the first could trail by one or lead by two. Neither has won. The table counts the **528 pairs of lists** once each. A forced tie concerns their difference. Both may still contain the same unknown medicine.

| What we allow to change | Unknown drugs in the lists | Forced ties | Either side could win | Unknown differences, counting repeats |
|---|---:|---:|---:|---:|
| All unresolved results | 85 | 7 | 518 | 7302 |
| Set aside every pair that fell short at all limits | 80 | 7 | 518 | 7024 |
| Set aside only the strictest cases | 82 | 7 | 518 | 7176 |
| Only a different blood estimate | 0 | 528 | 0 | 0 |

We keep earlier misses fixed here. The middle rows leave single readings and uncertain identities open. Those bounds are deliberately generous. Adding a new lab measurement can reopen a case, so the middle rows cannot be used to decide who wins a new experiment. The last row allows success only when a complete pair can already pass at some blood limit, however unrealistic. **No incomplete top-ten pick did.** The 80 in the second row include 78 with one level and two drug identities to check. If we let earlier misses change too, decitabine could enter at a higher blood limit. Its individual samples still missed.

Of the **85** incomplete medicines picked at least once, **5** had an eligible pair and fell short at every limit. The same 5 remained when we used the ParticleGAN disease pattern as a second check, or when we allowed any two eligible levels. Only 3 met our strongest repeat and control requirements. [All assumptions](summary.csv) · [Names on each list](models.csv) · [All differences](bounds.csv.gz) · [Both final runs](particle.csv.gz)

## How many new experiments would it take?

Of the 85 incomplete picks, 64 could in principle support two new levels under the main blood references. We looked for the smallest sets that cover every outstanding difference between two lists, excluding comparisons that were already tied. One set can settle several comparisons. Resolving the exact difference can still produce a tie.

| Budget in medicines | New gene readings before repeats | Comparisons fully covered | Medicines with growth data we could use |
|---:|---:|---:|---:|
| 1 | 2 | 3 | 0 |
| 2 | 2 | 3 | 0 |
| 3 | 6 | 5 | 1 |
| 5 | 8 | 6 | 1 |
| 10 | 12 | 7 | 1 |

These are upper bounds on coverage. Even allowing the entire pool of 64, only 8 differences could be fully covered. **We would need new growth checks as well.** These counts assume blood estimates hold, that we can obtain a valid result at each level and that other medicines keep their original status. The necessary levels may differ between studies. No credit was given for a predicted result.

[Names for each budget](settle.csv) · [Other ways to choose tests](panels.csv) · [Each comparison with blockers](differences.csv.gz) · [How to check the calculations](REPLAY.md) · [Return to treatment results](README.md)
