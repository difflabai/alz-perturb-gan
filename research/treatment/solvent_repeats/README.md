# Did the Alzheimer’s gene signal repeat without a drug?

**Three of 11 drugs gave repeat signals at levels within our blood estimates.** Idelalisib, lamotrigine and belinostat each stood out. None repeated at both levels in the same cell group. We found **no repeats in the corresponding drug-free samples** at these levels. Belinostat repeated in different cells at each level. Lamotrigine repeated only at the higher level. None of these tests measured memory or daily function.

![11 drugs with a matched comparison. 3 repeated at one or more levels, 0 at both selected levels and zero passed the growth check as well.](../../../docs/solvent-repeats.svg)

[Look up the 11 drugs](lookup.csv) · [First positives](single.csv) · [See both levels](selected.csv) · [Drug search](https://difflabai.github.io/alz-perturb-gan/#solvent-repeats)

## What stood out?

Idelalisib stood out on two of three plates at the lower level. None of the 22 drug-free positions did that. All three plates at the higher level missed in the same cell group.

| Drug | Level in µM | Cell label | Positive plates | Drug-free positions positive twice | Growth |
|---|---:|---|---:|---:|---|
| Idelalisib | 0.12 | NPC.CAS9 | 2 of 3 | 0 of 22 | Clear |
| Lamotrigine | 6.3 | NPC.179 | 2 of 3 | 0 of 26 | Missing |
| Belinostat | 1.11 | NPC | 2 of 3 | 0 of 27 | Clear |
| Belinostat | 3.33 | NPC.TAK | 2 of 3 | 0 of 26 | Warning |

Belinostat had two positive plates in one cell group at 1.11 µM and in another at 3.33 µM. No single group had two positive plates at both. Only one of the two positives at 1.11 µM also cleared the ParticleGAN cutoff. For lamotrigine the two positive plates came from one of five labels, with two positives in 14 plates overall at that level.

## What changed when we matched the plates?

We checked whether two separate plates both showed the desired shift in genes in neural precursor cells. We matched the drug, concentration, cell label, time and well position. On those same plates we checked positions containing only the liquid used to carry the drugs. Each drug-free position had to be present on every plate in that comparison. Where there were more than two plates, we counted every pair.

* At levels within the [earlier blood estimate](../equal_repeats/README.md), we compared 11 medicines across 41 drug levels. There were 148 groups after splitting by cell label, compound ID and well position. We used 39 plates and 881 distinct solvent wells. Only **9** medicines could be checked at both selected levels in the same cell group. Unmatched comparisons remain open.
* The chart counts a drug once when **any** eligible pair is positive. The table below asks how often a **random pair** cleared our threshold. Each medicine gets equal weight across its available levels. Rates for the drug and solvent use the same plates. Neither measure represents a patient’s chance of benefit.
* The blood estimate concerns free drug, meaning the portion unbound to proteins. It cannot establish how much drug reaches the brain. Low growth near a gene reading is a warning. A clear reading cannot establish safety.

| Levels compared | Medicines | Repeated with drug | Repeated without drug |
|---|---:|---:|---:|
| Within blood estimate | 11 | 1.06% | 0% |
| 10 µM lab benchmark | 84 | 1.16% | 3.36% |

In range the 95% interval for the excess in percentage points was 0 to 2.39 on resampling drug families and 0.22 to 1.94 on resampling blocks of plates. At 10 µM the drug-free comparison repeated more often than the drug readings. This depended on three sets of plates with just four to eight shared solvent positions. With ten or more shared positions, only 20 drugs remained and the rates changed to 5.16% with drug and zero without. Neither result supports a general claim that adding drug made things worse or better.

## What did ParticleGAN add?

We checked whether the ParticleGAN score also cleared its cutoff on both plates. Within the blood estimate the repeat rate went from 1.06% to 0.86% when we required agreement. No medicine passed both selected levels and the nearby growth check. We also kept the [earlier lists of ten](../repeat_pattern/README.md) fixed. Of the ten drugs in each ParticleGAN list at 10 µM, eight could be matched. The full pattern had seven. The missing results leave room for either a gain or a loss relative to the first reading.

[Plan](PLAN.md) · [What we measured](within.csv) · [Uncertainty](intervals.csv) · [Compare the lists](rankings.csv) · [How to reproduce](REPLAY.md)
