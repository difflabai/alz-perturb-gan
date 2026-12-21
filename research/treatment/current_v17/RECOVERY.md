# Did any drug help people keep everyday skills in two trials?

**None in this comparison.** The two lists picked galantamine, which slowed decline on a measure of everyday skills over two years. The shorter trial did not settle the question. Neither result shows recovery of lost skills.

![17 drug records had a second trial. None passed twice, 15 missed at least one test and two are unresolved.](../../../docs/recovery.svg)

We checked 78 trials covering **58 records, including three with no resolved parent drug**. We took the two largest eligible trials per drug where possible. In 14 of the 17 pairs, we could check both statistical tests. A single miss rules out two passes even when the other answer is unknown. A miss can mean too little information for a firm answer. A pass can be small, secondary or sensitive to how many questions the trial tested.

## What happened to the drugs?

**Galantamine** ranked third with ParticleGAN and fourth with measured tissue. In [the two-year study](https://pubmed.ncbi.nlm.nih.gov/24591834/) people taking it declined less on the Disability Assessment for Dementia. The difference was about 0.12 times the starting variation between patients, below our screen of 0.20. In [the 24-week study](https://clinicaltrials.gov/study/NCT00814801?tab=results) the selected comparison favored galantamine by 1.8 points. The 95% interval ran from 0.2 points worse to 3.7 better. Both analyses carried earlier measurements forward for missing visits. Neither matched safety table included death counts. We later [found 33 deaths among 1,024 people taking galantamine and 56 among 1,021 taking placebo](DAD.md#what-did-we-miss-about-galantamine) in the two-year study’s primary outcomes. The 24-week table still lacks a total.

An inconclusive short study cannot cancel a difference measured at two years. We need comparisons at similar stages and durations with the same formulation, tracking daily skills, memory, weight, discontinuation and serious harms. A result in people with symptoms cannot establish prevention.

## Could a missing result give ParticleGAN the win?

**No on the small molecule list.** The ranks show which drugs we chose with Google’s CellGemma using a tissue profile learned by [ParticleGAN 0.19.0](LABELS.md) or one measured directly. A dash means outside that shortlist. We kept [all original choices](EVERYDAY.md). No drug gets a replacement.

| Drug | ParticleGAN rank | Measured rank | Largest trial | Next largest |
|---|---:|---:|---|---|
| Elenbecestat | 1 | 1 | Miss | No repeat |
| Valiltramiprosate | 2 | 2 | Miss | No repeat |
| Galantamine | 3 | 4 | Pass | Miss |
| Memantine | 4 | — | Miss | Miss |
| Levetiracetam | — | 3 | Unclear | No repeat |

The lists shared three of four choices. ParticleGAN’s one different choice missed. The remaining unknown could give measured tissue one more pass or leave the lists level. For pairs of drugs with different targets, one pass and one miss, **both** rankings put the pass first in 27 of 46 comparisons. These reuse the same drugs. On a separate list ranked by drug targets the four choices were identical, though the order across all 30 drugs differed.

[All drugs and trial IDs](recovery/pairs.csv) · [Doses, visits, effects and harms](recovery/trials.csv) · [Every shortlist](recovery/picks.csv) · [Only the choices that differ](recovery/different.csv)

## How much can we learn without a reported test?

We could estimate ranges for **13 of 22** unclear results. Eight had earlier estimates and five were new. Twelve ranges included no difference. One favored placebo. For azeliragon, rivastigmine and valproate even the upper ends fell short of our screen. All three were their drug’s largest trial. This narrows the possible count in a sensitivity check without changing the picks.

For **valproate**, the unadjusted daily activity score was 5.9 points worse than placebo at two years, with an estimated range of 0.34 to 11.46 points worse. The [trial report](https://pmc.ncbi.nlm.nih.gov/articles/PMC7003728/) shows how few remained for this measure. We used 82 and 76 observations, not all 313 participants. Changes in who remained can bias the comparison.

Of 19 unclear largest studies, only three had another eligible trial. Only ladostigil had a usable comparison in the next trial. It missed the statistical cutoff.

**We checked the estimates against the trials.** Our screen agreed with the reported test on 49 of 50 comparable results. Our intervals missed 1 favorable test and added no positives. We keep the trial’s own analysis wherever we have it. Every missing trial test stays unknown. These ranges help decide which records to look for next.

<details>
<summary>Methods, records and replay</summary>

* This [plan](https://github.com/difflabai/alz-perturb-gan/blob/b841bb72c53fffc50493e7ecc6c8d8ae47cdb366/research/treatment/current_v17/RECOVERY_PLAN.md) was fixed after the [first comparison](EVERYDAY_PLAN.md) and before this audit. It is a retrospective check. A pass requires a favorable nominal two-sided test below 0.05 or a 95% interval excluding zero difference or a ratio of one when the P value is missing. Trial designs, background care, outcomes and time periods can differ. We do not pool their effects. Only consistency by drug is tested. We require two larger effects, compatible treatments and populations, and a safety review for further consideration. No new use meets all those conditions here.
* Our [dependency review](recovery/links.csv) flagged 15 records for shared titles, links to other study IDs or language suggesting pooled or extended results. [Review notes](recovery_notes.csv) explain the decisions. We found no evidence that a chosen pair counted the same trial twice. Summary records cannot rule out overlap in patients.
* [Intervals](recovery/intervals.csv) put benefit on the positive side. We check crude 95% differences using Welch for means or Newcombe for the proportion of people. For separate standard errors, we show the widest approximate normal interval allowed by unknown correlation using their sum, and a zero-correlation alternative. For centered [95% limits on group means](recovery/arm_limits.csv), we use the larger half-width and the same approximation. These approximations cannot recover a trial’s exact adjustment, errors, loss to follow-up or P value. We see no flips of sign or size category where both are comparable. [Coverage](recovery/coverage.csv) separates missing information from an estimate that includes zero. See [registered fields](https://www.clinicaltrials.gov/policy/results-definitions) and [Cochrane on effect measures](https://www.cochrane.org/authors/handbooks-and-manuals/handbook/current/chapter-06).
* Our size threshold is 0.2 times the baseline standard deviation on that trial’s measure where available. The extra scenario only removes unknowns from the possible larger effects when the high end falls short. The [methods table](recovery/methods.csv) keeps the first, second and combined questions separate. The two-pass rule can be ruled out by a first miss even if no repeat exists. The observed-pair column instead leaves every absent repeat open. Safety gaps and flags cover both trials. [Paired comparisons](recovery/comparisons.csv) subtract shared slots, bound the effect of unresolved choices, and repeat the original 5,000 resamples of drugs grouped by shared targets. Bounds on the possible count and sampling uncertainty answer different questions. A zero-width difference in known hits can reflect identical picks.
* These data cannot establish patient benefit from an RNA score, tolerable harms, or repair of damage. [Summary data](recovery/summary.json) · [Original safety records](everyday/harms.csv) · [Trial sources](everyday/reports.csv).

Use the [original analysis environment and source directories](EVERYDAY.md). The first four commands only need the repository. The last two verify the original downloaded records against saved hashes.

```sh
python -B recovery.py --check
python -B recovery_pairs.py --check
python -B recovery_chart.py --check
python -B -m unittest test_recovery
python -B recovery_extract.py "$CACHE" --check
python -B recovery_links.py "$CACHE" "$PROTOCOLS" --check
```

</details>
