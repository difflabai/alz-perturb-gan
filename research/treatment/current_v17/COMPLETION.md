# Did our four picks help without more people leaving?

**We can’t say that for any of the four.** Galantamine and resveratrol showed slower decline in everyday activities. Both trials leave room for more people to have left because of adverse events. Neither result establishes recovery.

**Our second pick was a clear mistake.** At the selected 100 mg strength of semagacestat, about **14 more people per 100** left for this reason than on placebo. Our model estimated only 1.4 more.

![People leaving after an adverse event per 100. We estimated 13.7 more on semagacestat, 1.0 more on galantamine, 0.4 more on lanabecestat and 2.1 fewer on resveratrol. Only semagacestat’s interval excluded zero.](../../../docs/completion.svg)

[Exact counts and intervals](completion/chart.csv) · [Our ranking of 39 drugs](FULL_DECODER.md) · [Check all 92 trials](completion/review_queue.csv)

## What is worth following up?

**Galantamine is the useful comparison for future searches.** It is already [used for Alzheimer’s](https://www.dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=10497273-d907-0514-e063-6294a90a1362). In a [two-year trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3937252/) the daily function score fell 8.16 points with galantamine and 10.81 with placebo. This small secondary result came from a trial that stopped early and reused earlier observations for missing visits. The groups received a flexible regimen or placebo.

* [53/1,024 versus 43/1,021](https://clinicaltrials.gov/study/NCT00679627?tab=results) left after adverse events. That is 0.96 more per 100 (95% interval −0.89 to +2.83). [87 versus 66](https://portal.dimdi.de/data/ctr/O-4033432-2-1-5EAF48-20130503135344.pdf#page=10) stopped treatment for this reason.
* Early study closure accounted for 405 versus 425 departures. Death was the recorded reason for 29 versus 41 exits. The [final mortality analysis](https://portal.dimdi.de/data/ctr/O-4033432-2-1-5EAF48-20130503135344.pdf#page=9) included 33 versus 56 deaths. We kept the two counts separate.

**Resveratrol remains an unanswered question.** A [52-week study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/) of 119 people reported a 6.3 versus 9.2 point decline on a different daily activity scale. The study used [escalating exposure](https://clinicaltrials.gov/study/NCT01504854?tab=results) and found no clear memory benefit. Weight loss and serious events still warrant attention. Serious events affected 13/64 versus 10/55, enough to trigger our earlier two-per-100 flag.

We recovered a [participant diagram](https://cdn.ncbi.nlm.nih.gov/pmc/blobs/ef6d/4626244/bed70c7e9b63/NEUROLOGY2015640441FF1.jpg) showing just one of 64 versus two of 55 people left for adverse events. Three versus four stopped dosing. The exit difference ranges from 10.86 fewer to 5.19 more per 100. We would need independent evidence of better daily function and memory with tolerable harms before pursuing this as a treatment.

## Which picks failed?

* **Semagacestat.** The [100 mg comparison](https://clinicaltrials.gov/study/NCT00594568?tab=results) showed no clear daily benefit. Adverse events accounted for 121/507 versus 51/501 departures, or 13.69 more per 100 (+9.10 to +18.24). We excluded the 142 versus 193 departures attributed to the sponsor from these counts. In a [separate analysis of 140 mg](https://pubmed.ncbi.nlm.nih.gov/23883379/), people lost everyday abilities faster.
* **Lanabecestat.** At [20 mg](https://clinicaltrials.gov/study/NCT02245737?tab=results), daily activity scores fell almost equally. Adverse events accounted for 26/739 versus 23/740 departures. The sponsor accounted for 430 versus 445. The [trial ended early](https://pubmed.ncbi.nlm.nih.gov/31764959/).

## Where our earlier review fell short

We found exit counts in 72 registry records and one additional report. Among 73 comparisons, 31 had at least two extra exits per 100. **Our earlier flags missed 12.** Even requiring the low end of the 95% interval to reach two left seven cases. We missed one of those, the first gantenerumab trial.

| Gantenerumab vs placebo | Difference in serious events per 100 | Left for adverse events | Extra exits per 100 (95% interval) | ParticleGAN estimate |
| --- | ---: | --- | --- | ---: |
| [GRADUATE I](https://clinicaltrials.gov/study/NCT03444870?tab=results) | −4.64 | 29/499 vs 7/486 | +4.37 (+2.08 to +6.89) | −1.54 |
| [GRADUATE II](https://clinicaltrials.gov/study/NCT03443973?tab=results) | −1.12 | 19/498 vs 5/477 | +2.77 (+0.83 to +4.92) | −0.43 |

Both trials had fewer serious events per 100 on treatment and more exits. In the combined [safety analysis](https://discovery.ucl.ac.uk/id/eprint/10184309/1/nejmoa2304430.pdf#page=13), 9.1% versus 1.8% stopped dosing after adverse events. Trial rules required stopping for some findings on brain scans. Some people could remain in follow-up.

## What did the models add?

Longer answers from CellGemma with ParticleGAN tissue put [galantamine fourth](FULL_DECODER.md) where measured tissue put it fifth. The same ranking put semagacestat second. None of the four cleared our combined research check of a daily benefit signal and an upper limit below two extra exits per 100.

We tested a separate question in 55 trials. Could ParticleGAN estimate exits from serious-event counts alone? With entire drug groups withheld it missed **24 of 27** differences of two or more per 100. Its average error was 3.55 per 100, virtually the same as using similar trials. We left missing observations blank.

[All missed signals and scores](COMPLETION_NUMBERS.md) · [Rules, sources and replay](COMPLETION_METHODS.md)
