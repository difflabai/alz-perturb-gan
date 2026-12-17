# Did simvastatin protect memory in Alzheimer’s?

**We found no reason to pursue simvastatin for memory loss.** Fewer people reported memory problems in a small study of healthy adults. A trial in 406 people with Alzheimer’s found no slowing of decline on a thinking test.

![In adults with normal cognition, 1 of 26 taking simvastatin and 5 of 23 on placebo reported memory problems. A separate trial in 406 people with Alzheimer’s found no slowing of decline.](../../../docs/trial-events.svg)

[Find a medicine](lookup.csv) · [All group counts](results.csv) · [Check the method](REPLAY.md)

## How many people had a memory problem?

| Trial | Simvastatin | Placebo | Difference in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| [Healthy adults · 1 year](https://clinicaltrials.gov/study/NCT01142336?tab=results) | 1 of 26 | 5 of 23 | −17.9 (−38.3 to +1.4) |

A negative difference means a smaller share of people reported the event on the drug. An interval that includes zero leaves room for no difference. We chose the examples after seeing the reports. These intervals describe individual comparisons among many, so a striking result could be a chance finding.

## Why we would move on

The [small study](https://clinicaltrials.gov/study/NCT01142336?tab=results) listed Alzheimer’s disease but [enrolled adults with normal cognition](https://pmc.ncbi.nlm.nih.gov/articles/PMC5606918/). They took simvastatin or placebo for a year. The table reports other adverse events when at least one group crossed its reporting threshold of 5%. Memory complaints tell us little about future dementia.

In a [separate 18-month trial](https://pubmed.ncbi.nlm.nih.gov/21795660/), 204 people with mild to moderate Alzheimer’s were assigned simvastatin and 202 placebo. The drug did not slow decline on the main thinking and memory test. We give this result more weight for treatment. It leaves prevention in healthy adults open.

The CellGemma drug list included simvastatin. The initial ParticleGAN lists did not. We still lack the lab comparison. The clinical result doesn’t settle which method chose better gene responses.

## What did we gain for Alzheimer’s?

**We could compare overall serious events for 104 of 183 medicines with incomplete lab results.** That includes 56 without an earlier direct clinical measure in this project. 75 have neither a direct measure in that search nor an overall serious event comparison in this one.

| Among the 183 | Medicines |
|---|---:|
| At least one comparison for any serious event | 104 |
| With an observation period reported | 92 |
| With a clear window of at least 24 weeks and 100 people per group | 8 |
| With a memory, thinking, amnesia or dementia report | 22 |
| With that report and a related condition in the registry | 2 |

Of the 22, 8 had a serious event report and 18 had another event report. Some had both. Applying the same event dictionary to the [earlier pairs](../other_trials/event_pairs.csv) gives 7 medicines. This search adds 16. We retain one earlier medicine that this search missed. **23 medicines have a relevant event comparison across the two searches.** The two searches used different study designs and reporting rules.

The two medicines with selected events and a related condition label are niacinamide and simvastatin. The latter trial enrolled healthy adults. The condition label alone cannot tell us who had Alzheimer’s. Unlisted events remain unknown. These data cannot establish that the drug caused an event or prevented one.

## Did it help with the [planned lab tests](../active_parent/README.md)?

Eight of 16 planned follow-ups have serious event totals. Only riluzole had a selected memory report, from a bipolar disorder trial. In the Alzheimer’s trial 2 of 26 people on riluzole and 1 of 24 on placebo had a serious event of any kind. Nilutamide still has no comparison here.

We kept the original drug lists and lab results unchanged. A placebo comparison of reported events cannot replace a gene measurement or establish a new clinical use. [Coverage by list](coverage.csv) · [All accepted studies](cohort.csv) · [The original question](https://difflabai.github.io/alz-perturb-gan/#trial-events)
