# Did another lab fill the Alzheimer’s gaps?

**We found two drug comparisons in a second study. Neither gives us a reliable lead.** The original search still has 10 clear misses and 183 unknowns. These additional readings come from a different mix of brain cells. They do not measure memory or daily function.

| Medicine | What the lab readings showed | Why we set it aside |
|---|---|---|
| Metformin | At the two levels we picked first, the averages moved in opposite directions. | A different blood estimate made both averages look favorable. Removing a single repeat could reverse the result. The study names the medicine but its chemical record is missing. |
| Pazopanib | Both averages moved the way we wanted. | Removing a single repeat could reverse the result. A more precise estimate of binding in blood puts **every** test above the estimated free drug level. |

Each level had three readings. Even when we compared only wells with **no drug**, we could match or beat the better-looking pairs about one time in four. The comparisons reuse control wells.

[Our plan before scoring](https://github.com/difflabai/alz-perturb-gan/commit/5a2ec06f4814a8098f3174e47e0122edcb1e87b5) · [All pairs](pairs.csv) · [All levels](levels.csv) · [Reproduce this](REPLAY.md)

## What would change the decision?

**Metformin** needs reliable measurements at lower levels. In a [small study in people](https://pmc.ncbi.nlm.nih.gov/articles/PMC5476214/) the drug averaged 95.6 ng/mL in spinal fluid, about 0.74 µM. Only the lowest test, 0.3 µM, was below that mean. Two of three readings there moved the way we wanted. The mean is a point of reference. It cannot tell us how much free drug reached a neuron. The original test had only a single measurement at 10 µM.

A useful follow-up would check whether the signal repeats in cells from different people at measured brain exposures, and whether neurons keep working. This [earlier amyloid test](../extended/neurons.csv) also missed our target for metformin. A change in gene activity by itself does not establish patient benefit.

**Pazopanib** already fell short in our first screen. Our original source suggested 1% of the drug was free in blood. A [more precise measurement](https://pubmed.ncbi.nlm.nih.gov/26572909/) found 0.0106% free. Applied to the same total peak, the estimated free level falls from 1.329 to about 0.014 µM. Even the lowest lab reading was over 20 times higher. This calculation combines two sources. It cannot measure brain exposure.

## Did the models identify the stronger responses?

Eight listed medicines had enough readings at both 1 and 10 µM and a saved rank. We asked each method to pick five **from those eight**. This comparison ignores exposure and counts direction only. It does not identify a treatment.

| How we chose five | Both averages moved the intended way |
|---|---:|
| Earlier measured response at 10 µM | 3 of 5 |
| ParticleGAN, first run | 2 of 5 |
| ParticleGAN, repeat | 1 of 5 |
| CellGemma with drug alone, measured profile or generated profile | 2 of 5 each |
| Chemical fingerprint | 1 of 5 |
| Expected by chance | 1.875 of 5 |

**Cabozantinib, vandetanib and pazopanib** were the only three with the desired average direction twice. None did so in all six readings. For cabozantinib and vandetanib both levels were above the earlier blood estimates. Both drugs on one experimental plate met the direction check, compared with one of six on the other. With different drugs on the two plates, we cannot separate a plate effect from a drug effect.

The original top tens had at most two comparable medicines each. The table answers a narrower question using a different selection pool. With so few examples, it does not establish that one method is better.

[All methods](methods.csv) · [Four other compounds and the full overlap](fixed.csv) · [When a chemical family is left out](families.csv) · [Original search](../../../README.md)
