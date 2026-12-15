# Can an existing medicine protect memory in Alzheimer’s disease?

## Trazodone passed one test and missed the next

We screened **172 medicines listed in the US or Canada**. ParticleGAN ranked **trazodone** third, then first. In immature neural cells, it opposed an RNA pattern seen in Alzheimer’s disease. In a different test using human neurons, it fell short of our target for lowering amyloid.

![Eight RNA hits also had human neuron measurements. None reduced Aβ42 to 80% of control. Trazodone reached 93.7% and irbesartan came closest at 82.6%.](../../docs/search.svg)

Of **18 RNA hits**, eight had a matching neuron test. None met the amyloid target. The neurons came from one donor. These measurements cannot tell us whether a medicine preserves memory or independence.

Only **4 of 172** medicines had two measurements within the estimated free blood peak. None passed both. This leaves a large gap in the evidence about exposure.

## What to test next

- **Test function directly.** Trazodone’s RNA reading came at [about 28 times an estimated free plasma peak](repurpose/README.md#exposure-and-harm). Look for preserved activity in mature neurons at a credible brain exposure.
- **Investigate why the screens disagree.** Trifluoperazine was the only joint amyloid and cell-count hit among 109 matches. It missed our RNA test and carries a [mortality warning for older people with dementia-related psychosis](repurpose/README.md#the-neuron-check). Keep it as a comparison only.

**One miss worth understanding.** [Alfuzosin](repurpose/README.md#what-about-neurons-and-supporting-cells) ranked 167th and 164th. It passed two of three tests in rat cells. The result depended on which plates we counted, and the concentration was well above a measured blood peak.

## How the models compared

Using measured responses in two other cell types found five RNA hits in ten picks. ParticleGAN found one, then two. Replacing generated profiles with measured profiles gave the same choices.

![RNA passes in ten picks. The model using two other cell types found five, the measured CellGemma profile two, the generated profile one, average weights two and ParticleGAN one then two.](../../docs/methods.svg)

Replacing the generated profiles with measured profiles kept all ten choices in each run. Trazodone’s RNA signal also appeared in the unrelated cells, so it may reflect a more general response.

[How we searched](repurpose/PROTOCOL.md) · [Model scores](repurpose/performance.csv) · [Saved picks](../rounds/2026-12-15-products/picks.json)

[Explore all medicines](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Decisions and data](repurpose/README.md)

[Full report](../../RESEARCH.md) · [21 placebo comparisons](trial_effects/TRIALS.md) · [Study notes](NOTES.md) · [Data and methods](EVIDENCE.md) · [Model comparison](feedback/within/README.md)
