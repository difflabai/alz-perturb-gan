# What did an early reading miss in the Alzheimer’s search?

**1 of 86 medicines showed a warning at two drug levels that the early test missed.** We used two concentrations within our earlier estimate of what could reach blood. The warning had to appear in the same sample and test at 32 and 40 hours after being absent at eight and 16 hours.

![Mitoxantrone, change in loss of metabolic signal in kidney cells at five time points. The final two readings crossed the warning line.](../../../docs/later-check.svg)

**The signal for cell metabolism fell after exposure to mitoxantrone in a kidney cell line. The change persisted at 32 and 40 hours and repeated at a second concentration. We had one drug sample.** This example does not measure memory or show injury in a person. The chart shows one sample with one observation per time and concentration. Its quality check came from a related sample. These readings can be affected by the test itself. They cannot tell us that someone taking the drug would be harmed.

[See the medicine with delayed warnings](https://difflabai.github.io/alz-perturb-gan/#clocknew) · [View all 86 comparisons](https://difflabai.github.io/alz-perturb-gan/#clockpair) · [Chart values](examples.csv)

## Did we close any gaps?

We recovered a time series at two levels for **112 medicines**. After the blood check, 86 still had two usable levels. **80 of those lacked enough results to decide in our original screen.** We can now check for a late problem with their cells. We still need the missing treatment evidence. Five medicines had a new warning at one or more levels. Only mitoxantrone repeated the same warning at two levels.

**Cimetidine had an isolated warning close to one proposed test. Another sample at a similar level didn’t agree. Check that discrepancy before relying on the first reading.**

Two of 16 plans had both time series within a factor of 1.25 of the proposed concentrations. They were albendazole and riluzole. Neither raised a warning there. A wider check within twofold covered seven plans.

## How much do we gain by waiting?

We tested predictions on 282 held medicines across all three searches. Combining the eight- and 16-hour readings lowered average squared error by 13–22% against using the 16-hour reading alone. Using the actual 24-hour measurement lowered it by 53–70%. Within our blood estimates the reductions were 6–8% and 46–61%. Neither final ParticleGAN model improved on the early readings.

[Medicine by medicine](medicines.csv) · [Remaining proposals](plans.csv) · [What repeated across samples?](RESULTS.md) · [Check the model comparison](MODELS.md) · [Data and methods](REPLAY.md) · [Return to the decision](../../../README.md)
