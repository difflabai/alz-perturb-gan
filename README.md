# Did we find a drug worth trying for Alzheimer’s disease?

**No drug passed both lab checks.** We could assess **8 of 193 medicines**. All eight fell short. For the other **185**, we still need more data.

![Alzheimer’s. Of 193 medicines, 0 passed both checks, 8 fell short and 185 had too little data.](docs/decision.svg)

We found two more medicines we could assess by including tests at lower levels. Neither lamotrigine nor topiramate met our targets. We also checked both in a separate study of human brain cells. [What changed?](research/treatment/extended/README.md)

## What’s worth testing next in the lab?

Trazodone ranked high twice. In a separate study it missed our target for lowering amyloid in brain cells from one person. The next question is whether any drug can keep mature brain cells working at levels that could reach the brain.

[Look up a medicine](https://difflabai.github.io/alz-perturb-gan/#medicines) · [View the report](https://difflabai.github.io/alz-perturb-gan/) · [Data and methods](research/treatment/repurpose/README.md)

<details>
<summary>What were the two checks?</summary>

1. **Gene activity.** Did the drug move gene activity away from the pattern we saw in brain cells from people with Alzheimer’s? We required a clear change at two drug levels within the estimated range in blood.
2. **Cell growth.** At similar levels, did cells grow at least 80% as much as cells without the drug?

In the first search, only 4 medicines had enough data for us to decide. All 4 fell short on gene activity. We checked medicines listed in the US or Canada. We needed two lab readings and an estimate of the highest level of free drug in the blood. If either was missing, we couldn’t judge the drug. Levels in the brain may differ.

[See the separate lab comparison](research/treatment/repurpose/README.md#the-neuron-check)

![Eight RNA hits also had human neuron measurements. None reduced Aβ42 to 80% of control. Trazodone reached 93.7% and irbesartan came closest at 82.6%.](docs/search.svg)

</details>

<details>
<summary>Did ParticleGAN improve the search?</summary>

**No.** We asked each method to pick ten drugs. ParticleGAN picked **one** with the gene change we wanted in an early test, then **two** on a second try. A simpler model using two other cell types picked **five**.

This comparison counted gene changes at a single level. Both runs picked trazodone. Its gene changes also appeared in unrelated cells, so they may have little to do with Alzheimer’s disease.

![Early gene changes in ten picks. The model using two other cell types found five, the measured CellGemma profile two, the generated profile one, average weights two and ParticleGAN one then two.](docs/methods.svg)

**Can we predict what’s missing?** We hid 140 lower readings for 31 medicines. ParticleGAN and a simpler method each found three positive readings in ten picks. Only seven medicines had any hidden readings within the estimated blood range. [See the comparison](research/treatment/levels/README.md)

[How we combined the models](research/treatment/repurpose/README.md#what-particlegan-did) · [All model results](research/treatment/repurpose/performance.csv)

</details>

[Full report](RESEARCH.md) · [Treatment decisions](research/treatment/README.md) · [Study guide](STUDY_GUIDE.md)

<details>
<summary>For contributors</summary>

## Repository map

[How we tested ParticleGAN with Google’s CellGemma](research/treatment/feedback/within/README.md)

- [`STATUS.md`](STATUS.md) lists current decisions and open questions.
- [`paper_watch/`](paper_watch/README.md) tests ideas from published studies.
- [`configs/`](configs/) and [`scripts/microglia.py`](scripts/microglia.py) configure and run the brain immune cell models.
- `runs/` and `artifacts/` hold local outputs. [Earlier project layout](docs/LEGACY_LAYOUT.md)

[The original perturbation smoke test](docs/archive/early-perturbation-smoke.md) used simulated data.

</details>
