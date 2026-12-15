# Can an existing medicine protect memory in Alzheimer’s disease?

## Trazodone passed one test and missed the next

We screened **172 medicines listed in the US or Canada**. ParticleGAN ranked **trazodone** third, then first. In immature neural cells, it opposed an RNA pattern seen in Alzheimer’s disease. In a different test using human neurons, it fell short of our target for lowering amyloid.

![Eight RNA hits also had human neuron measurements. None reduced Aβ42 to 80% of control. Trazodone reached 93.7% and irbesartan came closest at 82.6%.](docs/search.svg)

Of **18 RNA hits**, eight had a matching neuron test. None met the amyloid target. The neurons came from one donor. These measurements cannot tell us whether a medicine preserves memory or independence.

## What did ParticleGAN add?

Using measured responses in two other cell types found five RNA hits in ten picks. ParticleGAN found one, then two. Replacing generated profiles with measured profiles gave the same choices.

<details>
<summary>Compare the ten-pick lists</summary>

![RNA passes in ten picks. The model using two other cell types found five, the measured CellGemma profile two, the generated profile one, average weights two and ParticleGAN one then two.](docs/methods.svg)

We compared how drugs look to a chemistry model, our trained assay networks and Google’s CellGemma. We also used gene activity measured in other cells. ParticleGAN 0.18.1 generated cell profiles for CellGemma and learned how to combine those signals. We saved each method’s ten picks before checking them against published measurements.

</details>

## What to test next

Which candidates preserve activity in mature neurons at concentrations that could reach the brain? Trazodone has too little support here to advance.

[Explore all 172 medicines](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Search results](research/treatment/repurpose/README.md) · [Full report](RESEARCH.md) · [Methods and models](STUDY_GUIDE.md)

[Treatment decisions](research/treatment/README.md) · [How we combined the models](research/treatment/repurpose/README.md#what-particlegan-did)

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
