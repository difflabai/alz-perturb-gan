# Preserving memory and independence in Alzheimer’s disease

**Losmapimod and AZD1981 passed all three repeat tests in rat cells.** They were the only two of [227 compounds](research/treatment/glia/README.md) that met our targets for nerve cells and two types of supporting cells every time.

![Eight compounds passed at least twice. Losmapimod and AZD1981 passed all three times. The other six each missed once.](docs/candidates.svg)

## What to test next

Do human nerve cells keep working at drug levels that can safely reach the brain? [Losmapimod](research/treatment/glia/p38/README.md) and [AZD1981](research/treatment/glia/azd1981/README.md) still need that check. Cell counts alone cannot establish a memory benefit.

## In people

In a [rivastigmine patch study](research/treatment/rivastigmine/README.md), a thinking test alone would have missed a drop in daily living scores for 39 of 198 people. Everyone received the patch, so we cannot tell how much it helped.

<details>
<summary>Compare thinking and daily living scores</summary>

![39 people declined only on daily living, 42 only on thinking, 82 on neither and 35 on both.](docs/people.svg)

</details>

## What did the models add?

Repeat measurements revealed the two leads. A [ParticleGAN and CellGemma shortlist](research/treatment/feedback/within/README.md) included L-838417, which passed twice. The first cell counts alone also identified it.

[Explore both charts](https://difflabai.github.io/alz-perturb-gan/) · [Treatment decisions](research/treatment/README.md) · [Full report](RESEARCH.md) · [Methods and models](STUDY_GUIDE.md)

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
