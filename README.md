# Preserving memory and independence in Alzheimer’s disease

**A thinking test alone would have missed a drop in daily living scores for 39 of 198 people.**

We [reanalyzed a study of rivastigmine patches](research/treatment/rivastigmine/README.md). Those 39 people scored as well or better on the thinking test. Another 42 showed the opposite pattern. Their thinking scores fell while their daily living scores held steady or improved.

That split in **81 people** is why we measure both outcomes. The study had no untreated group, so it can’t tell us how much the patch helped.

## Two compounds worth a closer look

In a [study of 227 compounds in rat cells](research/treatment/glia/README.md), **losmapimod and AZD1981** met our targets for both nerve cells and supporting cells in all three repeat tests. The next question is whether human nerve cells keep working at drug levels that can safely reach the brain.

[What to test next](research/treatment/README.md) · [Explore the results](https://difflabai.github.io/alz-perturb-gan/) · [Research report](RESEARCH.md) · [Methods and models](STUDY_GUIDE.md)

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
